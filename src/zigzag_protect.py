# SPDX-License-Identifier: AGPL-3.0-only
"""ZigZag dual-weight screening and local connectivity protection.

The CPU normalization follows ZigZag 1.6.0 (Jean-Luc Bloechle, AGPL v3,
https://github.com/Bloechle/zigzag). Its grayscale, box sum, border counts
and Otsu functions are loaded from the unmodified source. No labels, saved
thresholds or evaluation files are used for prediction.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
# PIL imported only by legacy CLI

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "zigzag.py"


@lru_cache(maxsize=4)
def load_zigzag(path: Path = SOURCE):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"未找到 ZigZag 1.6.0，可用 --source 指定 zigzag.py。当前路径为 {path}")
    spec = importlib.util.spec_from_file_location("zigzag_upstream", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if getattr(module, "__version__", None) != "1.6.0":
        raise RuntimeError("本实现适配 ZigZag 1.6.0，请检查上游源码版本。")
    return module


@dataclass(frozen=True)
class Config:
    size: int = 30
    weight: int = 100
    second: int | None = 60        # None: original single branch
    threshold: str = "shared"      # shared T1 or independent T2
    radius: int = 1                # 0: intersection only
    protect: bool = True
    max_side: int = 12             # 0: no bounding-box limit
    min_ratio: float = 4.0          # 0: no area-ratio limit
    strict: bool = False           # use > instead of >=

    def __post_init__(self):
        if not isinstance(self.size, int) or not 2 <= self.size <= 2048:
            raise ValueError("size 必须是 2 到 2048 的整数")
        if self.weight <= 0 or (self.second is not None and self.second <= 0):
            raise ValueError("权重必须为正")
        if self.threshold not in ("shared", "independent"):
            raise ValueError("无效阈值策略")
        if not isinstance(self.radius, int) or not 0 <= self.radius <= 1024:
            raise ValueError("邻域半径必须是 0 到 1024 的整数")
        if self.max_side < 0 or not math.isfinite(self.min_ratio) or self.min_ratio < 0:
            raise ValueError("长边上限与面积比必须为非负有限值")


@dataclass
class Prediction:
    original: np.ndarray            # Z, True = ink
    screened: np.ndarray            # P after module A
    final: np.ndarray               # Q after module B
    t1: int
    t2: int | None                  # second branch's own Otsu, even in shared mode
    restored_blocks: int

    def binary(self) -> np.ndarray:
        return (~self.final).astype(np.uint8) * 255


def screen(original: np.ndarray, second: np.ndarray, radius: int) -> np.ndarray:
    """Module A. One square dilation, always clipped to the original prediction."""
    common = original & second
    if radius == 0:
        return common
    side = 2 * radius + 1
    near = cv2.dilate(common.astype(np.uint8), np.ones((side, side), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return original & (near != 0)


def _contacts(gaps: np.ndarray, kept: np.ndarray, eligible: np.ndarray):
    """Unique (deleted block, retained component) pairs, including diagonal contacts."""
    edge = cv2.dilate((kept != 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    y, x = np.nonzero(eligible[gaps] & (edge != 0))
    stride = int(kept.max()) + 1
    codes = gaps[y, x].astype(np.int64) * stride
    padded = np.pad(kept, 1)
    pairs = []
    for dy, dx in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)):
        neighbour = padded[y + dy, x + dx]
        ok = neighbour != 0
        pairs.append(codes[ok] + neighbour[ok])
    return np.divmod(np.unique(np.concatenate(pairs)), stride)


def protect(original: np.ndarray, screened: np.ndarray, cfg: Config) -> tuple[np.ndarray, int]:
    """Module B. All decisions use the same pre-restoration component labels."""
    if original.shape != screened.shape or original.dtype != bool or screened.dtype != bool:
        raise ValueError("输入须为同形布尔掩膜，True 表示前景")
    if np.any(screened & ~original):
        raise ValueError("筛查结果包含原版没有的黑点")
    removed = original & ~screened
    if not cfg.protect or not removed.any() or not screened.any():
        return screened.copy(), 0
    n_kept, kept = cv2.connectedComponents(screened.astype(np.uint8), connectivity=8)
    if n_kept <= 2:  # counts background as well
        return screened.copy(), 0
    n, gaps, stats, _ = cv2.connectedComponentsWithStats(removed.astype(np.uint8), connectivity=8)
    side = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    eligible = np.ones(n, bool) if cfg.max_side == 0 else (side <= cfg.max_side)
    eligible[0] = False
    gap_id, kept_id = _contacts(gaps, kept, eligible)
    degree = np.bincount(gap_id, minlength=n)
    kept_area = np.bincount(kept.ravel(), minlength=n_kept)
    smaller = np.full(n, kept.size, np.int64)
    np.minimum.at(smaller, gap_id, kept_area[kept_id])
    limit = cfg.min_ratio * stats[:, cv2.CC_STAT_AREA]
    enough = (smaller > limit) if cfg.strict else (smaller >= limit)
    accept = eligible & (degree == 2) & enough
    return screened | accept[gaps], int(accept.sum())


def _thresholds(rgb: np.ndarray, cfg: Config, zz):
    """Reuse the same first-pass sums for the two background estimates."""
    gray = zz.to_gray(rgb).astype(np.uint8)
    h, w = gray.shape
    r = cfg.size // 2
    box = zz.box_sum_cv
    total = box(gray, r)
    counts = zz.window_counts(w, h, r)

    def normalize(weight):
        # Preserve the upstream order of operations at equality boundaries.
        paper = gray >= (weight / 100.0) * total / counts
        n = box(paper.astype(np.uint8), r)
        mean = box(gray * paper, r) / np.maximum(n, 1)
        fg = np.where((n == 0) | (gray >= mean), 255.0,
                      np.minimum(255.0, gray * 256.0 / np.maximum(mean, 1.0)))
        y, x = h // 10, w // 10
        central = fg[y:h-y, x:w-x].astype(np.uint8)
        t = zz.otsu(np.bincount(central.ravel(), minlength=256))
        return fg, int(t)

    f1, t1 = normalize(cfg.weight)
    original = f1 < t1
    del f1
    f2, t2 = normalize(cfg.second)
    second = f2 < (t1 if cfg.threshold == "shared" else t2)
    return original, second, t1, t2


def predict(rgb: np.ndarray, cfg: Config = Config(), *, source: Path = SOURCE) -> Prediction:
    """Process one RGB uint8 page at native resolution, without despeckling."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size or rgb.dtype != np.uint8:
        raise ValueError("请输入非空 H×W×3 RGB uint8 图像")
    zz = load_zigzag(source)
    if cfg.second is None:
        binary, info = zz.process(rgb, size=cfg.size, weight=cfg.weight, backend="cpu",
                                  upsample=False, despeckle=0)
        z = binary == 0
        return Prediction(z, z, z, int(info["threshold"]), None, 0)
    z, branch, t1, t2 = _thresholds(rgb, cfg, zz)
    p = screen(z, branch, cfg.radius)
    q, restored = protect(z, p, cfg)
    return Prediction(z, p, q, t1, t2, restored)


def main():
    from PIL import Image
    ap = argparse.ArgumentParser(description="ZigZag 双权重筛查与局部连通性保护")
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path, help="输出无损 PNG 文件")
    ap.add_argument("--source", type=Path, default=SOURCE, help="作者的 zigzag.py")
    ap.add_argument("--size", type=int, default=30)
    ap.add_argument("--weight", type=int, default=100)
    ap.add_argument("--second", type=int, default=60)
    ap.add_argument("--single", action="store_true", help="只运行原版 ZigZag")
    ap.add_argument("--threshold", choices=["shared", "independent"], default="shared")
    ap.add_argument("--radius", type=int, default=1, help="0 为仅取交集，1 为一步邻域")
    ap.add_argument("--no-protect", action="store_true", help="关闭模块 B")
    ap.add_argument("--max-side", type=int, default=12, help="删除块外接框长边上限，0 表示不限制")
    ap.add_argument("--min-ratio", type=float, default=4, help="最小面积比，0 表示不限制")
    ap.add_argument("--strict", action="store_true", help="使用严格大于")
    args = ap.parse_args()
    if args.output.suffix.lower() != ".png" or args.output.resolve() == args.input.resolve():
        ap.error("请另选一个 PNG 文件作为输出，不能覆盖原图")
    cfg = Config(size=args.size, weight=args.weight, second=None if args.single else args.second,
                 threshold=args.threshold, radius=args.radius, protect=not args.no_protect,
                 max_side=args.max_side, min_ratio=args.min_ratio, strict=args.strict)
    with Image.open(args.input) as im:
        rgb = np.asarray(im.convert("RGB"))
    res = predict(rgb, cfg, source=args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(res.binary()).save(args.output)
    print(f"{args.output}  T1={res.t1}  T2={res.t2}  "
          f"保留 {res.restored_blocks} 块，共 {np.count_nonzero(res.final & ~res.screened)} 像素")


if __name__ == "__main__":
    main()

