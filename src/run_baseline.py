# SPDX-License-Identifier: AGPL-3.0-only
"""Independent evaluation harness; never writes to the downloaded repository/data."""
import argparse
import csv
import hashlib
import importlib.util
import json
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
import cv2
import numpy as np
from PIL import Image
try:
    import skimage
    from skimage.filters import threshold_sauvola
    sauvola_version = skimage.__version__
except ImportError:
    sauvola_version = "OpenCV boxFilter fallback"
    def threshold_sauvola(gray, window_size, k, r):
        x = gray.astype(np.float64)
        def avg(v):
            return cv2.boxFilter(v, -1, (window_size, window_size),
                                 borderType=cv2.BORDER_REFLECT_101)
        m = avg(x)
        std = np.sqrt(np.maximum(avg(x*x) - m*m, 0))
        return m * (1 + k * (std/r - 1))

WORK = Path(__file__).resolve().parents[1]
PROJECT = WORK
SOURCE = WORK / 'src/zigzag.py'
SUP = PROJECT / 'lite'
WEZUT = PROJECT / 'original'
spec = importlib.util.spec_from_file_location('author_zigzag', SOURCE)
zz = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zz)

METHODS = {
    'Otsu': {},
    'Sauvola_w31': {'window_size': 31, 'k': 0.2, 'r': 128},
    'ZigZag_s30_w100': {'size': 30, 'weight': 100},
    'ZigZag_auto_w90': {'size': None, 'weight': 90},
    'ZigZag_s20_w100': {'size': 20, 'weight': 100},
    'ZigZag_s40_w100': {'size': 40, 'weight': 100},
    'ZigZag_s30_w90': {'size': 30, 'weight': 90},
    'ZigZag_s30_w60': {'size': 30, 'weight': 60},
}


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, data):
    if not data:
        return
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def rgb_read(path):
    with Image.open(path) as im:
        return np.array(im.convert('RGB'))


def scores(pred, ref):
    if pred.shape != ref.shape:
        raise ValueError(f'Unequal shapes {pred.shape}, {ref.shape}')
    p, g = pred < 128, ref < 128  # black ink = positive
    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & ~g))
    fn = int(np.count_nonzero(~p & g))
    tn = int(np.count_nonzero(~p & ~g))
    precision = tp / (tp + fp) if tp + fp else float('nan')
    recall = tp / (tp + fn) if tp + fn else float('nan')
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else float('nan')
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=precision, recall=recall,
                f1=f1, accuracy=(tp + tn) / pred.size)


def verify():
    # Hand-calculated confusion matrix: TP=2, FP=1, FN=1, TN=2.
    a = np.array([[0, 0, 255], [0, 255, 255]], np.uint8)
    b = np.array([[0, 255, 0], [0, 255, 255]], np.uint8)
    m = scores(a, b)
    assert (m['tp'], m['fp'], m['fn'], m['tn']) == (2, 1, 1, 2)
    assert abs(m['f1'] - 2 / 3) < 1e-12
    assert scores(a, a)['f1'] == 1
    rng = np.random.default_rng(20261219)
    # Validate the author's local sum and edge pixel count against direct loops.
    for h, w in [(1, 5), (7, 1), (9, 13)]:
        x = rng.integers(0, 256, (h, w), dtype=np.uint8)
        for r in [1, 3, 15]:
            expected = np.zeros((h, w), np.int64)
            counts = np.zeros((h, w), np.int64)
            for y in range(h):
                for col in range(w):
                    patch = x[max(0, y-r):min(h, y+r+1), max(0, col-r):min(w, col+r+1)]
                    expected[y, col] = patch.sum()
                    counts[y, col] = patch.size
            assert np.array_equal(expected, zz.box_sum_cv(x, r))
            assert np.array_equal(counts, zz.window_counts(w, h, r))
    return 'passed: hand-counted metrics, identity case, direct-loop box sums and boundary counts (9 cases)'


def run_method(rgb, name):
    if name.startswith('ZigZag'):
        return zz.process(rgb, mode='binary', upsample=False, backend='cpu',
                          despeckle=0, threshold_offset=0, gamma=1, **METHODS[name])
    gray = zz.to_gray(rgb).astype(np.uint8)  # same RGB-to-gray for every method
    if name == 'Otsu':
        threshold, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        return out, {'threshold': float(threshold)}
    threshold = threshold_sauvola(gray, **METHODS[name])
    return np.where(gray > threshold, 255, 0).astype(np.uint8), {}


def intermediates(rgb, size=30, weight=100):
    """Read actual author-function locals, without reimplementing its pipeline.

    Tracing is used only for illustrations, outside measured experiment calls.
    The callback copies arrays; it never changes the author's local variables.
    """
    import inspect
    source_lines, first_line = inspect.getsourcelines(zz.process)
    capture_line = next(first_line + i for i, line in enumerate(source_lines)
                        if line.strip() == 'del mean_bg')
    captured = {}

    def trace(frame, event, arg):
        if frame.f_code is zz.process.__code__:
            if event == 'line' and frame.f_lineno == capture_line:
                for name in ['gray', 'mask', 'mean_bg', 'fg']:
                    captured[name] = frame.f_locals[name].copy()
            return trace
        return None

    previous = sys.gettrace()
    try:
        sys.settrace(trace)
        zz.process(rgb, size=size, weight=weight, backend='cpu', upsample=False,
                   despeckle=0, threshold_offset=0, gamma=1)
    finally:
        sys.settrace(previous)
    if set(captured) != {'gray', 'mask', 'mean_bg', 'fg'}:
        raise RuntimeError('Author intermediate capture failed; no fallback implementation is used')
    return (captured['gray'].astype(np.uint8), captured['mask'].astype(np.uint8) * 255,
            np.clip(captured['mean_bg'], 0, 255).astype(np.uint8),
            captured['fg'].astype(np.uint8))


def main():
    global SUP, WEZUT
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['pilot', 'full'], required=True)
    ap.add_argument('--data-root', required=True, type=Path, help='Directory containing the two provided dataset packages')
    ap.add_argument('--output-dir', type=Path, default=WORK / 'results/reproduced')
    ap.add_argument('--include-qualitative', action='store_true')
    args = ap.parse_args()
    SUP = args.data_root.resolve() / 'lite'
    WEZUT = args.data_root.resolve() / 'original'
    if not (SUP / '03_metadata/index.csv').is_file():
        ap.error('DIBCO index not found under --data-root')
    cv2.setNumThreads(1)
    outdir = args.output_dir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    check = verify()
    selected = [r for r in rows(SUP / '03_metadata/index.csv') if r['reference_type'] == 'binary']
    if args.phase == 'pilot':
        selected = [next(r for r in selected if r['dataset'] == d)
                    for d in ['DIBCO2016', 'DIBCO2017', 'DIBCO2018']]
    config = dict(data_root=str(args.data_root.resolve()), phase=args.phase, author_version=zz.__version__,
                  author_source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                  harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  python=sys.version, python_executable=sys.executable, platform=platform.platform(),
                  numpy=np.__version__, opencv=cv2.__version__, skimage=sauvola_version,
                  opencv_threads=cv2.getNumThreads(), backend='cpu', methods=METHODS,
                  evaluation='native resolution; no resize; no upsample; black ink positive; per-image macro mean; sample SD ddof=1',
                  timing='single measured call after warm-up per method; RGB input already loaded; includes grayscale conversion; excludes I/O and evaluation; descriptive only',
                  selection='all available DIBCO pairs' if args.phase == 'full' else 'first indexed image from each DIBCO subset',
                  verification=check)
    (outdir / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    warm = np.random.default_rng(0).integers(0, 256, (96, 128, 3), dtype=np.uint8)
    for name in METHODS:
        run_method(warm, name)
    results = []
    for row in selected:
        rgb = rgb_read(SUP / row['input'])
        with Image.open(SUP / row['reference']) as im:
            gt = np.array(im.convert('L'))
        stem = Path(row['input']).stem
        for name in METHODS:
            start = time.perf_counter()
            pred, info = run_method(rgb, name)
            elapsed = (time.perf_counter() - start) * 1000
            if not set(np.unique(pred)).issubset({0, 255}):
                raise ValueError('Non-binary output')
            folder = outdir / 'outputs' / row['dataset'] / name
            folder.mkdir(parents=True, exist_ok=True)
            output = folder / (stem + '.png')
            Image.fromarray(pred).save(output)
            record = dict(dataset=row['dataset'], image=stem, input=row['input'], reference=row['reference'],
                          method=name, width=rgb.shape[1], height=rgb.shape[0],
                          **scores(pred, gt), elapsed_ms=elapsed,
                          size=info.get('size', ''), weight=info.get('weight', ''),
                          threshold=info.get('threshold', ''), output=str(output.relative_to(outdir)))
            results.append(record)
        write_csv(outdir / 'per_image.csv', results)
        print(f"{row['dataset']} {stem}: {len(results)} results", flush=True)
    summary = []
    groups = defaultdict(list)
    for r in results:
        groups[(r['dataset'], r['method'])].append(r)
    for (dataset, method), group in sorted(groups.items()):
        item = dict(dataset=dataset, method=method, n=len(group))
        for metric in ['precision', 'recall', 'f1', 'accuracy', 'elapsed_ms']:
            values = np.array([r[metric] for r in group])
            item[metric + '_mean'] = float(values.mean())
            item[metric + '_sd'] = float(values.std(ddof=1)) if len(group) > 1 else ''
        totals = {k: sum(r[k] for r in group) for k in ['tp', 'fp', 'fn']}
        item['f1_micro'] = 2 * totals['tp'] / (2 * totals['tp'] + totals['fp'] + totals['fn'])
        summary.append(item)
    write_csv(outdir / 'summary.csv', summary)
    if not args.include_qualitative:
        print('DONE ' + str(outdir), flush=True)
        return
    # Descriptive photographed-document outputs; no OCR claims.
    for family, base, indexed in [
        ('WEZUT', WEZUT, rows(WEZUT / '03_metadata/index.csv')[:6]),
        ('Jung', SUP, [r for r in rows(SUP / '03_metadata/index.csv') if r['dataset'] == 'Jung'][:3])]:
        folder = outdir / 'qualitative' / family
        folder.mkdir(parents=True, exist_ok=True)
        for row in indexed:
            rgb = rgb_read(base / row['input'])
            stem = Path(row['input']).stem
            pred, info = zz.process(rgb, size=30, weight=100, backend='cpu', upsample=True, despeckle=0)
            Image.fromarray(pred).save(folder / (stem + '_binary2x.png'))
            if row == indexed[0]:
                for name, arr in zip(['gray', 'mask', 'background', 'foreground'], intermediates(rgb)):
                    Image.fromarray(arr).save(folder / (stem + '_' + name + '.png'))
            (folder / (stem + '_info.json')).write_text(json.dumps(dict(input=row['input'], **info), indent=2), encoding='utf-8')
    print('DONE ' + str(outdir), flush=True)


if __name__ == '__main__':
    main()
