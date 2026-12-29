# ZigZag 文档二值化复现与细小符号保护

数字图像处理课程设计。基于 [Bloechle 等的 DocEng 2024 论文](https://doi.org/10.1145/3685650.3685661) 和 [ZigZag 1.6.0](https://github.com/Bloechle/zigzag)。保留作者的 Python 实现，便于比较各阶段输出。

| 输出 | 对应实现 | 作用 |
|---|---|---|
| Z | src/zigzag.py | 固定窗口参数 30、权重 100 的原版前景 |
| P | src/zigzag_protect.py | 增加权重 60 的辅助分支，使用主分支阈值抑制透印 |
| Q | src/zigzag_protect.py | 修复筛查误删的连笔，长边上限 16，面积比下限 2 |
| R | src/protect_r.py | 依据邻字尺度、基线位置和配对关系恢复独立符号 |
| Rplus | src/plus.py | 仅复核新增候选的局部对比度、相对墨色和外圈过渡；CSV 中记为 R+ |

## 快速运行

在仓库根目录运行。建议使用独立 Python 环境。安装依赖后可以直接处理自己的图像，无需下载实验数据。输出目录应为新目录，以防覆盖已有结果。

~~~sh
python -m pip install -r requirements.txt
python src/plus.py input.jpg results/my_page
~~~

将 input.jpg 换为自己的图片路径。若已解压组内交接包，可直接运行以下示例。

~~~sh
python src/plus.py ../data/lite/02_supplement/DIBCO2017/img/4.bmp results/demo
~~~

## 复现实验

将 data 与仓库文件夹并排放置。组内交接包已按此结构整理。公开代码不附带第三方原图。从 sources 查找来源和相对路径清单。模拟模板另随交接包提供。

| 相对于仓库的位置 | 内容 |
|---|---|
| ../data/original/ | 01_original/WEZUT 和 03_metadata，176 张照片与共享文本 |
| ../data/lite/ | 02_supplement 和 03_metadata，40 对 DIBCO 页面、87 对 Jung、50 张公式图、50 张阴影掩膜 |
| ../data/DIBCO2013/ | OriginalImages 和 GTimages，16 对验证页 |
| ../data/synthetic/ | template.npz、new/ 下 24 个模板和 exams/ 下 12 个模板，合成 40 页退化样本及 12 页模拟试卷 |

~~~sh
python src/run_baseline.py --phase full --data-root ../data --include-qualitative
python src/measure.py
python src/bench.py
python src/summarize.py
python verify.py
~~~

1. 基线脚本评估 40 页 × 8 个配置，保存到 results/reproduced。将 full 改为 pilot 可试跑 3 页，完整核对前需再运行 full。可选定性输出仅使用 WEZUT 前 6 张和 Jung 前 3 张。原实验 Sauvola 使用 scikit-image，已安装时优先使用，未安装则用 OpenCV 的镜像边界局部均值与标准差计算，后端写入 config.json。
2. measure 和 bench 分别运行合成实验、真实页实验。bench 另外核对 Q 的逐页输出摘要。summarize 汇总到 results/stages，重复运行会更新同名实验结果。无需重新训练或下载模型。
3. reference 保存论文原始记录。verify 核对基线混淆矩阵、五阶段像素计数、符号明细与分组计数。耗时随硬件而变。基线 F1 用 0 至 1 表示，阶段 F1 用百分数。两份消融汇总 CSV 用于查阅，以上命令不重新搜索参数或重算所有消融变体。

## 数据边界与引用

WEZUT 仅用于定性示例，缺作者附加字符框。未取得 DocEng’22 的 48 张照片与 Nabuco 的 35 对图像，不能据此复算论文全部表格。2016—2018 年 40 页用于开发，2013 年 16 页用于连通保护验证，对后续符号方法仅作复测。模拟试卷的覆盖率不能直接解释为手机实拍 OCR 准确率。

代码随附 AGPL-3.0 许可。数据授权独立，见 THIRD_PARTY_NOTICES.md。
