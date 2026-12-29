# 来源和使用范围

- src/zigzag.py 保留 Jean-Luc Bloechle 的 ZigZag 1.6.0 原始实现与版权声明。Jean-Luc Bloechle, Jean Hennebert, Christophe Gisler. ZigZag: A Robust Adaptive Approach to Non-Uniformly Illuminated Document Image Binarization. ACM DocEng 2024. DOI 10.1145/3685650.3685661. https://github.com/Bloechle/zigzag
- 复现及优化代码沿用随附的 GNU AGPL v3。此次整理调整了相对路径、数据读取、结果目录，增加可选 Sauvola 备用实现和结果核验脚本。NumPy、OpenCV、Pillow、可选 scikit-image 由使用者另行安装。
- WEZUT OCR v1.00 作者为 Hubert Michalak、Krzysztof Okarma。该数据仅供教育和研究，复制时保留版权声明、作者姓名和原说明，修改需事先取得书面许可。请引用 Michalak & Okarma, Sensors 20(10), 2914, 2020, DOI 10.3390/s20102914。完整声明在数据目录 01_original/WEZUT/_readme.txt。
- DIBCO 2013 来源 https://utopia.duth.gr/~ipratika/DIBCO2013/benchmark/dataset/DIBCO2013-dataset.rar 。其余原始链接见 sources/original.tsv、sources/lite.tsv。精简版仅选取部分样本。请分别遵循各数据集发布方的使用、引用和再分发要求。代码许可不涵盖数据。
