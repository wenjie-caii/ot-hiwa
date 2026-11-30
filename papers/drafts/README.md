# GCOT 论文草稿

- [LaTeX 主稿](../iclr2025_conference.tex) 使用随附的样式、参考文献文件和 `figures/` 中的图片。仓库根目录的 [GCOT.pdf](../../GCOT.pdf) 由此版本编译。
- [实验部分草稿](实验部分草稿.md) 是最新改写的第四章。正文图片位于 `../figures/`，交通仿真汇总位于 `experiment_summary.json`。第四章的新稿目前单独保存在 Markdown 中。
- [实验完整讲解](实验完整讲解.md)、[评价指标推导](GCOT实验指标逐项推导与读图.md)和[对照方法说明](GCOT与对照模型数学说明.md)是配套参考资料，保留历史实验记录。

进入上一级 `papers/` 目录后使用 XeLaTeX 编译主稿，命令为 `latexmk -xelatex iclr2025_conference.tex`。
