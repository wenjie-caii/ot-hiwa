# OT-HiWA

**快速导航 / Quick navigation:** [核心算法](src/) · [Hyser 1000点五折结果](experiments/hyser/expanded_five_trials/results_formal_full1000_Qfixed/final/) · [Hyser 多方法对比](experiments/hyser/expanded_five_trials/results_3D_5D_unified/sa_wa_dad_full1000/) · [DANDI](projects/dandi-000138-hiwa-4d/) · [历史归档与整理清单](CLEANUP.md)

**目录入口：** [实验总览](experiments/) · [研究文档](docs/) · [算法模块](src/) · [论文材料](Writing/) · [自动化工作流](.github/) · [HySeR 五试次索引](experiments/hyser/expanded_five_trials/INDEX.md) · [DANDI 结果索引](projects/dandi-000138-hiwa-4d/results/)

## Paper

- [GC-HiWA English PDF](papers/GC-HiWA_EN.pdf)
- [GC-HiWA 中文 PDF](papers/GC-HiWA_CN.pdf)

The manuscript PDFs above are the project-specific copies previously published in the separate `papers` repository. They are included here so the code, evidence record, and paper can be reviewed from one repository.

## Current research line

The active, evidence-backed line is **GC-HiWA v2: applicability-aware unsupervised coordinate alignment**. It attempts to recover a declared structured orthogonal coordinate map only when two unpaired domains share geometric group structure; otherwise it abstains with explicit numerical and geometric reasons. Its primary application is uncalibrated cross-device / cross-view 3-D pose coordinates, using the structured family \(I_J\otimes SO(3)\), rather than an unrestricted rotation in \(O(3J)\).

What is currently supported is deliberately narrow:

- known-truth synthetic recovery and explicit abstention boundaries;
- controlled Panoptic multi-view pose recovery with withheld camera calibration and shuffled target frames;
- a label-free ROCA branch-selection rule that abstains when its determinant branches are not sufficiently qualified.

This repository does **not** currently support the claim that GC-HiWA universally improves cross-domain transfer or real cross-device semantic action recognition. The pending semantic-action validation is documented and frozen in `docs/research/真实语义动作验证的数据接入与冻结协议_2026-07-25.md`.

The canonical mathematical contract and evidence record are:

- `docs/research/OT-HiWA项目进度总览_从零理解_2026-08-07.md`（首次阅读建议从这里开始）
- `docs/research/GC-HiWA_v2_数学合同、适用性诊断与Panoptic验证_2026-07-23.md`
- `Writing/GC-HiWA_v2_论文草稿.tex`（公开论文 PDF：[`papers/GC-HiWA_CN.pdf`](papers/GC-HiWA_CN.pdf)）
- `docs/research/GC-HiWA_v2_完整研究笔记_Obsidian.md`
- `Writing/终稿审查清单.md`
- `docs/GC-HiWA_v2_仓库说明与复现指南.md`（仓库结构、运行入口与证据边界）

## Reproducing the current verified checks

```powershell
pip install -r requirements.txt
$env:PYTHONPATH = "$PWD\src;$PWD\src\cc_hiwa;$PWD\experiments\hiwa;$PWD\experiments\roca"
python -m pytest tests -q
python experiments/synthetic/verify_gc_hiwa_v2_evidence.py
python experiments/synthetic/run_gc_hiwa_boundary_benchmark.py --seeds 2201 2202 2203 2204 2205 --scenarios isospectral_nonorthogonal --methods soft_transport_oracle_component soft_roca --tag local_isospectral_audit
```

The synthetic runner uses no labels, true rotation, pairing, or deformation during fitting; these quantities are evaluation-only. In the isospectral nonorthogonal condition, the source and target covariance spectra are deliberately identical, yet the method must abstain through the combined fit, convergence, and ROCA checks. The Panoptic protocol and its exact commands are recorded in the canonical mathematical contract above because the underlying data are not bundled.

## Hyser 实验：无监督 Hard HiWA 与 Soft-GCOT 的双层层级 OT

本仓库的 Hyser（肌电–手指力量）实验与上面的 GC-HiWA v2 / Panoptic 研究主线**分别管理，不能把两者的成果或验证范围混为一谈**。

**后续所有实验者与 AI 协作者必须先阅读 [Hyser 实验规范 README](experiments/hyser/README.md) 及 [评价合同](experiments/hyser/RESEARCH_OBJECTIVE_AND_EVALUATION.md)。**

核心研究对象是含 **簇级传输 P、簇内传输 Q 的两层层级 OT**。必须同时报告：每簇对运输成本及 P/Q、层级加权运输代价、**含两层熵项的完整目标函数**、统一无监督参考下的层级评价、整体等权经验 W₂²（重要辅助）及训练后配对诊断。**普通 W₂² 不能代替两层 OT 作为唯一排名依据。**

**严格禁止数据泄漏：**目标训练分组和软隶属必须从目标域**独立**学习，簇级 P 自主学习；采集得到的真实同步配对不得用于训练、初始化、选种子、固定 P，也不得将源域训练标签复制给目标域。仅在模型训练完成后，为了两边图上相同颜色代表同一批同步样本，才可将源域**可视化标签**按真实同步索引复制给目标域着色。旧的此类泄漏实验只保留为**组级监督诊断**，不能混入无监督对照。

历史 Hyser 数值主要来自对提供的 GCOT/HiWA 公式的本地移植，而非直接执行原始远程包。目前已有部分两层运输项、整体 W₂² 和温度消融，但**全部簇内 Q、完整层级正则目标与共享层级参考指标尚未全部补齐**；不得以整体 W₂² 补写缺失的层级指标。

## Historical TACO / MiHiA line

The remaining runner description and method table describe an earlier neural--movement development line. They remain useful as historical code and negative applicability evidence, but they are not the current primary claim and must not be cited as independent validation of GC-HiWA v2.

Successful mainline runs automatically commit and push only their generated JSON and figures. Use `--no-sync-results` only for a local dry run; automatic sync refuses to proceed if unrelated changes are already staged.

| Method | Contract |
|---|---|
| Hard HiWA | Original HiWA using hard labels from unlabeled learned prototypes. |
| Soft-GCOT HiWA | Weighted full-support soft groups, $P$, all $Q_{ij}$, and HiWA ADMM. Representative guidance, anchors, component conditioning, Joint-Prototype, and ROCA are off. |
| Sparse approximation | Computational top-membership approximation to Soft-GCOT HiWA; never a silent replacement. |
| Soft-GCOT HiWA + ROCA | Soft-GCOT HiWA over both determinant components; unlabeled representative orientation selects the branch and emits a warning. |

Key paths: `src/hiwa/` (reference HiWA), `src/cc_hiwa/` (soft and exploratory extensions), `experiments/hiwa/` (runners), `docs/taco/` and `docs/hiwa/` (paper notes). See `docs/research/TACO-faithful_Soft-GCOT_HiWA_audit_2026-07-11.md` and `experiments/results/taco_faithful_baseline_20260711_minimal.md`.


## Hyser：46次真实无监督层级OT与SA/WA/DAD/HiWA对照

[Hyser两层OT项目规范](experiments/hyser/README.md) · [最终实验报告](experiments/hyser/final_benchmark_20261118/README.md) · [完整46条两层运输/熵/W₂²数值](experiments/hyser/final_benchmark_20261118/results_all_46.csv) · [二维散点图](experiments/hyser/final_benchmark_20261118/figures/scatter_all_methods_2D.svg) · [三维散点图](experiments/hyser/final_benchmark_20261118/figures/scatter_all_methods_3D.svg)。

新增SA、WA、DAD-3D改编、HiWA-SSC、HiWA-GMM，与已有Hard/Soft合计46条评价。使用三种两域独立分组共享参考对最终R重新求两层层级OT完整目标J，保留整体W₂²作为辅助。**参考分组不同会改变算法排名**，且DAD不是原作者MATLAB直接运行。严格禁止可视化同步配对标签进入训练；当前仅一个试次，不能视为跨试次验证。
