# HySeR 五试次实验导航

正式实验与历史探索分离；路径稳定，原始实验记录不改写。

## 正式结果

- [三维 40 次拟合](results_formal_full1000_3D/)
- [修正五维 40 次拟合](results_formal_full1000_Qfixed/)
- [九方法对比与 1000 点独立散点图](results_3D_5D_unified/sa_wa_dad_full1000/ALL_NINE_METHODS_AND_1000_SCATTER_FINAL_ZH.md)
- [三维、五维统一评价与参数预实验](EXPERIMENT_COMPLETE_BASELINES_AND_PARAM_PREFLIGHT_20261119_ZH.md)
- [补充基线与层级参考](SUPPLEMENTARY_BASELINES_HIERARCHICAL_VERDICT_20261119_ZH.md)
- [统一结果目录](results_3D_5D_unified/)

## 代码入口（文件名不变，避免破坏导入与 Actions）

| 类型 | 入口 |
|---|---|
| 数据获取 | [fetch_prepare.py](fetch_prepare.py) |
| 表征与数据准备 | [prepare_five_finger_5d.py](prepare_five_finger_5d.py), [pca_vs_fa_representations.py](pca_vs_fa_representations.py) |
| 层级 OT 求解 | [local_PQR_ADMM_3D.py](local_PQR_ADMM_3D.py), [local_PQR_ADMM_hyser.py](local_PQR_ADMM_hyser.py) |
| 基线 | [sa_wa_dad_dandi_port_full1000.py](sa_wa_dad_dandi_port_full1000.py), [additional_unsupervised_baselines.py](additional_unsupervised_baselines.py) |
| 评价 | [common_force_distance_curves.py](common_force_distance_curves.py), [shared_reference_full_hiwa_audit.py](shared_reference_full_hiwa_audit.py) |
| 绘图 | [fisher_train1000_test250.py](fisher_train1000_test250.py), [aggregate_sa_wa_dad_full1000_gallery.py](aggregate_sa_wa_dad_full1000_gallery.py) |

## 历史探索（完整原始快照）

- [results_1250](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130/experiments/hyser/expanded_five_trials/results_1250)
- [results_3D_best2D_NN](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130/experiments/hyser/expanded_five_trials/results_3D_best2D_NN)
- [results_5D_K4](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130/experiments/hyser/expanded_five_trials/results_5D_K4)
- [results_5D_K5](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130/experiments/hyser/expanded_five_trials/results_5D_K5)
- [results_5finger_physical](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130/experiments/hyser/expanded_five_trials/results_5finger_physical)
- [results_Fisher_only](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130/experiments/hyser/expanded_five_trials/results_Fisher_only)
- [results_K5_3D](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130/experiments/hyser/expanded_five_trials/results_K5_3D)
- [results_PCA_FA_5D_robust120](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130/experiments/hyser/expanded_five_trials/results_PCA_FA_5D_robust120)
- [results_PCA_FA_OT](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130/experiments/hyser/expanded_five_trials/results_PCA_FA_OT)
- [results_automatic_K](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130/experiments/hyser/expanded_five_trials/results_automatic_K)
- [results_best2D_NN](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130/experiments/hyser/expanded_five_trials/results_best2D_NN)
- [results_formal_full1000](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130/experiments/hyser/expanded_five_trials/results_formal_full1000)
- [results_hard_soft_pilot](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130/experiments/hyser/expanded_five_trials/results_hard_soft_pilot)
- [results_soft_GCOT_prototype](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130/experiments/hyser/expanded_five_trials/results_soft_GCOT_prototype)

这些探索不是无效数据；仅从活跃目录移出。旧链接及运行脚本默认输出位置可在原快照查阅。新增实验不覆盖正式结果，先指定独立输出目录。
