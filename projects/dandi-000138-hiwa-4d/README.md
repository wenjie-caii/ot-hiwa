# DANDI:000138 实验 · 2026-11-19 研究收尾入口

**当前研究结论已冻结：**未证实 Soft-GCOT 稳定优于 Hard-HiWA，低无配对运输成本不能证明真实神经—运动样本对应；本数据实验不再围绕“画出漂亮几何对齐”追加调参。原始结果、旧错误、合成控制和严格无监督对照均保留不删。

**请从这里开始阅读：**

- [**最终实验总结：研究路线、实测结果、成功与失误、科研判断**](archive/FINAL_EXPERIMENT_SUMMARY_ZH.md)
- [**下一次实验标准流程：先检查数据、设定问题和停止门槛，再实验与分析**](archive/NEXT_EXPERIMENT_WORKFLOW_ZH.md)
- [**全部模型与参数：Hard/Soft/PyHiWA、真实 SA/WA/改编 DAD、未运行基线的严格区分**](archive/METHODS_AND_PARAMETERS_ZH.md)
- [**实验代码、结果、图像、原始数据 SHA、Phase1C 与 DANDI-only 工作流索引**](archive/ARCHIVE_AND_PROVENANCE_INDEX_ZH.md)

**时间线提醒**：下方是各历史阶段原样保留的记录，部分更早的“下一步计划”后来已完成，部分原始100 test试次已被探索性重复查看；关于**本次项目的最终状态**请以上面的归档为准。**Hyser 属于独立项目，本分支不修改 `experiments/hyser/`。**

---

# DANDI 000138 · 四维 HiWA / Soft-GCOT 严格无监督实验

**[正式结果与历史诊断分类索引](results/README.md)**。

## 2026-11-19 · PCA4 与 FA4 在真实162维神经数据上的实际对照（首个内部验证）

**已运行并保存结果，不是计划。** 原DANDI:000138完整NWB历史文件SHA核对成功（1188ddf5...），重新分箱162神经元、sqrt、40ms时间平滑，分别在原400个train trials的**320 trial训练/80 trial验证**重新拟合PCA4和FA4，原100 test trials完全不用；Target始终为原4D手位置/速度。所有源/目标分簇独立，Hard/Soft完整求解P/Q/R，K4/每域160实际OT点、相同外500/内20/样本Sinkhorn45/组Sinkhorn200、3共同求解种子42—44。不使用跨域样本配对或真实行为标签参与拟合。实测FA4在7个EM迭代收敛。

| 指标 | PCA4 | FA4 |
|---|---:|---:|
| 神经KMeans轮廓系数 | **0.351** | 0.334 |
| 验证簇与运动方向归一化互信息 | **0.119** | 0.114 |
| Hard未配对验证自由W2²（各自表征尺度） | 0.416 | **0.360** |
| Hard物理位置10%容差命中 | 6.42% | **9.06%** |
| Hard物理速度30°容差命中 | 13.33% | **18.02%** |
| Soft物理位置10%容差命中 | 6.63% | **8.33%** |
| Soft物理速度30°容差命中 | 14.29% | **15.57%** |
| Hard严格ADMM | 3/3 | 3/3 |
| Soft严格ADMM | 0/3 | 0/3 |

**结论不能写成FA完全成功或数据已达上限。** 同一val的随机目标位置命中10%、速度方向13.20%，PCA4直接最近邻（恒等R）位置10.61%、方向17.39%。FA4 Hard略改善PCA4 Hard但位置仍低于随机候选，方向也不明显超过PCA无旋转；两个表征的神经簇运动语义都弱。FA4变更源域测度，不可仅凭两个表征的W2数值差异宣布物理迁移优劣；Soft未数值收敛，不能宣称Soft机制失败。应在原400训练试次内多个独立折复核，再考虑适合运动语义的非线性/时滞/3D嵌入，而不是反复利用已有100 test trials挑参。

[完整中文实验结果和多种评价](results/PCA4_FA4_inner_validation/DANDI_PCA4_FA4_REPORT_ZH.md) · [PCA4/FA4聚类信息图](results/PCA4_FA4_inner_validation/DANDI_PCA4_FA4_FEATURE_CLUSTER_COMPARISON.png) · [Hard/Soft真实物理匹配与无配对W2对照图](results/PCA4_FA4_inner_validation/DANDI_PCA4_FA4_HARD_SOFT_PHYSICAL_OT.png) · [逐种子完整P、R与P/Q误差审计JSON](results/PCA4_FA4_inner_validation/DANDI_PCA4_FA4_INNER_VALIDATION_RESULTS.json) · [可复现原始NWB实验代码](code/compare_pca4_fa4_inner_train_ot.py)

---



## 2026-11-19 · 原作者源码审计、实际代码修复、合成与真实数据再验证

**关键结论：**独立转写 MATLAB 的一整轮HiWA更新，与我们的R/P/Q/ADMM计算在浮点精度内一致；从Git历史读取修复前求解器，与修复后默认模式比较所有R/P/16组Q和迭代历史**差异为0**。没有发现导致原失败的核心公式转置错误。真正的代码缺失是原GCOT可选projections接口调用不存在的zip_gcot.preprocessing模块，现已补全，新增源/目标各自组子空间投影及训练边际的无配对旋转初值，**不改变归档默认求解**。

**正向对照：**在原作者式D6环境维、d2簇内在维度、S5的三组合成数据中，12次作者预算和当前预算/投影对比均恢复≥99.8%真实组P质量。以前失败的D4/K4合成数据在TRAIN协方差谱旋转暖启动后，完整原Hard P/Q/R求解达到清晰簇100%、重叠簇约99%真实类迁移。

**真实DANDI上仍未恢复：**新Hard/Soft的完整P/Q/R训练及rank2/rank3本地子空间投影没有让运动位置/方向跨试次匹配优于恒等旋转，说明纯初始化改变尚无法解决当前表示的物理对齐。原100测试trial此前已反复观察，后续表示选择要在训练trial内部验证。

[完整审计、算法修复证据和数值结论](CODE_AUDIT_AND_FIX_2026-11-19.md) · [独立MATLAB公式检查](results/author_matlab_code_audit/HIWA_AUTHOR_SOURCE_AUDIT_REPORT.md) · [修复前后完全一致的回归及暖启动正向对照](results/hiwa_source_code_repair/HIWA_CORRECTED_INITIALIZATION_REPORT.md) · [新完整P/Q/R真实数据报告](results/hiwa_repaired_full_pqr_dandi/HIWA_DANDI_REAL_SOURCE_CODE_CORRECTION_REPORT.md)

---



## 2026-11-19 · 第一轮前提实验已完成（含失败的正向对照）

**结论：有运动相关的神经簇结构，但目前不能直接启动Hard/Soft大规模对比。** PCA4神经硬簇与瞬时速度八方向的标准化MI=0.110（试次置换95%界限0.0367），与手部位置象限MI=0.307。真实跨试次物理1NN检索：Hard五种子位置10%容差平均10.44%、速度30°容差平均18.36%，恒等匹配9.69%、20.29%；Hard仅2/5初值有明显物理改善，Soft 0/5且严格ADMM0/5。

**最重要的正向对照**：我们新生成了已知存在真实正交R*且各域独立采样的四维四簇数据（实际拟合中隐藏真R和真簇对应）；原P/Q/R随机初始化求解器并未稳定恢复真实簇迁移：清晰分簇情况下Hard约25%、Soft约41.7%。同一组合成数据采用完全无配对的训练协方差主轴16符号候选，并用训练OT选最佳，测试真实簇迁移达到100%。这意味着不能把真实神经实验的全部失败归因于数据：**当前求解路径、初始化、可辨识性都有问题**。但这个谱初值原样用于真实DANDI，实际位置/方向命中未获改善，不能直接宣称已找到解决方案。

**阶段决策：先检验并修正求解器在明确可对齐分布上的可靠性；随后在400训练trial内部比较PCA4与FA4、运动语义与子空间，再继续完整P/Q/R、WA/Hard/Soft的严格对照。** 不使用已经检查过的100测试trial持续选择超参数。

[完整阶段Ⅰ研究决策与下一阶段门槛](results/phase1_preflight/PHASE1_RESEARCH_DECISION_20261119.md) · [真实簇语义和位置速度匹配](results/phase1_preflight/PREFLIGHT_REPORT.md) · [原随机Hard/Soft P/Q/R正向对照](results/phase1_synthetic_control/SYNTHETIC_POSITIVE_CONTROL_REPORT.md) · [合成数据的谱识别对照](results/phase1_spectral_control/SPECTRAL_GEOMETRY_POSITIVE_CONTROL_REPORT.md) · [真实谱初始化否定性实验](results/phase1_real_spectral_control/DANDI_TRAIN_ONLY_SPECTRAL_GEOMETRY_REPORT.md)

---



**现行有效版本（2026-11-18）：源域与目标域分别独立分组；真实同步样本对应只在训练完成后用于评价和着色。**

**下一阶段实验计划已记录：** [PCA4/FA4、Isomap低维几何、自动簇的运动意义、独立测试集跨域1NN匹配、真实位置容差命中率与速度方向准确率](NEXT_STAGE_EXPERIMENT_PROTOCOL.md)。该文件是待实施方案，现有正式实验结果未改变。


> [!CAUTION]
> 2026-11-17 曾将源域可视化标签复制给目标域参与训练，因此之前的源域唯一分组、固定 Soft、边界自适应 Soft 等结果仅属于**组级监督诊断**，不是正式无监督实验。原资料保留在 [历史 README](HISTORICAL_GROUP_SUPERVISED_README.md) 与 [专项审计](GROUP_LABEL_LEAKAGE_AUDIT.md)。

## 全量数据点云图库（2026-11-18）

**原始数据不缺点：500 trials×35 windows=17,500个时间窗/域；400个训练试次含14,000点，100个独立测试试次含3,500点；单个GCOT求解过程只是每个域按四个独立Hard K-means簇抽40点，共160点。**旧传输计划图只出现160个点是该次求解器抽样数量，不代表整个实验数据只有160点。

本次仅从已冻结独立分组4D数据和已训练Hard/Soft seed42的R重绘，**没有重新训练模型**。神经162通道以运动开始时刻为中心取−100至+600ms、20ms窗口，sqrt放电率、40ms高斯时间平滑、训练集zscore、训练集PCA(4)；目标使用hand position x/y和velocity x/y各自训练集zscore。PCA四维累计解释标准化神经方差 **13.06%**；没有额外做PCA白化，进GCOT前两域分别按训练RMS半径归一化。

![点数对照](results/full_scatter_gallery/POINT_COUNTS_14000_TRAIN_3500_TEST_160_OT.png)

![3500完整测试点4栏六投影，同步物理样本只在训练后着色](results/full_scatter_gallery/TEST_3500_all_4D_projections_common_postfit_colors.png)

![14000完整训练点4栏六投影，同步物理样本只在训练后着色](results/full_scatter_gallery/TRAIN_14000_all_4D_projections_common_postfit_colors.png)

**完整图像与数据审计：** [7张全量散点图图库](results/full_scatter_gallery/FULL_SCATTER_GALLERY.md) · [两域独立训练Hard分组（14000点）](results/full_scatter_gallery/TRAIN_14000_all_4D_projections_independent_HARD_Kmeans.png) · [两域独立测试Hard分组（3500点）](results/full_scatter_gallery/TEST_3500_all_4D_projections_independent_HARD_Kmeans.png) · [两域独立Soft原型分组（3500点）](results/full_scatter_gallery/TEST_3500_all_4D_projections_independent_SOFT_prototype.png) · [17500全部时间窗（6投影）](results/full_scatter_gallery/ALL_17500_all_4D_projections_independent_HARD_Kmeans.png) · [逐行原始索引/样本计数/处理参数](results/full_scatter_gallery/FULL_SCATTER_DATA_AUDIT.json)

---
## 目标域几何处理实验（2026-11-18）

**研究问题：仅在目标手部运动域做训练数据拟合的尺度/相关性/可逆非线性边际处理，能否改善与神经域的无配对四维对齐？** 保持 Source 完全不变、原17500/14000/3500/160数据层级、两域独立分组、组级 P 自由最优传输。测试同步关系仅用于所有训练之后的评价与着色。

四种**预先约定**的目标域处理：identity、位置/速度各2D的正则化白化 block_zca、四维整体正则化白化 full_zca、逐维可逆 arcsinh 长尾压缩。所有处理参数仅从目标域14000个训练样本学习；改变目标处理后仅在目标域重新学习 Hard KMeans 和 Soft 原型，绝不从源标签继承。

**五种随机种子（42–46）完整 GCOT 结果**。每种方法学习的对齐结果先按对应目标变换的逆映射返回**同一原始标准化手部坐标系**，再比较原始目标全域自由OT与同步 R²；两域独立抽样的200+200测试点和原来的500外循环预算不变。

| 目标域方法 | 训练协方差谱L₂差↓ | Hard 原始空间全域 OT↓ | Soft 原始空间全域 OT↓ | Hard 原始空间 R²↑ | Soft 原始空间 R²↑ |
|---|---:|---:|---:|---:|---:|
| identity | 0.02223 | 0.37935 | **0.38006** | -1.02398 | -1.45981 |
| 位置/速度 block_zca | **0.01513** | 0.37321 | 0.37681 | -1.02563 | -1.45878 |
| 四维 full_zca | 0.11980 | **0.35244** | 0.38218 | **-0.98558** | **-1.29953** |
| 单维 arcsinh | 0.03990 | 0.48984 | 0.59019 | -1.60107 | -1.78388 |

**结论：**四维正则化白化对Hard全域OT有约7%数值改善，也使Soft同步 R² 较负值有所缓和，但没有任何一种方案在原始目标空间恢复可靠同步点对应；即使未变换原始点对的恒等R²约−0.7965，仍好于这次训练所得的全部均值。单侧 arcsinh 非线性压缩明显恶化表现。协方差谱看起来像不等于配对准确。Hard严格ADMM 5/5，Soft全部0/5；绝不声称Soft已经充分收敛。

![Hard模型：四种目标变换后的完整3500点源目标重叠六投影](results/target_only_geometry_full/HELDOUT_SOURCE_TARGET_OVERLAY_HARD_six_projections.png)

![Soft模型：四种目标变换后的完整3500点源目标重叠六投影](results/target_only_geometry_full/HELDOUT_SOURCE_TARGET_OVERLAY_SOFT_six_projections.png)

![源域目标域协方差谱与内在距离分布差异](results/target_only_geometry_full/TRAIN_ONLY_COVARIANCE_SPECTRA_AND_DISTANCE_QUANTILES.png)

![目标域原始4D与各变换六组二维投影](results/target_only_geometry_full/TARGET_TRANSFORMS_TEST_3500_six_projections.png)

[完整试验报告、全部数值、完整训练/测试可视化](results/target_only_geometry_full/TARGET_TRANSFORM_REPORT.md) · [逐种子JSON与训练处理参数](results/target_only_geometry_full/TARGET_TRANSFORM_RESULTS.json) · [可复现源码](code/run_target_only_geometry_ablation.py)

**更直接的后验检验（不参与训练）**：在原3500测试点中抽取100,000对来自不同试次的真实同步点对，比较源/目标之间的点内欧氏距离是否相互对应。由于任何全局正交R都保留Source两两距离，距离一致性是刚性同步对齐的必要条件。实测 Pearson 相关：原目标 **0.0602**，位置/速度分块白化 **0.0667**，全四维白化 **0.0663**，arcsinh **0.0549**；均极弱。这比只看点云外形更直接地提示：**当前四维神经与手部运动表示没有可由正交R恢复的强同步刚性几何对应**。但不能排除非线性、时滞、噪声或更高维潜在关系。该诊断严格在训练后评价，不用于超参选择。

![真实同步样本的域内距离关系，目标四种变换均不具有显著强刚性结构](results/target_only_geometry_full/POSTFIT_ONLY_PAIRED_DISTANCE_PRESERVATION.png)

[后验距离相关性和样本审计](results/target_only_geometry_full/POSTFIT_DISTANCE_GEOMETRY_AUDIT.json)
**设计局限：**目标域变换后独立目标KMeans也重新拟合，160个目标训练抽样点随变换改变，因此不完全是固定点集的纯变换消融；5个初始化不是独立受试者重复。没有按测试R²选择任何目标变换参数，不应仅凭这次探索结果声称方案优于原始基线。对于真正非线性跨模态关系，单侧变换加正交R并不保证能够恢复。

---
## 数据、方法与严格隔离

- **数据保持不变：**DANDI:000138、4D 神经 PCA / 4D 手部位置速度、500 trials × 35 = 17,500 窗口、原400/100个试次独立划分（14,000训练、3,500测试）。每域按原实验训练集统计作 RMS 归一化；未另行抽取250对样本。
- **原版 PyHiWA Hard：**原始 [hiwa_original.py](code/hiwa_original.py) 数值求解器，X、Y分别独立 K-means，5 seeds，最多500外循环。
- **同核 GCOT Hard：**X、Y各自独立 K-means 硬组，在同一 [ZIP-GCOT hierarchical_alignment](code/zip_gcot/alignment.py) 中使用 one-hot 组权重。
- **同核 GCOT Soft：**使用原始 [soft_groups](code/zip_gcot/grouping.py) 分别从 X_train、Y_train 独立学习 A、B，绝不从源域同步复制 B；没有固定已知组排列。
- **组级传输 P：**均匀初始化后由组级 Sinkhorn 自由优化；没有 P=I₄/4 的对角真值约束。两种同核模型使用完全相同的每种子训练点池、随机初始化与主数值配置：K=4、40点/组、outer≤500、inner≤20、局部 Sinkhorn 45、组间 Sinkhorn 200、μ=.05、εsample=.1、εgroup=.2、scale=True。
- **信息隔离：**同步索引不得进入聚类、原型学习、R/P/Q求解、初始化或选参；统一散点颜色、配对 MAE/R² 等仅在拟合结束以后计算。全域OT 200+200留出点独立采样。

## 五种随机种子的真正无监督结果

下表为均值 ± 初始化样本标准差。三组使用相同留出样本、坐标尺度和评价公式；只有**同核 GCOT Hard vs Soft**是纯分组机制的同求解器对照。原版 PyHiWA 的数值实现独立，作为历史原版参考。

| 测试指标 | 变换前 | 原版 PyHiWA 独立 Hard | 同核 GCOT 独立 Hard | 同核 GCOT 独立 Soft |
|---|---:|---:|---:|---:|
| **全域自由 OT W₂² ↓** | 0.43948 | 0.40033 ± 0.02187 | **0.37935 ± 0.03739** | 0.38006 ± 0.02701 |
| 同步相对平方误差 ↓ | **1.79266** | 1.89068 ± 0.22460 | 2.01966 ± 0.53277 | 2.45456 ± 0.35169 |
| 同步平均欧氏距离 ↓ | **1.25671** | 1.29230 ± 0.10076 | 1.32886 ± 0.22030 | 1.50859 ± 0.13560 |
| 同步 MAE ↓ | **0.53149** | 0.55162 ± 0.05091 | 0.56308 ± 0.10787 | 0.63677 ± 0.05338 |
| 同步标准 R² ↑ | **-0.79649** | -0.89472 ± 0.22508 | -1.02398 ± 0.53391 | -1.45981 ± 0.35244 |

**关键科学发现：**三种无监督方法都降低全域分布 OT 代价，但没有改善同步神经—运动预测；所有方法的同步 R² 都比变换前的 -0.79649 更低。不能把分布对齐直接解释为准确运动重建。

### 同一个 GCOT 求解器：完整分层 P-Q OT 几何代价

| 留出测试指标（P为拟合所得，重新求解测试Q，不含熵项） | 独立 Hard | 独立 Soft |
|---|---:|---:|
| 变换前完整分层总 OT | 1.85664 ± 0.14978 | 1.85147 ± 0.01055 |
| **变换后完整分层总 OT ↓** | **1.36360 ± 0.04949** | 1.76326 ± 0.02332 |
| 训练 P-Q 几何代价 | **1.33988 ± 0.07432** | 1.86588 ± 0.06379 |
| 训练原始含熵目标 | -11.91720 ± 0.01559 | -15.16207 ± 0.05434 |

**比较限制：**软、硬组条件概率测度不同，分层P-Q几何代价不代表同一固定测度上的严格Wasserstein排名；不同样本支持对应的原始负熵目标也不能仅按越负越好判优。共同固定边际的全域自由OT几乎相同。

### 数值收敛审计

原版 PyHiWA 独立 Hard 在其原始全局旋转变化、局部共识及边缘检查中为 **5/5 通过**；同核 GCOT 独立 Hard 在严格 ADMM 判据中 **5/5 通过**；同核 GCOT 独立 Soft 在严格 ADMM 判据中 **0/5 通过**，全部达到500次外循环上限，尽管宽松历史残差检查为5/5。Q/P边缘误差均通过。**仅停止或迭代耗尽绝不等于已收敛**。因此当前只代表相同计算预算下的结果，不能据此判断Soft可达到的全局最佳水平。

![真正无监督 Hard/Soft OT 与同步误差比较](results/strict_unsupervised_hard_soft/unsupervised_hard_soft_errors.png)

![神经域训练前、Hard后、Soft后及目标域，统一配对着色仅限训练后](results/strict_unsupervised_hard_soft/unsupervised_hard_soft_target_xy.png)

![目标域使用相同样本：训练后源域继承颜色与独立目标训练簇的差别](results/strict_unsupervised_hard_soft/target_visual_labels_vs_independent_training_groups.png)

## 原始证据和复现

- [同核 Hard/Soft 详细报告和全部残差](results/strict_unsupervised_hard_soft/STRICT_UNSUPERVISED_REPORT.md)
- [原版 PyHiWA、同核 Hard/Soft 三组相同测试指标报告](results/strict_unsupervised_hard_soft/THREE_WAY_POSTFIT.md)
- [五种种子 R/P、分层P-Q OT与所有误差的 JSON](results/strict_unsupervised_hard_soft/STRICT_UNSUPERVISED_RESULTS.json)
- [原版独立聚类 PyHiWA 的 500 外循环原始结果](results/strict_unsupervised_original_hiwa500/hard_hiwa_results.json)
- [严格无监督 Hard/Soft 可重现程序](code/run_strict_unsupervised_hard_soft.py)
- [原版 PyHiWA 训练入口](code/run_hard_hiwa.py) · [统一训练后误差计算程序](code/compare_postfit_original_hiwa_gcot.py)
- [原有双域独立分组 NPZ](results/clustering/clustered_4d.npz) · [四维全部六投影](results/strict_unsupervised_hard_soft/unsupervised_hard_soft_target_six_views.png)
- [研究日志](EXPERIMENT_LOG.md) · [泄漏代码审计](GROUP_LABEL_LEAKAGE_AUDIT.md) · [历史组级监督资料](HISTORICAL_GROUP_SUPERVISED_README.md)

保留过去 source_only_fixed_groups、source_only_fixed_groups_outer500、soft_fixedgroup_vs_hard、controlled_hard_vs_soft_PQ 和 boundary_adaptive_trial_cv 目录，以供组级监督诊断复核；**不得混入本次正式无监督基线**。
