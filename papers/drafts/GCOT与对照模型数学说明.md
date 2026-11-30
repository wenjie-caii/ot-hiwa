# GCOT 与对照模型：数学定义、实现及评价指标

_适用于本次 GC-OT 项目中保存的合成点云、作者神经 demo、DANDI 000688 和 Panoptic 实验。本文以项目代码实际执行的口径为准。_

**先看共同任务：** 把源域点云整体变换到目标域附近。模型拟合阶段不知道哪个源点对应哪个目标点；下面的“对应”都是方法自己从坐标推测的，不是从方向或帧号读来的。

| 方法 | 第一步看什么 | 接下来做什么 | 最后给什么 |
|---|---|---|---|
| WA | 全部源点和目标点之间的距离 | 反复更新软传输与正交矩阵 | 一套整体旋转/反射 |
| SA | 两域各自的主轴 | 对齐两套完整 PCA 基 | 一套基变换 |
| ICP | 当前离源点最近的目标点 | 反复更新最近邻、旋转和位移 | 旋转/反射与平移 |
| CORAL | 两域整体协方差 | 白化源域并调整到目标协方差 | 一套可改变尺度的线性矩阵 |
| HiWA-SSC/GMM | 两域各自的硬分组 | 组间与组内分层匹配 | 共同正交变换 |
| GCOT | 两域各自的软组权重 | 组间与组内分层匹配并求共识 | 共同正交变换 |
| DAD | 低维点云的密度 | 搜索三维方向、平移和二维角度 | 作者神经 demo 的二维对齐输出 |

这里“软传输”表示一个源点可把权重分给多个目标点；“硬分组”表示一个点只进一个组；“软分组”表示一个点可按不同权重参与多个组。下面再把每一步写成公式。模型的**评分指标**另由同目录《GCOT实验指标逐项推导与读图.md》从原始数据和分母开始解释。

## 一、统一记号与问题

源域和目标域分别是 $X\in\mathbb R^{n\times d}$、$Y\in\mathbb R^{m\times d}$，每一行是一个样本。对齐器在**拟合时**只得到两个无序特征集合，不得到真实旋转、类别标签或同帧对应。输出源点 $Z=(z_i)$。本项目中，多数模型写成 $Z=XR^\top$，其中 $R^\top R=I$；ICP 另有平移，CORAL 的矩阵一般不正交。`No adaptation` 取 $Z=X$，只是参照，不是训练模型。

若 $M=U\Sigma V^\top$ 是奇异值分解，定义极分解投影 $\operatorname{polar}(M)=UV^\top$。代码把约束设为 $R\in O(d)$，所以 $\det R=-1$ 的**反射也允许**。矩阵约定很重要：下面的 $R$ 均以 `X @ R.T` 应用于行向量数据。

对正边际 $a,b$ 及代价矩阵 $C$，代码中的熵正则最优传输记为

$$
\operatorname{OT}_{\varepsilon}(a,b;C)
=\mathop{\arg\min}_{Q\geq0,\ Q\mathbf1=a,\ Q^\top\mathbf1=b}
\left\{\langle Q,C\rangle+\varepsilon\sum_{k\ell}Q_{k\ell}\log Q_{k\ell}\right\}.
$$

约定 $0\log0=0$。实现用 Sinkhorn 求数值近似；迭代预算和容差有限，不能把输出称为精确解析最优解。

## 二、对照模型逐个构造

### WA：整体 Wasserstein 对齐

WA 对**所有源点与所有目标点**建立一个传输计划 $Q$，不先分组。两域边际分别为 $a_k=1/n$ 和 $b_\ell=1/m$。固定变换时，代价为 $C_{k\ell}(R)=\lVert x_kR^\top-y_\ell\rVert_2^2$，于是

$$
Q\leftarrow\operatorname{OT}_{\gamma}(a,b;C(R)),\qquad
R\leftarrow\operatorname{polar}(Y^\top Q^\top X).
$$

交替求传输和正交变换。`gcot/baselines.py:wa` 从随机矩阵的极分解初始化 $R$，$\gamma$ 从 100 开始，每轮若仍大于 0.1 就乘 0.95；每轮一次 Sinkhorn 与一次极分解。它适合整体几何已经足够区分对应的情况；当不同簇互相相似时，单一全局 $Q$ 可能跨簇混配。WA 仍允许软样本对应，区别在于它没有 GCOT 的组间耦合层。

### SA：子空间基对齐

SA 先在两域**各自**逐坐标标准化，计算完整维度的 PCA 正交基 $U_X,U_Y\in\mathbb R^{d\times d}$，再取

$$
A=U_X^\top U_Y,\qquad Z=XA.
$$

这是本项目 `gcot/baselines.py:sa` 的确切公式。标准化仅用于拟合 PCA 基；输出变换作用于传入的原始 $X$，代码没有在输出前重新标准化，也没有加均值平移。由于使用**全维**基，$A$ 正交；它不是另选低维维数的通用 SA 变体。PCA 特征向量的符号、近重特征值时的轴方向均可能不稳定；它没有显式求样本或组的对应。

### ICP：最近邻与刚性配准

在第 $t$ 轮，用当前源点 $z_i^{(t)}$ 为每点找最近目标点 $y_{j_t(i)}$，随后解点到点配准：

$$
(R_t,t_t)=\mathop{\arg\min}_{R\in O(d),\ t\in\mathbb R^d}
\sum_i\lVert z_i^{(t)}R^\top+t-y_{j_t(i)}\rVert_2^2.
$$

代码分别减去本轮对应点的均值，用交叉协方差的极分解求 $R_t$，再令 $t_t=\bar y-\bar zR_t^\top$；更新 $z_i^{(t+1)}=z_i^{(t)}R_t^\top+t_t$。它保留累计 $R$ 和累计平移。`gcot/baselines.py:icp` 最多 100 轮，至少运行 5 轮后以相邻最近邻均方距离变化小于 $10^{-5}$ 早停。实现允许反射。DANDI 与 Panoptic 的比较代码在评价全部源点时使用 $XR^\top+t$；因此不能把这两项 ICP 分数解释为“只允许旋转”的结果。错误最近邻会影响后续迭代，尤其初始距离较远时。

### CORAL：二阶矩匹配

设 $\Sigma_X,\Sigma_Y$ 为各域按样本计算的协方差，代码定义

$$
A=(\Sigma_X+I)^{-1/2}(\Sigma_Y+I)^{1/2},\qquad Z=XA.
$$

矩阵幂由对称特征分解计算，并对极小特征值做数值下限。`gcot/baselines.py:coral` 用单位阵正则，**没有**在最终输出中减去源均值或加上目标均值。CORAL 能调整协方差形状和尺度，$A$ 一般不正交；即使二阶矩相近，也不意味着各簇或逐点身份已经匹配。

### DAD：神经 demo 的密度对齐基线

`gcot/dad.py` 中的 DAD 先枚举三维旋转候选。在固定三维查询网格上，以第 5 近邻距离 $r(q)$ 构造离散密度 $p(q)\propto\max(r(q),10^{-14})^{-3}$，选最小化 $\sum_q p_X(q)\log[p_X(q)/p_Y(q)]$ 的候选；再从 1000 个随机平移中选平均最近目标距离最小者。最后对二维角度和反射逐项搜索，在白化后的二维网格上最小化源、目标**对数密度向量**的相对差，再映回目标二维坐标。这里有网格、候选和随机搜索，所以不是 GCOT 的最优传输目标。正式作者神经 demo 比较读取的是保存的作者 WA/DAD 拟合结果；本地 DAD 端口用于解释算法，不应误称当时重新训练了 DAD。DANDI 与 Panoptic 正式比较没有 DAD。

### HiWA-SSC 与 HiWA-GMM：硬分组的分层对照

HiWA-SSC 用稀疏子空间聚类把两域各自划成 $S$ 个互不重叠的组；本地端口经稀疏自表达、亲和矩阵、谱嵌入和 KMeans 获得组标签。HiWA-GMM 分别拟合 $S$ 分量高斯混合模型并取 `fit_predict` 的**硬标签**；历史 GMM 配方另有辅助 Isomap 投影。对于第 $i$ 组，组内测度仅包含被分入该组的点，且组内等权。其后调用与 GCOT 同一类分层传输及共同正交变换求解器。它们与 GCOT 的核心控制变量是分组支持集：硬组中每个点只参加一个组；GCOT 每个点可按不同权重进入所有组。合成扩展图中的 HiWA 结果是历史保存结果，不能由此声称本次完整重跑了它们。

## 三、GCOT：软原型、双层传输与共同变换

### 3.1 两域独立学习软原型

源域学习 $S$ 个原型，组成 $C_X\in\mathbb R^{S\times d}$。成员权重由

$$
A_{ki}=\frac{\exp(x_kc_i^\top)}{\sum_{h=1}^{S}\exp(x_kc_h^\top)},\qquad
\mathcal L_X(C_X)=\lVert AC_X-X\rVert_F^2+
\frac{\lambda_h}{n}\sum_{k,i}A_{ki}\log A_{ki}
$$

给出。目标域用独立的 $C_Y,B$ 同样计算。$\lambda_h=1$ 是这里的实现选择；负熵项让成员权重更软。初始化为单次 KMeans++，L-BFGS-B 同时考虑 $A$ 对原型的依赖来优化，而不是把 $A$ 固定。没有方向标签、真值旋转或帧号进入这一步。数值上只对机器下溢做极小正值保护，所以每组仍有全部样本支持。

对第 $i$ 个源组定义 $a_k^{(i)}=A_{ki}/\sum_rA_{ri}$；对第 $j$ 个目标组定义 $b_\ell^{(j)}=B_{\ell j}/\sum_rB_{rj}$。**组内边际各自归一为 1，组间边际统一设为 $1/S$**；程序没有把组实际成员总权重作为组间先验。

### 3.2 双层目标

对每个组对 $(i,j)$，令 $Q_{ij}$ 是样本传输，边际为 $a^{(i)},b^{(j)}$；$P\in\mathbb R_+^{S\times S}$ 是组间传输，行列边际均为 $\mathbf1/S$。用 $R\in O(d)$ 对齐时，项目实现对应的目标写为

$$
\begin{aligned}
\min_{R,P,\{Q_{ij}\}}
&\sum_{i,j}P_{ij}\sum_{k,\ell}(Q_{ij})_{k\ell}
\lVert x_kR^\top-y_\ell\rVert_2^2\\
&+\varepsilon_s\sum_{i,j,k,\ell}(Q_{ij})_{k\ell}\log (Q_{ij})_{k\ell}
+\varepsilon_g\sum_{i,j}P_{ij}\log P_{ij},
\end{aligned}
$$

约束是上述两层边际和 $R^\top R=I$。默认 $\varepsilon_s=0.1$、$\varepsilon_g=0.2$。**样本传输熵没有再乘 $P_{ij}$**，因此固定 $P_{ij}$ 和变换求 $Q_{ij}$ 时，Sinkhorn 温度是 $\varepsilon_s/P_{ij}$。把它写成统一的 $\varepsilon_s$ 会与代码不符。

### 3.3 数值求解与输出

代码为每个组对保留局部 $R_{ij}$，用共识变量 $R_g$ 和缩放对偶 $\Lambda_{ij}$ 交替更新。在局部交替中，固定计划 $Q_{ij}$ 时，实际极分解更新为

$$
R_{ij}\leftarrow\operatorname{polar}\!\left(
2P_{ij}Y_j^\top Q_{ij}^\top X_i
+\frac{\mu}{s^2}(R_g-\Lambda_{ij})\right),
$$

其中 $X_i,Y_j$ 是该组测度使用的点阵，$s=\sqrt d$ 仅用于 HiWA 缩放的合成协议，其他正式 GCOT 实验取 $s=1$。随后用当前局部变换形成平方距离矩阵，以温度 $\varepsilon_s/P_{ij}$ 更新 $Q_{ij}$；再用各组对代价和 $\varepsilon_g$ 更新 $P$。全局与对偶更新为

$$
R_g\leftarrow\operatorname{polar}\!\left(
\frac1{S^2}\sum_{i,j}(R_{ij}+\Lambda_{ij})\right),\qquad
\Lambda_{ij}\leftarrow\Lambda_{ij}+R_{ij}-R_g.
$$

最终输出 $Z=XR_g^\top$，不把 $Q$ 当作逐点同名匹配结果。原主运行采用 `stopping="legacy"`：至少完成 6 轮后，若相邻两次全局变换的 Frobenius 范数变化小于阈值就可停止；这**不等于**组间/组内边际、共识残差和对偶残差都达到 ADMM 容限。DANDI、Panoptic 最多 40 轮、阈值 0.05；神经 demo 最多 300 轮、阈值 0.1。合成任务使用 $X/\sqrt d$ 与相应的 $\mu/d$ 缩放，以对齐 HiWA 协议；DANDI、Panoptic 与神经 demo 的 GCOT 不做该缩放。神经 demo 另有 Isomap 辅助投影，它是该实验的处理选择，不属于 GCOT 必备理论步骤。

### 3.4 能预期什么，不能预设什么

软组权重让边界不清的样本同时参与多个候选组，理论上可能减轻硬分错组的影响；两层传输也可能减少 WA 的跨簇混配。但是目标非凸、初始化与停止条件会改变输出；在边界清楚的合成子空间上，HiWA-SSC 实际可以更好。要说“软分组优于硬分组”，必须在预先指定的模糊边界条件下做同数据、同预算和多种子比较，现有图不能替代这个检验。

## 四、评价指标的严格计算

### 4.1 合成与神经配对回归

合成真值 $G=XR_{\rm gt}^\top$，与源样本**同一行**对应；独立抽样的目标 $Y$ 不作为逐行真值。每次运行的相对平方误差为

$$
E_{\rm rel}=\frac{\lVert Z-G\rVert_F^2}{\lVert G\rVert_F^2}.
$$

这个数值应称为**相对平方误差**，因为**没有开平方**。旧结果文件使用 `rMSE` 等易与大写 `RMSE` 混淆的简称；此处小写 `r` 可理解为 *relative*，即预测误差的 MSE 除以零向量预测的 MSE。经验 CDF 是 $F(t)=\frac1{50}\sum_{r=1}^{50}\mathbf1[E_r\leq t]$；曲线同一高度下越靠左，表示低误差运行越多。横轴截到 2 不会改变 CSV 中的 50 次统计。

神经 demo 的配对运动真值来自与 803 个源神经试验逐行对应的 `Xte`：先从二维速度 $(v_x,v_y)$ 扩为 $(v_x,v_y,\sqrt{v_x^2+v_y^2})$，再使用**由目标训练运动 `Xtr` 拟合并保存**的均值与白化矩阵，取前两维得到 $G$。在共同白化二维坐标上算同一个 $E_{\rm rel}$，以及标准

$$
R^2=1-\frac{\lVert Z-G\rVert_F^2}
{\sum_i\lVert g_i-\bar g\rVert_2^2},\qquad
\bar g=\frac1n\sum_i g_i.
$$

$R^2$ 的分母是中心化真值平方和；相对平方误差的分母是真值原点能量，因此二者不必满足 $R^2=1-E_{\rm rel}$。普通 RMSE 与 MAE 对全部 $n\times d$ 个坐标等权计算：

$$
\operatorname{RMSE}=\sqrt{\frac1{nd}\sum_{i=1}^{n}\lVert z_i-g_i\rVert_2^2},\qquad
\operatorname{MAE}=\frac1{nd}\sum_{i=1}^{n}\sum_{h=1}^{d}|z_{ih}-g_{ih}|.
$$

项目另存的“作者版 $R^2$”先对预测矩阵和真值矩阵**分别**减列均值，再各自以样本协方差的逆平方根白化，记为 $\widetilde Z,\widetilde G$；然后计算

$$
R^2_{\rm author}=1-
\frac{\sum_{h=1}^{d}\frac1n\sum_{i=1}^{n}
(\widetilde z_{ih}-\widetilde g_{ih})^2}
{\sum_{h=1}^{d}\operatorname{Var}_{\rm pop}(\widetilde G_{:h})}.
$$

分母中的 `np.var` 使用总体方差（除以 $n$），白化所用 `np.cov` 是样本协方差（除以 $n-1$）。这项指标消除了部分均值与尺度差异，不是标准 $R^2$，也不能与上述相对平方误差混称。若真值零能量或协方差奇异，评价代码会拒绝计算，而不是擅自补零。

### 4.2 近邻分类：先确认谁查询谁

神经 demo 的 1-NN 是**每个目标点** $y_j$ 在对齐后源点 $Z$ 中查最近点 $i^*(j)$：

$$
A_{\rm neural}=\frac1m\sum_{j=1}^{m}
\mathbf1[\ell^X_{i^*(j)}=\ell^Y_j],\quad
i^*(j)=\arg\min_i\lVert y_j-z_i\rVert_2,\quad m=623.
$$

DANDI 则相反：用 175 个有标签目标日点作参考，给全部 190 个对齐后源日点预测方向。1-NN 取最近目标点的方向；5-NN 调用 `KNeighborsClassifier(5, weights="distance")`，通常以距离的倒数投票，零距离按该库的特殊规则处理，不能误写成五票简单多数。准确率是 $190^{-1}\sum_i\mathbf1[\widehat\ell(z_i)=\ell_i]$。这些标签**不训练对齐器，但训练评价分类器**。

Panoptic 的三组 5-NN 同理，以目标域三组标签作参考、对 199 个对齐源帧评分。三组由源域 t-SNE 上 KMeans 生成，再按同帧对应赋给目标，**不是人工动作类别**。三项实验即使都报“准确率”，查询方向、样本数和类别语义也不同，不能跨实验比较百分比高低。

### 4.3 DANDI 中心与几何指标

对共同的八个方向 $c$，在对齐源域和目标域分别求中心 $\bar z_c,\bar y_c$。构造 $D_{cd}=\lVert\bar z_c-\bar y_d\rVert_2$，以匈牙利算法求使 $\sum_cD_{c,\pi(c)}$ 最小的一对一排列。中心匹配率 $8^{-1}\sum_c\mathbf1[\pi(c)=c]$；它不是逐试验准确率。代码还计算

$$
\operatorname{nRMSE}_{\rm center}
=\frac{\sqrt{\frac1{8d}\sum_{c=1}^{8}\lVert\bar z_c-\bar y_c\rVert_2^2}}
{\sqrt{\frac1{175}\sum_{j=1}^{175}\lVert y_j\rVert_2^2}},\quad d=4.
$$

注意这里的**归一化中心 RMSE** 确实在分子开平方，并用同编号中心相减，不用匈牙利重排后的配对。对称 Chamfer 为

$$
\operatorname{Ch}(Z,Y)=\frac12\left[
\frac1{190}\sum_i\min_j\lVert z_i-y_j\rVert_2^2+
\frac1{175}\sum_j\min_i\lVert y_j-z_i\rVert_2^2\right].
$$

最近点距离可以小而方向仍错，因此几何指标不能替代标签指标。

### 4.4 Panoptic 配对误差与严格帧检索

Panoptic 在评分阶段用保存的帧号恢复 $z_i$ 与 $y_i$ 的同帧对应；目标域只在拟合时被打乱。二维归一化 PCA 坐标的配对 RMSE 为

$$
\operatorname{RMSE}_{\rm frame}
=\sqrt{\frac1{199\cdot2}\sum_{i=1}^{199}\lVert z_i-y_i\rVert_2^2}.
$$

令 $N_k(z_i;Y)$ 表示目标域最近的 $k$ 个帧索引，则

$$
\operatorname{Recall@}k=\frac1{199}\sum_{i=1}^{199}
\mathbf1[i\in N_k(z_i;Y)],\quad k\in\{1,5\}.
$$

代码另报最近邻距离 $199^{-1}\sum_i\min_j\lVert z_i-y_j\rVert_2$，**没有平方**。RMSE 检查同帧坐标，Recall 检查最近邻是否找到同帧，三组 5-NN 只检查较粗的簇；三者回答的是不同问题。它们的坐标单位不是原三维骨架的米或毫米。

## 五、代码与汇报边界

模型实现位于原 GC-OT 包的 `gcot/baselines.py`、`gcot/grouping.py`、`gcot/alignment.py`、`gcot/dad.py` 与 `gcot/numerics.py`；评价口径位于 `evaluation/metrics.py`、`experiments/dandi_000688/compare.py`、`experiments/panoptic/compare.py`、`visualization/neural.py`、`visualization/synthetic.py`。展示用的《实验完整讲解与答辩准备.md》已在同目录，图像放在 `docs/assets/GCOT/`。

原 TPAMI 稿没有提供全部求解程序细节；本文的 GCOT 数值设置是当前**可核对实现**，不是对未公开作者程序的逐位一致性声明。合成主实验的 WA/SA/ICP/CORAL 使用 `.mat` 中保存的作者基线结果；神经 demo 的 WA/DAD 读取作者保存拟合；DANDI 和 Panoptic 则由本包的 Python 基线函数在各自数据上拟合。介绍“模型公式”时要同时说明这一结果来源差别。
