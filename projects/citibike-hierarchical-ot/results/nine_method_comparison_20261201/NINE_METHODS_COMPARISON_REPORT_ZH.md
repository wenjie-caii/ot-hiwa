# CitiBike 九方法真实点级运输矩阵对比

同一日期、同一源/目标站点、同一运输质量、同一球面地理成本；硬分组、软分组均使用K=4，条件正则ε=0.25km。

全部九方法热力图采用 **K-means Hard 主组→经度** 相同排序与 **48×48** 质量守恒聚合；每组划分为12个连续站点区间。
散点、组间流图仅在K-means Hard/Soft机制图展示；FCM/GMM等分组并非相同地理簇，不要把参考排序解释成这些方法自身的组标签。

Low-Rank、Sparse OT没有在这一数据尺度和相同10天统一运行，放在独立规模比较中，不填伪造矩阵。

## 2026-06-20

| 方法 | 运输成本（辆·km） | 相比 Exact |
|---|---:|---:|
| Exact | 13,858.98 | +0.00% |
| Flat Sinkhorn | 14,655.06 | +5.74% |
| KMeans Hard | 19,941.53 | +43.89% |
| KMeans Soft | 17,895.66 | +29.13% |
| FCM Hard | 19,639.74 | +41.71% |
| FCM Soft | 18,656.41 | +34.62% |
| GMM Hard | 20,763.30 | +49.82% |
| GMM Soft | 18,310.08 | +32.12% |
| Random Hard | 15,252.24 | +10.05% |

![Nine methods aggregated](2026-06-20_K4_NINE_METHODS_AGGREGATED.png)

![Nine methods full stations](2026-06-20_K4_NINE_METHODS_ALL_POINTS_APPENDIX.png)

## 2026-06-02

| 方法 | 运输成本（辆·km） | 相比 Exact |
|---|---:|---:|
| Exact | 11,161.58 | +0.00% |
| Flat Sinkhorn | 12,177.22 | +9.10% |
| KMeans Hard | 14,020.95 | +25.62% |
| KMeans Soft | 15,244.76 | +36.58% |
| FCM Hard | 13,796.55 | +23.61% |
| FCM Soft | 14,621.09 | +30.99% |
| GMM Hard | 15,967.21 | +43.06% |
| GMM Soft | 14,976.48 | +34.18% |
| Random Hard | 13,408.98 | +20.14% |

![Nine methods aggregated](2026-06-02_K4_NINE_METHODS_AGGREGATED.png)

![Nine methods full stations](2026-06-02_K4_NINE_METHODS_ALL_POINTS_APPENDIX.png)

## 2026-06-11

| 方法 | 运输成本（辆·km） | 相比 Exact |
|---|---:|---:|
| Exact | 15,594.59 | +0.00% |
| Flat Sinkhorn | 16,490.72 | +5.75% |
| KMeans Hard | 18,569.36 | +19.08% |
| KMeans Soft | 18,919.44 | +21.32% |
| FCM Hard | 18,446.27 | +18.29% |
| FCM Soft | 18,452.87 | +18.33% |
| GMM Hard | 19,722.48 | +26.47% |
| GMM Soft | 19,581.79 | +25.57% |
| Random Hard | 17,045.97 | +9.31% |

![Nine methods aggregated](2026-06-11_K4_NINE_METHODS_AGGREGATED.png)

![Nine methods full stations](2026-06-11_K4_NINE_METHODS_ALL_POINTS_APPENDIX.png)
