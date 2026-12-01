---
title: Citi Bike 软分组作用机制全点级可视化
date: 2026-12-01
tags: [最优传输, 可视化, 软分组]
---
# Soft/Hard 全站点传输可视化

实测CityBikes库存；半满库存目标是人工假设，不是实际调度。
所有热力图包含完整n×m站点对。所有站点均出现在桑基图条带中，曲线仅显示累计99.5%以上运输质量的主要关系。
所有矩阵比较保持同一Hard主组→经度→纬度排序；桑基图分别按自身主组排序。
点对误差以一个Exact整数最优方案为参照，不代表观测的真实调度误差；Exact最优耦合可能不唯一。

## 2026-06-20：soft_win

站点数：672源 × 614目标；Exact=13858.98，Hard=19941.53，Soft=17895.66 辆·km。

Soft 相对 Hard 成本改善：+10.26%。

![空间 → 排序 → 桑基](0620_soft_win_K4/0620_soft_win_K4_01_SPATIAL_TO_POINT_SANKEY.png)

![组级P与条件成本C](0620_soft_win_K4/0620_soft_win_K4_02_GROUP_P_C_HEATMAP.png)

![完整点级Gamma](0620_soft_win_K4/0620_soft_win_K4_03_FULL_POINT_COUPLING_HEATMAP.png)

![完整点级误差与改善](0620_soft_win_K4/0620_soft_win_K4_04_FULL_POINT_ERROR_IMPROVEMENT_HEATMAP.png)

## 2026-06-02：soft_loss

站点数：678源 × 906目标；Exact=11161.58，Hard=14020.95，Soft=15244.76 辆·km。

Soft 相对 Hard 成本改善：-8.73%。

![空间 → 排序 → 桑基](0602_soft_loss_K4/0602_soft_loss_K4_01_SPATIAL_TO_POINT_SANKEY.png)

![组级P与条件成本C](0602_soft_loss_K4/0602_soft_loss_K4_02_GROUP_P_C_HEATMAP.png)

![完整点级Gamma](0602_soft_loss_K4/0602_soft_loss_K4_03_FULL_POINT_COUPLING_HEATMAP.png)

![完整点级误差与改善](0602_soft_loss_K4/0602_soft_loss_K4_04_FULL_POINT_ERROR_IMPROVEMENT_HEATMAP.png)

## 2026-06-11：near_tie

站点数：722源 × 902目标；Exact=15594.59，Hard=18569.36，Soft=18919.44 辆·km。

Soft 相对 Hard 成本改善：-1.89%。

![空间 → 排序 → 桑基](0611_near_tie_K4/0611_near_tie_K4_01_SPATIAL_TO_POINT_SANKEY.png)

![组级P与条件成本C](0611_near_tie_K4/0611_near_tie_K4_02_GROUP_P_C_HEATMAP.png)

![完整点级Gamma](0611_near_tie_K4/0611_near_tie_K4_03_FULL_POINT_COUPLING_HEATMAP.png)

![完整点级误差与改善](0611_near_tie_K4/0611_near_tie_K4_04_FULL_POINT_ERROR_IMPROVEMENT_HEATMAP.png)
