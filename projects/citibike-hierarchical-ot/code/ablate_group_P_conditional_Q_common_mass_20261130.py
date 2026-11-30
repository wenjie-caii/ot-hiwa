"""Mechanistic factorial P-versus-conditional-Q ablation on 10 real Citi Bike stock dates.

Primary question: Does soft segmentation improve P or conditional Q transport?

A fundamental identification issue in original hard/soft: their group masses
differ (alpha_H != alpha_S, beta_H != beta_S). Swapping P would be INFEASIBLE.
Resolve it by KL-projection (iterative proportional fitting, IPFP) of a
PRE-FIXED 0.5-mixture of one-hot Hard and raw Soft top-two assignments onto
Hard's *weighted source AND target group masses*. Importantly source and target
are projected separately with the SAME station supply/demand counts.

Thus, both Hard and CALIBRATED Soft have IDENTICAL group marginals alpha,beta.
For each grouping, independently solve normalized conditional Q^(k,l) and
P = min-cost transport over K groups. All four crossed configurations are
mathematically valid with identical physical station marginal vectors:

T_HH=<P_H,C_H> ; T_HS=<P_H,C_S>
T_SH=<P_S,C_H> ; T_SS=<P_S,C_S>.

The exact controlled sequential accounting identities are
  T_SS-T_HH = (T_HS-T_HH) + (T_SS-T_HS)
and
  T_SS-T_HH = (T_SH-T_HH) + (T_SS-T_SH).
The two differences in the first line are respectively conditional-Q
changed at FIXED P_H and P reoptimized at FIXED C_S. The original hard
and soft comparison is shown only as a separate, UNCALIBRATED reference.

These are controlled ALGORITHMIC counterfactuals, not economic causal
effects. P and C cannot in general be swapped for uncalibrated methods.
No tuning on heldout dates, and June dates are the same as the prior
exploratory 10-date cross-day study. No fresh validation claim.
"""
from __future__ import annotations
import json, csv, argparse, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import preflight_actual_inventory_snapshots as inv
from validate_crossday_real_stock_hard_soft import DATES, proportionally_allocate
from run_first_real_stock_hierarchical_ot import dist_km
from sweep_real_stock_ot_epsilon_groups_softness import (
    geo_groups, softly_assigned, conditional_Q_pairwise
)

EPSILON=0.25
MIX=0.5
K_GRID=(4,8)
DATE_INDEX=tuple(range(10))
MAX_IPFP_ITERS=12000
GROUP_TOL_BIKES=2.0e-5


def KL_projection_same_weighted_group_masses(weights, hard, soft, mix=MIX):
    """Reweight rows and columns to fix weighted group masses.

    Source and target use distinct weights (real integer bikes), each
    calibrated to its *own* Hard group masses. All row marginals are exact.
    A stationary point of Sinkhorn-Knopp IPFP minimizes KL divergence of
    mass assignment to the supplied soft-start matrix.
    """
    w=np.asarray(weights,dtype=float)
    assert np.min(w)>0 and abs(mix-MIX)<1e-12
    goal=(w[:,None]*hard).sum(axis=0)
    assert min(goal)>0 and len(goal)==hard.shape[1]
    start=(1.-mix)*hard + mix*soft
    assert np.allclose(start.sum(1),1,atol=1e-12)
    # IMPORTANT: no support added post hoc; each point belongs only to
    # original KMeans cluster and its second nearest centroid.
    X=start*w[:,None]
    iters=0
    for i in range(MAX_IPFP_ITERS):
        total=X.sum(0)
        if np.any(total<=0): raise RuntimeError("Column with no feasible mass")
        X*= (goal/total)[None,:]
        X*= (w/np.maximum(X.sum(1),1e-300))[:,None]
        iters=i+1
        if i%25==0 or i+1==MAX_IPFP_ITERS:
            err=max(float(np.max(abs(X.sum(0)-goal))),
                    float(np.max(abs(X.sum(1)-w))))
            if err<=GROUP_TOL_BIKES:break
    A=X/w[:,None]
    rowerr=float(np.max(abs(A.sum(1)-1)))
    colerr=float(np.max(abs((w[:,None]*A).sum(0)-goal)))
    assert rowerr<1e-9 and colerr<=GROUP_TOL_BIKES,(
       "Calibrated soft grouping cannot match Hard group margins",colerr,iters)
    mean_entropy=lambda B: float(np.sum(w*(-np.sum(
        B*np.log(np.maximum(B,1e-16)),axis=1)))/(w.sum()*np.log(B.shape[1])))
    weighted_soft_fraction=float(
        np.sum(w*(1-A[np.arange(len(w)),hard.argmax(1)]))/w.sum())
    return A,{"converged":True,"iterations":iters,
              "max_station_membership_row_error":rowerr,
              "max_weighted_group_mass_error_bikes":colerr,
              "hard_weighted_group_masses_bikes":goal.tolist(),
              "weighted_entropy_before_projection":mean_entropy(soft),
              "weighted_entropy_after_projection":mean_entropy(A),
              "weighted_non_primary_group_fraction_after_projection":weighted_soft_fraction,
              "source_matrix_start_mix_hard":1.-mix,
              "source_matrix_start_mix_soft":mix}


def fixed_snapshot(raw,prior):
    loc=[raw[k] for k in sorted(raw)]
    stock=np.array([r["bikes"] for r in loc],int)
    slots=np.array([r["slots"] for r in loc],int)
    goal=slots//2
    a0=np.maximum(stock-goal,0)
    b0=np.maximum(goal-stock,0)
    m=min(int(a0.sum()),int(b0.sum()))
    aall=proportionally_allocate(a0,m)
    ball=proportionally_allocate(b0,m)
    I=np.flatnonzero(aall>0)
    J=np.flatnonzero(ball>0)
    a=aall[I];b=ball[J]
    assert int(a.sum())==int(b.sum())==prior["actual_served_bikes_under_policy"]
    assert len(I)==prior["source_stations"] and len(J)==prior["demand_stations"]
    lat=np.array([r["lat"] for r in loc])
    lon=np.array([r["lon"] for r in loc])
    C=dist_km(lat[I],lon[I],lat[J],lon[J])
    xy=np.stack([(lon-lon.mean())*111.32*np.cos(np.deg2rad(lat.mean())),
                 (lat-lat.mean())*111.32],axis=1)
    return I,J,a,b,C,xy


def evaluate_fixed_mass_crossed_4(a,b,C,Hsrc,Htgt,Ssrc,Stgt):
    hGamma,h=conditional_Q_pairwise(a,b,C,Hsrc,Htgt,EPSILON,save_plan=True)
    sGamma,s=conditional_Q_pairwise(a,b,C,Ssrc,Stgt,EPSILON,save_plan=True)
    assert h["converged"] and s["converged"],(h,s)
    assert np.max(abs(hGamma.sum(1)-a))<.01
    assert np.max(abs(hGamma.sum(0)-b))<.01
    assert np.max(abs(sGamma.sum(1)-a))<.01
    assert np.max(abs(sGamma.sum(0)-b))<.01
    PH=np.array(h["P"]); PS=np.array(s["P"])
    CH=np.array(h["expected_transport_cost_C_km"])
    CS=np.array(s["expected_transport_cost_C_km"])
    # Both P variables have EXACT same weighted group marginals.
    assert np.allclose(PH.sum(1),PS.sum(1),atol=3e-5)
    assert np.allclose(PH.sum(0),PS.sum(0),atol=3e-5)
    T_HH=float(np.sum(PH*CH))
    T_HS=float(np.sum(PH*CS))
    T_SH=float(np.sum(PS*CH))
    T_SS=float(np.sum(PS*CS))
    assert abs(T_HH-h["cost_bike_km"])<.005
    assert abs(T_SS-s["cost_bike_km"])<.005
    # Each P optimizes its own conditional cost matrix under SAME constraints.
    print("CROSS_P_OPTIMALITY_CHECK",float(T_SH-T_HH),float(T_HS-T_SS),
          "P margin mismatch",float(max(
              np.max(abs(PH.sum(1)-PS.sum(1))),
              np.max(abs(PH.sum(0)-PS.sum(0))))),flush=True)
    # Group supplies agree within 2e-5 bicycle units due to IPFP stopping.
    # The resulting cross-P group LP cost optimality tolerance therefore
    # includes the tiny cost rounding permitted by those marginal residuals.
    # If a gap exceeds .02 bike-km, fail explicitly and investigate.
    assert T_HH<=T_SH+.02,("hard P optimality",T_HH,T_SH)
    assert T_SS<=T_HS+.02,("soft P optimality",T_SS,T_HS)
    d=T_SS-T_HH
    q_fixed_h_p=T_HS-T_HH
    p_fixed_s_q=T_SS-T_HS
    p_fixed_h_q=T_SH-T_HH
    q_fixed_s_p=T_SS-T_SH
    assert abs(d-q_fixed_h_p-p_fixed_s_q)<2e-5
    assert abs(d-p_fixed_h_q-q_fixed_s_p)<2e-5
    return {
       "costs_bike_km":{"HH_HardP_HardQ":T_HH,
           "HS_HardP_CalibratedSoftQ":T_HS,
           "SH_CalibratedSoftP_HardQ":T_SH,
           "SS_CalibratedSoftP_CalibratedSoftQ":T_SS},
       "cost_delta_SS_minus_HH":d,
       "soft_cost_gain_percent":float(100*(T_HH-T_SS)/T_HH),
       "sequential_H_to_S_using_hard_P":{
           "conditional_Q_effect_at_fixed_hard_P_bike_km":q_fixed_h_p,
           "P_reoptimization_effect_at_fixed_soft_Q_bike_km":p_fixed_s_q},
       "sequential_H_to_S_using_soft_P":{
           "P_swap_effect_at_fixed_hard_Q_bike_km":p_fixed_h_q,
           "conditional_Q_effect_at_fixed_soft_P_bike_km":q_fixed_s_p},
       "P_H":PH.tolist(),"P_S":PS.tolist(),
       "conditional_C_H_km":CH.tolist(),
       "conditional_C_S_km":CS.tolist(),
       "P_shared_margin_max_abs_diff_bikes":float(max(
           np.max(abs(PH.sum(1)-PS.sum(1))),
           np.max(abs(PH.sum(0)-PS.sum(0))))),
       "H_Gamma_marginal_max_error_bikes":h["Gamma_max_marginal_error_bikes"],
       "S_Gamma_marginal_max_error_bikes":s["Gamma_max_marginal_error_bikes"],
       "max_conditional_Q_marginal_error":max(
           h["max_conditional_prob_margin_err"],s["max_conditional_prob_margin_err"]),
       "solvers_hard_s":h["solver_time_s"],
       "solvers_calibrated_soft_s":s["solver_time_s"]}


def make_outputs(out,records):
    rows=[]
    for rec in records:
        for K in K_GRID:
            z=rec["K"][str(K)]
            crossed=z["counterfactual"]
            t=crossed["costs_bike_km"]
            rows.append({
             "date":rec["date"],"K":K,
             "exact_flat_cost_bike_km":rec["exact_flat_cost_bike_km"],
             "original_Hard_cost_bike_km":rec["original"][str(K)]["Hard"],
             "original_Soft_cost_bike_km":rec["original"][str(K)]["Soft"],
             "original_Soft_gain_percent":rec["original"][str(K)]["soft_gain_percent"],
             "calibrated_Hard_cost_bike_km":t["HH_HardP_HardQ"],
             "calibrated_Soft_cost_bike_km":t["SS_CalibratedSoftP_CalibratedSoftQ"],
             "calibrated_Soft_gain_percent":crossed["soft_cost_gain_percent"],
             "Hard_P_Hard_Q_cost":t["HH_HardP_HardQ"],
             "Hard_P_Soft_Q_cost":t["HS_HardP_CalibratedSoftQ"],
             "Soft_P_Hard_Q_cost":t["SH_CalibratedSoftP_HardQ"],
             "Soft_P_Soft_Q_cost":t["SS_CalibratedSoftP_CalibratedSoftQ"],
             "Q_at_fixed_Hard_P_bike_km":crossed[
               "sequential_H_to_S_using_hard_P"]["conditional_Q_effect_at_fixed_hard_P_bike_km"],
             "P_reoptimized_at_Soft_Q_bike_km":crossed[
               "sequential_H_to_S_using_hard_P"]["P_reoptimization_effect_at_fixed_soft_Q_bike_km"],
             "source_calibrated_overlap_mass_fraction":z["calibration"]["source"][
               "weighted_non_primary_group_fraction_after_projection"],
             "target_calibrated_overlap_mass_fraction":z["calibration"]["target"][
               "weighted_non_primary_group_fraction_after_projection"],
             "source_calibration_group_error_bikes":z["calibration"]["source"][
               "max_weighted_group_mass_error_bikes"],
             "target_calibration_group_error_bikes":z["calibration"]["target"][
               "max_weighted_group_mass_error_bikes"],
             "calibrated_group_P_margin_error_bikes":crossed["P_shared_margin_max_abs_diff_bikes"]})
    with (out/"FIXED_GROUP_MASS_2x2_PQ_FACTORIAL_PER_DATE.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    stats={}
    rng=np.random.default_rng(20261130)
    for K in K_GRID:
        rr=[r for r in rows if r["K"]==K]
        original=np.array([r["original_Soft_gain_percent"] for r in rr])
        calibrated=np.array([r["calibrated_Soft_gain_percent"] for r in rr])
        q=np.array([r["Q_at_fixed_Hard_P_bike_km"] for r in rr])
        p=np.array([r["P_reoptimized_at_Soft_Q_bike_km"] for r in rr])
        idx=rng.integers(0,len(rr),size=(10000,len(rr)))
        ci=np.quantile(calibrated[idx].mean(1),[.025,.975])
        stats[f"K{K}"]={
         "n_days":len(rr),"mean_original_soft_gain_percent":float(original.mean()),
         "original_soft_wins":int(np.sum(original>0)),
         "mean_calibrated_soft_gain_percent":float(calibrated.mean()),
         "calibrated_soft_wins":int(np.sum(calibrated>0)),
         "calibrated_gain_bootstrap_day_95CI_percent":ci.tolist(),
         "mean_Q_change_fixed_HardP_bike_km":float(q.mean()),
         "mean_P_reoptimization_fixed_SoftQ_bike_km":float(p.mean()),
         "mean_Q_plus_P_exact_sum_bike_km":float((q+p).mean()),
         "mean_source_soft_secondary_mass_fraction":float(np.mean(
            [z["source_calibrated_overlap_mass_fraction"] for z in rr])),
         "mean_target_soft_secondary_mass_fraction":float(np.mean(
            [z["target_calibrated_overlap_mass_fraction"] for z in rr]))
        }
    for K in K_GRID:
        rr=[r for r in rows if r["K"]==K]
        fig,axs=plt.subplots(1,2,figsize=(14,5),layout="constrained")
        x=np.arange(len(rr))
        originals=[r["original_Soft_gain_percent"] for r in rr]
        calibrated=[r["calibrated_Soft_gain_percent"] for r in rr]
        axs[0].bar(x-.19,originals,width=.38,label="Original Soft (unequal group masses)",
                   color="#999999")
        axs[0].bar(x+.19,calibrated,width=.38,label="Calibrated Soft (shared group masses)",
                   color="#d98946")
        axs[0].axhline(0,color="black",lw=1)
        axs[0].set_xticks(x,[r["date"][5:] for r in rr],rotation=45)
        axs[0].set_ylabel("Soft cost gain over Hard (%)")
        axs[0].legend(fontsize=8)
        qs=[r["Q_at_fixed_Hard_P_bike_km"] for r in rr]
        ps=[r["P_reoptimized_at_Soft_Q_bike_km"] for r in rr]
        axs[1].bar(x-.19,qs,width=.38,label="Change conditional Q at fixed P_H",
                   color="#2d79a7")
        axs[1].bar(x+.19,ps,width=.38,label="Optimize P under calibrated soft Q",
                   color="#d98946")
        axs[1].axhline(0,color="black",lw=1)
        axs[1].set_xticks(x,[r["date"][5:] for r in rr],rotation=45)
        axs[1].set_ylabel("Cost delta Soft-Hard (bike-km)")
        axs[1].legend(fontsize=8)
        fig.suptitle(f"REAL June stock K={K}, eps=0.25 km: exact 2x2 controlled P/Q factorial",fontsize=13)
        for ax in axs:ax.grid(axis="y",alpha=.16)
        fig.savefig(out/f"FIG_K{K}_ORIGINAL_VS_COMMON_MASS_SOFT_AND_FACTORIAL.png",dpi=185)
        plt.close(fig)
    report=["# 固定组质量的 P/Q 消融实验：真实 Citi Bike 库存","",
     "**研究目标：**在 Hard、Soft 具有相同组级供需边缘时，构造严格质量可行的 P/Q 交叉方案，检验 Soft 在组级 P 或条件 Q 中的算法机制。",
     "",
     "数据：2026-06 已使用过的 10 个真实跨日期库存快照。每个时刻的需求目标依然是人为假设的各站半满；不是运营商真实调度任务。",
     "冻结规则：K=4/8、ε=0.25 km、Soft 最邻近两组隶属、起始校准矩阵=0.5 Hard+0.5 Soft，经 KL 投影满足与 Hard 完全相同的组边缘。**这是新增的机制消融算法，不是对原 Soft 的直接性能宣称，也不是新的独立测试集。**",
     "",
     "## 为什么必须固定组质量",
     "原始 Hard 和 Soft 的组别质量一般不同，因此 P_H 与 P_S **不能直接交换**，否则站点边缘不守恒。",
     "此次分别对源域与目标域软隶属矩阵做 KL 投影，使其组质量严格等于 Hard 的组质量，且每个源站/目的站的原始车辆总量完全不变。",
     "",
     "## 四种数学上可行的组合",
     "| 组合 | 组级运输 | 条件运输 |",
     "|---|---|---|",
     "| HH | Hard 最优 P_H | Hard 条件 Q_H |",
     "| HS | 固定 P_H | 校准 Soft 条件 Q_S |",
     "| SH | 校准 Soft 最优 P_S | Hard 条件 Q_H |",
     "| SS | 校准 Soft 最优 P_S | 校准 Soft 条件 Q_S |",
     "",
     "本实验给出精确恒等式：",
     "",
     "$$",
     r"T_{SS}-T_{HH}=(T_{HS}-T_{HH})+(T_{SS}-T_{HS}).",
     "$$",
     "",
     "其中第一项是在固定 P_H 下变化条件 Q，第二项是固定 Soft 条件成本后重新优化 P；二者在**相同组质量边缘**下都对应合法运输矩阵。",
     "",
     "## 真实结果汇总",
     "",
     "| K | 10日原始Soft平均改善率 | 固定组质量后Soft平均改善率 | 固定组质量 Soft 占优日数 | 固定组质量改善率95%日bootstrap CI |",
     "|---:|---:|---:|---:|---:|"]
    for K in K_GRID:
        z=stats[f"K{K}"]
        ci=z["calibrated_gain_bootstrap_day_95CI_percent"]
        report.append(f"| {K} | {z['mean_original_soft_gain_percent']:.3f}% | {z['mean_calibrated_soft_gain_percent']:.3f}% | {z['calibrated_soft_wins']}/10 | [{ci[0]:.3f}%, {ci[1]:.3f}%] |")
    report+=["","## 成本分解解释",
     "固定组边缘后，可以做组级 P 的反事实替换：H与校准S的组边缘相同。Soft 的条件运输变化（相对于固定 P_H）和 P 对 Soft 条件成本重优化，构成**真正可执行的算法对照**。",
     "但这是算法消融，不是运营方实际行动的因果效果。因为校准操作本身改变了原始 Soft 的隶属度和约束，不能将它冒充未经校准的 Soft-GCOT。",
     "",
     "## 下一步",
     "1. 计算上述成本差随组间质量不平衡、组边界不确定性变化的相关性；对跨日期结果仍须谨慎解读。",
     "2. 若要做优化算法贡献，进一步设计保留软质量自由度同时控制条件运输损失的联合优化，或直接在模型内部进行可执行的整数网络流。",
     "3. 本阶段继续不触碰7月内部验证/8-9月锁定测试月份，SA/DAD适配仍是独立问题。",
     "",
     "## 数字和图片",
     "- [每日期4个反事实组合与边缘检查](FIXED_GROUP_MASS_2x2_PQ_FACTORIAL_PER_DATE.csv)",
     "- [K4机制图](FIG_K4_ORIGINAL_VS_COMMON_MASS_SOFT_AND_FACTORIAL.png)",
     "- [K8机制图](FIG_K8_ORIGINAL_VS_COMMON_MASS_SOFT_AND_FACTORIAL.png)",
     "- [完整P/C及数值审计](CITIBIKE_FIXED_GROUP_MASS_PQ_ABLATION_RESULTS.json)",
     ""]
    (out/"CITIBIKE_FIXED_GROUP_MASS_PQ_ABLATION_REPORT_ZH.md").write_text(
        "\n".join(report),encoding="utf8")
    return stats,rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    prior=json.loads(args.prior.read_text())
    earlier=prior["snapshots"]
    assert [z["snapshot"] for z in earlier]==DATES
    inv.SNAPSHOTS=DATES
    data,read_meta=inv.getdata(args.input)
    assert read_meta["total_parquet_rows_read"]==12258719
    args.out.mkdir(parents=True,exist_ok=True)
    runs=[]
    for date_index in DATE_INDEX:
        t0=time.perf_counter()
        ref=earlier[date_index]
        I,J,a,b,C,xy=fixed_snapshot(data[date_index],ref)
        record={
           "date":DATES[date_index][:10],
           "timestamp_literal":DATES[date_index],
           "K":{},"original":{},
           "source_nodes":len(I),"target_nodes":len(J),
           "transported_bikes":int(a.sum()),
           "exact_flat_cost_bike_km":ref["flat_exact_km"],
           "source":"2026-06 CityBikes REAL historical station stock; assumed half-dock objective",
           "calibrated_soft_method":"IPFP KL-projection of fixed mixture 0.5*Hard+0.5*Soft",
           "epsilon_km":EPSILON,"elapsed_s":None
        }
        for K in K_GRID:
            sq,two,H0,tau=geo_groups(xy,K)
            S0=softly_assigned(sq,two,K,tau)
            A,cal_src=KL_projection_same_weighted_group_masses(
                a,H0[I],S0[I])
            B,cal_tgt=KL_projection_same_weighted_group_masses(
                b,H0[J],S0[J])
            factorial=evaluate_fixed_mass_crossed_4(
                a,b,C,H0[I],H0[J],A,B)
            old_h=ref["models"][f"Hard_K{K}"]["cost_bike_km"]
            old_s=ref["models"][f"Soft_K{K}"]["cost_bike_km"]
            assert abs(old_h-factorial["costs_bike_km"]["HH_HardP_HardQ"])<.05,\
                ("Uncalibrated Hard baseline unexpectedly shifted",date_index,K)
            assert factorial["costs_bike_km"]["SS_CalibratedSoftP_CalibratedSoftQ"]>=ref["flat_exact_km"]-.5
            record["original"][str(K)]={
                "Hard":old_h,"Soft":old_s,
                "soft_gain_percent":100*(old_h-old_s)/old_h}
            record["K"][str(K)]={
                "calibration":{"source":cal_src,"target":cal_tgt},
                "counterfactual":factorial}
            print("CALIBRATED_FACTORIAL",record["date"],K,
                  "prior_gain%",round(record["original"][str(K)]["soft_gain_percent"],3),
                  "calibrated_gain%",round(factorial["soft_cost_gain_percent"],3),
                  "cross_costs",factorial["costs_bike_km"],
                  "overlap_frac",cal_src["weighted_non_primary_group_fraction_after_projection"],
                  "duration",round(time.perf_counter()-t0,2),flush=True)
        record["elapsed_s"]=time.perf_counter()-t0
        runs.append(record)
        (args.out/"INCREMENTAL_ABLATION.json").write_text(
            json.dumps({"dates_finished":len(runs),"results":runs},indent=2,ensure_ascii=False)+"\n")
    stats,rows=make_outputs(args.out,runs)
    result={
       "study":"fixed-group-mass 2x2 valid P/Q factorial algorithmic ablation",
       "status":"success; 10 dates not fresh heldout dataset",
       "algorithm":"Same ten June dates, K=4 and 8, epsilon=.25, per-date hard/soft spatial KMeans",
       "calibration_started_at_equal_mix_hard_soft":MIX,
       "selection_and_study_validity":"Original June15 parameter exploration used K and epsilon; 10-date dates reused after observing earlier crossdate outcomes",
       "reality":"True vehicle inventory and location; 50 percent station capacity target is model assumption; costs are great-circle km not real operator logistics",
       "date_count":len(runs),
       "stats":stats,"dates":runs,
       "source_sha256":"ec50b1797c08b11bf79593aaa588a54a35d0effb4c1e00add6e7dd84ba394576",
       "holdout_test_opened":False,
       "original_SA_DAD_not_applicable_and_not_run":True}
    (args.out/"CITIBIKE_FIXED_GROUP_MASS_PQ_ABLATION_RESULTS.json").write_text(
        json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print("FIXED_GROUP_MASS_PQ_ABLATION_COMPLETE",
          json.dumps(stats,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
