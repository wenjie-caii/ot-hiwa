"""A faithful same-P/Q-solver benchmark of grouping mechanisms on REAL Citi Bike stock.

NOT new methodology. Original hard/soft KMeans group P/Q runs are loaded
from frozen ten-date benchmark and not recomputed. New frozen comparisons:
  GMM (scikit-learn GaussianMixture) hard and top-2 soft responsibilities;
  Fuzzy C-means (Dunn/Bezdek style m=2) hard and top-2 soft memberships;
  KMeans hard/soft COARSE-ONLY transport: optimize group P, use independent
  sample coupling Q^(kl)=a^k (b^l)^T, removing local conditional OT entirely;
  random balanced hard grouping as a negative control.

All new algorithms use exact same CONDITIONAL Q and min-cost group P solver,
same physical per-station integer source/target mass, same original June dates,
same K=4,8, epsilon=.25 km for all local conditionals, R=identity.
Prototypes trained only on station latitude/longitude (no stock labels
used for grouping). Train/test policy still exploratory June 10 dates reused.

Original SA/DAD cannot solve fixed-physical-city dispatch without an
adapted OT layer; never claim to run them here.
"""
from __future__ import annotations
import argparse, time, json, csv
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix
from sklearn.mixture import GaussianMixture
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import preflight_actual_inventory_snapshots as inv
from validate_crossday_real_stock_hard_soft import DATES, proportionally_allocate
from run_first_real_stock_hierarchical_ot import dist_km
from sweep_real_stock_ot_epsilon_groups_softness import (
    geo_groups, softly_assigned, conditional_Q_pairwise
)

EPS=.25
K_VALUES=(4,8)


def _normalize_soft_top2(proba):
    """Same two-group support budget as current soft KMeans baseline."""
    n,k=proba.shape
    assert np.all(proba>=0) and k>=3
    ii=np.argpartition(proba,-2,axis=1)[:,-2:]
    a=np.zeros_like(proba)
    r=np.arange(n)[:,None]
    a[r,ii]=proba[r,ii]
    denom=a.sum(axis=1)
    assert denom.min()>0
    a/=denom[:,None]
    return a


def _hard(p):
    return np.eye(p.shape[1])[np.argmax(p,axis=1)]


def fcm_membership(x,K,m=2,seed=42):
    """Standard FCM alternating minimization, Euclidean km input, fuzzy m=2."""
    n,d=x.shape
    r=np.random.default_rng(seed+K)
    U=r.dirichlet(np.ones(K),size=n)
    for step in range(350):
        powered=U**m
        denom=powered.sum(0)
        if np.any(denom<=1e-14):raise RuntimeError("FCM empty clusters")
        centers=(powered.T@x)/denom[:,None]
        sq=((x[:,None,:]-centers[None,:,:])**2).sum(axis=2)
        sq=np.maximum(sq,1e-12)
        # U_ik = 1 / sum_l (d_ik/d_il)^(2/(m-1)),
        # for m=2 and sq=d² => U ∝ 1/sq.
        scores=sq**(-1/(m-1))
        new=scores/scores.sum(1)[:,None]
        if np.max(abs(new-U))<1e-7:
            U=new
            break
        U=new
    assert U.shape==(n,K)
    return U,{"iterations":step+1,"fuzzifier_m":m,
              "final_soft_center_count":K}


def group_candidates(xy,K,date_index):
    groups={}
    t0=time.perf_counter()
    sq,two,hard_kmeans,tau=geo_groups(xy,K)
    soft_kmeans=softly_assigned(sq,two,K,tau)
    km_time=time.perf_counter()-t0
    groups["KMeans"]={"Hard":hard_kmeans,"Soft":soft_kmeans,
                     "fit_seconds":km_time}
    t0=time.perf_counter()
    gm=GaussianMixture(n_components=K,covariance_type="full",reg_covar=1e-4,
                       n_init=2,random_state=42,max_iter=250)
    gm.fit(xy)
    pred=gm.predict_proba(xy)
    groups["GMM"]={"Hard":_hard(pred),"Soft":_normalize_soft_top2(pred),
                   "fit_seconds":time.perf_counter()-t0,
                   "fit_converged":bool(gm.converged_)}
    t0=time.perf_counter()
    pred,meta=fcm_membership(xy,K,m=2,seed=42)
    groups["FCM"]={"Hard":_hard(pred),"Soft":_normalize_soft_top2(pred),
                   "fit_seconds":time.perf_counter()-t0,
                   **meta}
    # negative control with EXACT same group sizes as spatial Kmeans
    rng=np.random.default_rng(20261130+date_index*13+K)
    rand_labels=hard_kmeans.argmax(axis=1)[rng.permutation(len(xy))]
    groups["Random"]={"Hard":np.eye(K)[rand_labels],"fit_seconds":0.,
                     "negative_control_not_spatial_grouping":True}
    return groups


def coarse_only_group_mass_cost(a,b,C,A,B):
    """Nested P with independent Q^(kl) = a^(k) ⊗ b^(l), NOT transport OT Q."""
    K=A.shape[1]
    alpha=a@A
    beta=b@B
    assert np.all(alpha>.1) and np.all(beta>.1)
    ax=(a[:,None]*A)/alpha[None,:]
    by=(b[:,None]*B)/beta[None,:]
    # conditional Q product = x_i^k y_j^l, weighted ground costs.
    CK=ax.T@C@by
    LP=lil_matrix((2*K,K*K),dtype=float)
    for k in range(K):
        for l in range(K):
            LP[k,k*K+l]=1.
            LP[K+l,k*K+l]=1.
    sol=linprog(CK.ravel(),A_eq=LP.tocsr(),b_eq=np.r_[alpha,beta],
                bounds=(0,None),method="highs")
    if not sol.success:raise RuntimeError(sol.message)
    P=sol.x.reshape(K,K)
    return {"cost_bike_km":float((P*CK).sum()),
            "P_mass_error_bikes":float(max(np.max(abs(P.sum(0)-beta)),
                                         np.max(abs(P.sum(1)-alpha)))),
            "Q":"independence/product; NO optimized local OT",
            "converged":True}


def single_snapshot(snapshot,prior,index):
    loc=[snapshot[k] for k in sorted(snapshot)]
    n=len(loc)
    bikes=np.array([r["bikes"] for r in loc],int)
    slots=np.array([r["slots"] for r in loc],int)
    target=slots//2
    a0=np.maximum(bikes-target,0)
    b0=np.maximum(target-bikes,0)
    total=min(int(a0.sum()),int(b0.sum()))
    sa=proportionally_allocate(a0,total)
    sb=proportionally_allocate(b0,total)
    I=np.flatnonzero(sa>0);J=np.flatnonzero(sb>0)
    a=sa[I];b=sb[J]
    assert total==prior["actual_served_bikes_under_policy"]
    assert len(I)==prior["source_stations"] and len(J)==prior["demand_stations"]
    lat=np.array([x["lat"] for x in loc])
    lon=np.array([x["lon"] for x in loc])
    C=dist_km(lat[I],lon[I],lat[J],lon[J])
    xy=np.stack([(lon-lon.mean())*111.32*np.cos(np.deg2rad(lat.mean())),
                 (lat-lat.mean())*111.32],axis=1)
    scores={}
    for K in K_VALUES:
        groups=group_candidates(xy,K,index)
        for family,G in groups.items():
            for mode in ("Hard","Soft"):
                if mode not in G:continue
                t0=time.perf_counter()
                A=G[mode]
                _,m=conditional_Q_pairwise(a,b,C,A[I],A[J],EPS,save_plan=False)
                row={"date":DATES[index][:10],"K":K,"group_family":family,
                    "membership":mode,"epsilon_km":EPS,
                    "n_supply_stations":len(I),"n_demand_stations":len(J),
                    "actual_served_bikes_under_policy":int(total),
                    "global_exact_bike_km":prior["flat_exact_km"],
                    "flat_sinkhorn_bike_km":prior["flat_Sinkhorn_WA_I_cost_km"],
                    "group_fit_seconds":G["fit_seconds"],
                    "same_conditional_Q_solver":True,
                    "converged":bool(m["converged"]),
                    "cost_bike_km":m.get("cost_bike_km"),
                    "group_P_marginal_error_bikes":m.get("P_max_row_col_error_bikes"),
                    "max_conditional_Q_prob_err":m.get("max_conditional_prob_margin_err"),
                    "Q_solver_seconds":m.get("solver_time_s"),
                    "total_algorithm_time_incl_group_fit_seconds":G["fit_seconds"]+time.perf_counter()-t0,
                    "Q_fail_reason":m.get("reason",None)}
                scores[f"{family}_{mode}_K{K}"]=row
                print("BENCHMARK",row["date"],row["group_family"],mode,K,
                      "cost",row["cost_bike_km"],"ok",row["converged"],
                      "secs",round(row["total_algorithm_time_incl_group_fit_seconds"],3),flush=True)
                if m["converged"]:
                    assert m["cost_bike_km"]>=prior["flat_exact_km"]-.2
                    assert m["P_max_row_col_error_bikes"]<2e-5
                    assert m["max_conditional_prob_margin_err"]<3e-8
        # Two coarse-only controls on exactly the same KMeans memberships.
        for mode in ("Hard","Soft"):
            t0=time.perf_counter()
            coarse=coarse_only_group_mass_cost(a,b,C,groups["KMeans"][mode][I],
                                                   groups["KMeans"][mode][J])
            scores[f"CoarseOnly_{mode}_K{K}"]={
                  "date":DATES[index][:10],"K":K,"group_family":"CoarseOnly",
                  "membership":mode,"epsilon_km":None,
                  "n_supply_stations":len(I),"n_demand_stations":len(J),
                  "actual_served_bikes_under_policy":int(total),
                  "global_exact_bike_km":prior["flat_exact_km"],
                  "flat_sinkhorn_bike_km":prior["flat_Sinkhorn_WA_I_cost_km"],
                  "converged":True,"cost_bike_km":coarse["cost_bike_km"],
                  "same_conditional_Q_solver":False,
                  "Q_solver_seconds":0.,
                  "total_algorithm_time_incl_group_fit_seconds":time.perf_counter()-t0,
                  "group_P_marginal_error_bikes":coarse["P_mass_error_bikes"]}
            assert coarse["cost_bike_km"]>=prior["flat_exact_km"]-.2
    # Crosscheck exact KMeans Hard and Soft reproduction vs prior original
    for K in K_VALUES:
        for mode in ("Hard","Soft"):
            key=f"KMeans_{mode}_K{K}"
            current=scores[key]
            original=prior["models"][f"{mode}_K{K}"]["cost_bike_km"]
            assert current["converged"]
            assert abs(current["cost_bike_km"]-original)<.05,(key,current,original)
    return {"date":DATES[index][:10],"n_stations":len(loc),"served_bikes":total,
            "model_scores":scores}


def make_report(results,out):
    values=[x for r in results for x in r["model_scores"].values()]
    cols=["date","K","group_family","membership","converged",
          "cost_bike_km","global_exact_bike_km","flat_sinkhorn_bike_km",
          "n_supply_stations","n_demand_stations","actual_served_bikes_under_policy",
          "group_fit_seconds","Q_solver_seconds",
          "total_algorithm_time_incl_group_fit_seconds","group_P_marginal_error_bikes",
          "max_conditional_Q_prob_err","same_conditional_Q_solver","Q_fail_reason"]
    with (out/"CITIBIKE_GROUPING_BASELINE_ALL_DATES.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction="ignore")
        w.writeheader();w.writerows(values)
    groups={}
    for K in K_VALUES:
        for family in ("KMeans","GMM","FCM","CoarseOnly","Random"):
            for mode in ("Hard","Soft"):
                matches=[x for x in values if x["K"]==K and
                          x["group_family"]==family and x["membership"]==mode]
                if not matches:continue
                successful=[x for x in matches if x["converged"]]
                base=[x for x in values if x["K"]==K and
                      x["group_family"]=="KMeans" and
                      x["membership"]=="Hard"]
                bmap={x["date"]:x["cost_bike_km"] for x in base}
                gains=[100*(bmap[x["date"]]-x["cost_bike_km"])/bmap[x["date"]]
                       for x in successful]
                g={
                 "K":K,"group_family":family,"mode":mode,
                 "n_attempted_dates":len(matches),"n_converged_dates":len(successful),
                 "mean_pure_transport_cost_bike_km":float(np.mean([x["cost_bike_km"] for x in successful])) if successful else None,
                 "mean_percent_gain_vs_same_K_KMeans_Hard":float(np.mean(gains)) if gains else None,
                 "median_percent_gain_vs_same_K_KMeans_Hard":float(np.median(gains)) if gains else None,
                 "n_dates_better_than_same_K_KMeans_Hard":int(np.sum(np.array(gains)>0)),
                 "mean_s":float(np.mean([x["total_algorithm_time_incl_group_fit_seconds"] for x in successful])) if successful else None
                }
                groups[f"{family}_{mode}_K{K}"]=g
    with (out/"CITIBIKE_GROUPING_BASELINE_SUMMARY.json").open("w",encoding="utf8") as f:
        json.dump({"status":"actual-city-stock exploratory 10 dates, NOT independent unseen test",
          "note":"same stock, half-full target as research assumption, geodesic cost, group fitted from spatial XY only",
          "epsilon_km":EPS,"Ks":K_VALUES,
          "methods":"KMeans/FCM/GMM hard and top2 soft P-Q; KMeans coarse-only, random-hard negative control",
          "unfitted_publication_methods":"true low-rank Sinkhorn / multiscale not run; SA DAD original alignment inapplicable",
          "result_summary":groups,"complete_dates":len(results)},
           f,indent=2,ensure_ascii=False)
    colors={"KMeans":"#426d9b","FCM":"#da8b36","GMM":"#52957b"}
    fig,axs=plt.subplots(1,2,figsize=(13.5,5.7),layout="constrained")
    for ax,K in zip(axs,K_VALUES):
        names=[];v=[];err=[]
        for family in ("KMeans","FCM","GMM"):
            for mode in ("Hard","Soft"):
                z=groups[f"{family}_{mode}_K{K}"]
                names.append(f"{family}\n{mode}")
                v.append(z["mean_percent_gain_vs_same_K_KMeans_Hard"])
        ax.bar(range(len(v)),v,color=[colors[n.split('\n')[0]] for n in names])
        ax.axhline(0,lw=1,color="black")
        ax.set_xticks(range(len(names)),names)
        ax.set_ylabel("Mean % saving relative KMeans-Hard baseline")
        ax.set_title(f"K={K}, 10 real June stock dates")
        ax.grid(axis="y",alpha=.17)
    fig.suptitle("Different Hard and Soft clustering vs SAME 2-level P/Q OT solver, eps=0.25")
    fig.savefig(out/"FIG_REAL_FCM_GMM_VS_KMEANS_HARD_SOFT.png",dpi=180)
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(13.5,5.7),layout="constrained")
    for ax,K in zip(axs,K_VALUES):
        labels=["KMeans Hard P/Q","KMeans Soft P/Q","Hard coarse-only",
                "Soft coarse-only","Random Hard P/Q","Flat Sinkhorn"]
        means=[]
        for family,mode in [("KMeans","Hard"),("KMeans","Soft"),
                            ("CoarseOnly","Hard"),("CoarseOnly","Soft"),
                            ("Random","Hard")]:
            means.append(groups[f"{family}_{mode}_K{K}"]["mean_pure_transport_cost_bike_km"])
        means.append(np.mean([r["model_scores"][f"KMeans_Hard_K{K}"]["flat_sinkhorn_bike_km"]
                              for r in results]))
        ax.bar(range(len(labels)),means,color=["#397bb0","#e18c34",
               "#9fb8c9","#e9b987","#8a8a8a","#6e9d80"])
        ax.set_xticks(range(len(labels)),labels,rotation=27,ha="right")
        ax.set_ylabel("Mean pure shipping cost (bike-km)")
        ax.set_title(f"K={K}, same dates + station quotas")
        ax.grid(axis="y",alpha=.17)
    fig.suptitle("Effect of structured groups and conditional Q solve vs coarse-only product Q")
    fig.savefig(out/"FIG_REAL_GROUPING_VS_COARSE_ONLY_VS_FLAT.png",dpi=180)
    plt.close(fig)
    lines=["# Citi Bike 固定 R=I 的分组与软分组方法对比",
      "",
      "本实验复用之前已经探索过的10个2026-06库存日期，不是新的独立测试集。真实库存来自CityBikes历史Parquet；**每站容量半满目标是假设策略**。",
      "本次全部局部Q使用相同ε=0.25km的条件Sinkhorn，外层P均按真实组质量用线性规划。FCM/GMM软分组只保留隶属度最大的两个簇，以对齐KMeans Soft的支持数量。",
      "Hard/Soft KMeans与上一轮实测结果逐日期数值交叉校验（偏差≤0.05辆·km）。",
      "",
      "## 10日均值",
      "",
      "| K | 分组与层级模型 | 成功次数 | 平均纯地理运输成本(辆·km) | 较同K KMeans Hard改善率 | 平均模型总计算时间(s) |",
      "|---:|---|---:|---:|---:|---:|"]
    for K in K_VALUES:
        for family in ("KMeans","FCM","GMM","Random","CoarseOnly"):
            for mode in ("Hard","Soft"):
                key=f"{family}_{mode}_K{K}"
                if key not in groups:continue
                rec=groups[key]
                lines.append(f"| {K} | {family} {mode} | {rec['n_converged_dates']}/{rec['n_attempted_dates']} | {rec['mean_pure_transport_cost_bike_km']:.2f} | {rec['mean_percent_gain_vs_same_K_KMeans_Hard']:+.2f}% | {rec['mean_s']:.3f} |")
    lines.extend(["",
        "## 重要解释",
        "- 分组对比必须在**共同的运输成本和约束下**评价；不同K、不同聚类可改变运输矩阵的近似可行域，但均是物理站点的同一供需和地理距离。",
        "- 固定K比较 FC M、GMM、KMeans 的软与硬，才能排除 Soft 只是特定 Softmax 函数带来的假象。",
        "- 粗粒度基线没有优化条件Q，而假设簇间车辆随机独立运输，是有意削弱的结构消融，不应称独立出版的前沿算法。",
        "- Random Hard仅是负对照，检验地理簇是否比任意划分有意义，不是业务可用调运基线。",
        "- Mean runtime包含从同一空间坐标拟合聚类的时间 + 条件Q/P求解，不含每日期数据读取、哈希检查、可视化，不含磁盘和Github启动时延。KMeans拟合时间被每个模式计入，所有方法共享给定C计算。",
        "- Exact flat min-cost仍是全局最优下界，Flat Sinkhorn/WA-I也是重要基线，不能因没有分组就删掉。",
        "- True Multiscale OT和Low-rank Sinkhorn Factorization需要严格对应原论文实现，这里没有跑，不伪造数据；原版SA/DAD不是固定地理空间调度算法，未运行。",
        "- 结果为连续OT运输质量，尚不等于整数调运执行路线。更多无调参的跨月测试仍未实施。",
        "",
        "## 成果",
        "- [每日期数据](CITIBIKE_GROUPING_BASELINE_ALL_DATES.csv)",
        "- [全部方法成绩及审计](CITIBIKE_GROUPING_BASELINE_SUMMARY.json)",
        "- [FCM/GMM软硬方法比较](FIG_REAL_FCM_GMM_VS_KMEANS_HARD_SOFT.png)",
        "- [分组是否有用、条件Q是否有用的对比](FIG_REAL_GROUPING_VS_COARSE_ONLY_VS_FLAT.png)",
        ""])
    (out/"CITIBIKE_GROUPING_BASELINES_REPORT_ZH.md").write_text("\n".join(lines),encoding="utf8")
    print("GROUPING_BASELINES_COMPLETE",json.dumps(groups,ensure_ascii=False),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--parquet",type=Path,required=True)
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    past=json.loads(args.prior.read_text())["snapshots"]
    assert [r["snapshot"] for r in past]==DATES
    inv.SNAPSHOTS=DATES
    raw,meta=inv.getdata(args.parquet)
    assert meta["total_parquet_rows_read"]==12258719
    args.out.mkdir(parents=True,exist_ok=True)
    results=[]
    for idx in range(len(DATES)):
        try:
            r=single_snapshot(raw[idx],past[idx],idx)
            r["status"]="success"
        except Exception as ex:
            r={"date":DATES[idx][:10],"status":"FAILED: "+repr(ex),"model_scores":{}}
            raise
        results.append(r)
        (args.out/"PROGRESS_REAL_BASELINES.json").write_text(
            json.dumps({"num_complete_days":len(results),
            "days":results},indent=2,ensure_ascii=False)+"\n")
        print("DAY_COMPLETE",r["date"],flush=True)
    make_report(results,args.out)
    print("COMPLETED_ALL_GROUPING_BASELINES",flush=True)


if __name__=="__main__":
    main()
