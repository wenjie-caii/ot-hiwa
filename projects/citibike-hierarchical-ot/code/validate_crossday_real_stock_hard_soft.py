"""Cross-DATE frozen-protocol validation of Citi Bike actual-stock weighted hierarchical OT.

Ten PREDECLARED dates in June 2026, one 13:00 stored-time snapshot per day,
separate from the exploratory June15 two-window calibration.
Training-independent date selection, fixed epsilon=0.25 km and tau multiplier1,
K in {4,8}; NEVER tune to the new validation outcomes. The old July validation
and August/September locked tests are not opened.

The operator's real balancing targets are UNKNOWN; study assumes each station
has a half-dock objective. Supply and served deficits are integer quotas
constructed identically across all algorithms. Real observed stock is not
equivalent to real measured balancing demand.
R=I, same direct haversine distance c_ij across all methods. No SA/DAD fake fit.

P/Q decomposition: with common KMeans group INDEX labels (Hard one-hot vs Soft
top-2 memberships of those same centers), T_M=<P_M,C_M>.
T_S-T_H = <P_S-P_H, (C_S+C_H)/2> + <(P_S+P_H)/2, C_S-C_H>.
This is an exact symmetric ACCOUNTING decomposition, not causal isolation:
the soft/hard group marginals differ and changing Q changes P jointly.

Reports paired cost differences/gain relative to Hard, sign counts and
paired-day bootstrap CIs. 10 independent CALENDAR DATES, not assumed iid people
or proof of out-of-time generalization. All nonconverged runs retained in JSON.

Source: CityBikes NYC 2026-06 historical real stock Parquet sha256 frozen.
No raw bike trajectories, no personal data, no old-project modifications.
"""
from __future__ import annotations
import argparse, csv, json, time
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import preflight_actual_inventory_snapshots as inv
from run_first_real_stock_hierarchical_ot import (
    dist_km, exact_transport_cost_integer, greedy_transport,
)
from sweep_real_stock_ot_epsilon_groups_softness import (
    geo_groups, softly_assigned, conditional_Q_pairwise, sinkhorn_with_audit,
)

DATES = [
    "2026-06-02 13:00:00",
    "2026-06-05 13:00:00",
    "2026-06-08 13:00:00",
    "2026-06-11 13:00:00",
    "2026-06-14 13:00:00",
    "2026-06-17 13:00:00",
    "2026-06-20 13:00:00",
    "2026-06-23 13:00:00",
    "2026-06-26 13:00:00",
    "2026-06-29 13:00:00",
]

def proportionally_allocate(weights, total):
    w=np.asarray(weights,int)
    assert np.all(w>=0) and 0<=total<=w.sum()
    if total==0:return np.zeros_like(w)
    ideal=w.astype(float)*total/int(w.sum())
    ans=np.floor(ideal).astype(int)
    n=total-int(ans.sum())
    ix=np.argsort(-(ideal-ans),kind="stable")[:n]
    ans[ix]+=1
    assert int(ans.sum())==total and np.all(ans<=w)
    return ans

def one_date(raw,which,Klist,epsilon):
    loc=[raw[station] for station in sorted(raw)]
    bikes=np.array([x["bikes"] for x in loc],int)
    slots=np.array([x["slots"] for x in loc],int)
    inventory_goal=slots//2
    surplus=np.maximum(bikes-inventory_goal,0)
    deficit=np.maximum(inventory_goal-bikes,0)
    total=min(int(surplus.sum()),int(deficit.sum()))
    assert total>2000,("empty real stock supply",which,total)
    served_supply=proportionally_allocate(surplus,total)
    served_deficit=proportionally_allocate(deficit,total)
    I=np.flatnonzero(served_supply>0)
    J=np.flatnonzero(served_deficit>0)
    a=served_supply[I];b=served_deficit[J]
    assert int(a.sum())==int(b.sum())==total
    lat=np.array([x["lat"] for x in loc])
    lon=np.array([x["lon"] for x in loc])
    C=dist_km(lat[I],lon[I],lat[J],lon[J])
    center_x=np.mean(lon)
    center_y=np.mean(lat)
    XY=np.stack([(lon-center_x)*111.32*np.cos(np.deg2rad(center_y)),
                 (lat-center_y)*111.32],axis=1)
    t0=time.perf_counter()
    exact,_=exact_transport_cost_integer(a,b,C,return_edges=False)
    exact_cost=exact["cost_integer_km"]
    exact["walltime_including_arc_construction_sec"]=time.perf_counter()-t0
    flat,flatmeta=sinkhorn_with_audit(
        a/a.sum(),b/b.sum(),C,epsilon,maxiter=2200,tol=2.5e-9)
    flat_cost=float((flat*C).sum()*total) if flat is not None else None
    row={
        "snapshot":DATES[which],
        "raw_status_stations":len(loc),
        "source_stations":len(I),"demand_stations":len(J),
        "policy_surplus_bikes":int(surplus.sum()),
        "policy_deficit_bikes":int(deficit.sum()),
        "actual_served_bikes_under_policy":total,
        "unserved_policy_deficit_bikes":int(deficit.sum()-total),
        "unused_policy_surplus_bikes":int(surplus.sum()-total),
        "flat_exact_km":exact_cost,
        "flat_exact_method":"integer full-bipartite OR-Tools mincost, per-edge km rounded to 0.001",
        "flat_solver_s":exact["walltime_including_arc_construction_sec"],
        "flat_Sinkhorn_WA_I_cost_km":flat_cost,
        "flat_Sinkhorn_WA_I_solver_audit":flatmeta,
        "models":{},"accounting_decompositions":{},
    }
    for K in Klist:
        sq,two,hard,tau_base=geo_groups(XY,K)
        soft=softly_assigned(sq,two,K,tau_base)
        tmp={}
        for name,A in (("Hard",hard),("Soft",soft)):
            _,run=conditional_Q_pairwise(
                a,b,C,A[I],A[J],epsilon,save_plan=False)
            if run["converged"]:
                T=run["cost_bike_km"]
                if run["P_max_row_col_error_bikes"]>2e-5 or run["max_conditional_prob_margin_err"]>3e-8:
                    run["converged"]=False
                    run["reason"]="Mass marginal tolerance failed"
                elif T<exact_cost-.2:
                    run["converged"]=False
                    run["reason"]="Below full mincost lower bound: suspected invalid plan"
            row["models"][f"{name}_K{K}"]=run
            if run["converged"]:
                tmp[name]=run
        if len(tmp)==2:
            ph=np.array(tmp["Hard"]["P"])
            ps=np.array(tmp["Soft"]["P"])
            ch=np.array(tmp["Hard"]["expected_transport_cost_C_km"])
            cs=np.array(tmp["Soft"]["expected_transport_cost_C_km"])
            delta=float((ps*cs).sum()-(ph*ch).sum())
            pterm=float(((ps-ph)*(.5*(cs+ch))).sum())
            qterm=float(((.5*(ps+ph))*(cs-ch)).sum())
            assert abs(delta-pterm-qterm)<1e-5
            row["accounting_decompositions"][f"K{K}"]={
                "soft_minus_hard_bike_km":delta,
                "symmetric_P_change_contribution_bike_km":pterm,
                "symmetric_conditional_Q_cost_change_contribution_bike_km":qterm,
                "interpretation":"exact algebraic cost decomposition; NOT causal attribution because group marginals differ",
                "soft_cost_gain_percent_relative_hard":float(
                    100*(tmp["Hard"]["cost_bike_km"]-tmp["Soft"]["cost_bike_km"])/
                    tmp["Hard"]["cost_bike_km"])
            }
    return row

def generate(results,out,epsilon):
    good=[]
    for item in results:
        if all(item["models"].get(f"{method}_K{K}",{}).get("converged",False)
               for method in ("Hard","Soft") for K in (4,8)):
            good.append(item)
    rows=[]
    for item in results:
        for K in (4,8):
            h=item["models"].get(f"Hard_K{K}",{})
            s=item["models"].get(f"Soft_K{K}",{})
            d=item["accounting_decompositions"].get(f"K{K}",{})
            rows.append({
                "date":item["snapshot"][:10],
                "K":K,"epsilon_km":epsilon,
                "stations":item["raw_status_stations"],
                "supply_nodes":item["source_stations"],
                "demand_nodes":item["demand_stations"],
                "served_bikes":item["actual_served_bikes_under_policy"],
                "flat_exact_bike_km":item["flat_exact_km"],
                "flat_sinkhorn_bike_km":item["flat_Sinkhorn_WA_I_cost_km"],
                "Hard_converged":h.get("converged"),
                "Soft_converged":s.get("converged"),
                "Hard_bike_km":h.get("cost_bike_km"),
                "Soft_bike_km":s.get("cost_bike_km"),
                "Soft_gain_percent":d.get("soft_cost_gain_percent_relative_hard"),
                "Soft_minus_Hard_bike_km":d.get("soft_minus_hard_bike_km"),
                "P_accounting_bike_km":d.get("symmetric_P_change_contribution_bike_km"),
                "Q_accounting_bike_km":d.get("symmetric_conditional_Q_cost_change_contribution_bike_km"),
                "Hard_Q_max_iter":h.get("max_Q_iterations"),
                "Soft_Q_max_iter":s.get("max_Q_iterations"),
                "Hard_total_s":h.get("solver_time_s"),
                "Soft_total_s":s.get("solver_time_s")
            })
    fieldnames=list(rows[0])
    with (out/"CITIBIKE_CROSSDATE_VALIDATION_ROWS.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=fieldnames)
        w.writeheader();w.writerows(rows)

    rng=np.random.default_rng(20261130)
    stats={}
    for K in (4,8):
        rows0=[r for r in rows if r["K"]==K and r["Soft_gain_percent"] is not None]
        gain=np.array([r["Soft_gain_percent"] for r in rows0],float)
        pcon=np.array([r["P_accounting_bike_km"] for r in rows0],float)
        qcon=np.array([r["Q_accounting_bike_km"] for r in rows0],float)
        if len(gain):
            boots=rng.integers(0,len(gain),size=(10000,len(gain)))
            means=gain[boots].mean(1)
            ci=np.quantile(means,[.025,.975]).tolist()
            # Unpaired day pairs are spaced across calendar; no full iid claim.
            positive=int(np.sum(gain>0))
            p=float(binomtest(positive,len(gain),p=.5,alternative="two-sided").pvalue)
            stats[f"K{K}"]={
                "n_paired_dates":len(gain),
                "Soft_advantage_on_days":positive,
                "Hard_advantage_on_days":int(np.sum(gain<0)),
                "mean_Soft_gain_percent":float(gain.mean()),
                "median_Soft_gain_percent":float(np.median(gain)),
                "bootstrap_day_level_95CI_mean_Soft_gain_percent":ci,
                "sign_test_two_sided_p_exploratory_not_iid_guarantee":p,
                "mean_symmetric_P_term_bike_km":float(pcon.mean()),
                "mean_symmetric_Q_term_bike_km":float(qcon.mean()),
                "all_gain_values_percent":gain.tolist()
            }
        else:
            stats[f"K{K}"]={"n_paired_dates":0,"status":"ALL failed"}
    report={"source":"CityBikes June 2026 real station historical status",
            "interpretation":"date-spaced replication only, not independent human samples, still within June pretest",
            "protocol_frozen_a_priori":{
                "dates":DATES,"time_stored_literal":"13:00:00 no timezone claim",
                "K":[4,8],"epsilon_km":epsilon,
                "soft_top_two_temperature_factor":1.0,
                "point_cost":"great-circle geodesic km, fixed R=I",
                "inventory_target":"hypothetical 50% dock capacity",
                "demand_policy":"same deterministic proportional served shortage by station for all solvers",
                "dataset_test":"no July tuning; Aug/Sep locked and unexamined",
                "failure_protocol":"report all non-converged configs, do not drop without explicit count"
            },
            "n_calendar_dates_attempted":len(results),
            "n_complete_four_model_dates":len(good),
            "statistical_summary":stats,
            "snapshots":results}
    (out/"CITIBIKE_CROSSDATE_VALIDATION_RESULTS.json").write_text(
        json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    colors={"K4":"#2c76b1","K8":"#d6863c"}
    x=np.arange(len(results))
    fig,ax=plt.subplots(figsize=(12.5,5),layout="constrained")
    for j,K in enumerate((4,8)):
        values=[r["Soft_gain_percent"] for r in rows if r["K"]==K]
        ax.bar(x+(-.2 if K==4 else .2),values,width=.38,label=f"K={K}",
               color=colors[f"K{K}"])
    ax.axhline(0,color="black",linewidth=1)
    ax.set_xticks(x,labels=[z["snapshot"][5:10] for z in results],rotation=35)
    ax.set_ylabel("100 × (Hard cost − Soft cost) / Hard cost (%)")
    ax.set_xlabel("Different June calendar dates, one snapshot per date")
    ax.set_title("Actual historical stock, assumed half-full target | positive = Soft wins")
    ax.grid(axis="y",alpha=.25)
    ax.legend()
    fig.savefig(out/"CROSSDATE_SOFT_HARD_COST_GAIN.png",dpi=190)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(11.5,5.5),layout="constrained")
    colors0={"P":"#3778b7","Q":"#d68d41"}
    width=.36
    for i,K in enumerate((4,8)):
        vals=[r for r in rows if r["K"]==K]
        pvals=[v["P_accounting_bike_km"] for v in vals]
        qvals=[v["Q_accounting_bike_km"] for v in vals]
        z=x+(-.2 if K==4 else .2)
        ax.bar(z-width*.24,pvals,width*.45,color=colors0["P"],
               alpha=.65 if K==4 else 1,label=("P symmetric term" if K==4 else None))
        ax.bar(z+width*.24,qvals,width*.45,color=colors0["Q"],
               alpha=.65 if K==4 else 1,label=("conditional Q symmetric term" if K==4 else None))
    ax.axhline(0,color="black",lw=1)
    ax.set_xticks(x,labels=[z["snapshot"][5:10] for z in results],rotation=35)
    ax.set_ylabel("Soft − Hard difference in bike-km")
    ax.set_xlabel("Dates (light bars K4, dark bars K8)")
    ax.set_title("Exact algebraic accounting of cost delta: P term + conditional-Q term")
    ax.grid(axis="y",alpha=.2)
    ax.legend()
    fig.savefig(out/"CROSSDATE_P_VS_CONDITIONAL_Q_COST_ACCOUNTING.png",dpi=190)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5.5),layout="constrained")
    for K in (4,8):
        sub=[r for r in rows if r["K"]==K]
        for mode,c,marker in [
            ("Hard","#2b7ab1","o"),
            ("Soft","#cf793b","s")]:
            vals=[100*(r[f"{mode}_bike_km"]/r["flat_exact_bike_km"]-1)
                  if r[f"{mode}_bike_km"] is not None else np.nan for r in sub]
            ax.plot(x,vals,color=c,ls="-" if K==4 else "--",marker=marker,
                    label=f"{mode} K{K}")
    ax.set_xticks(x,labels=[r["snapshot"][5:10] for r in results],rotation=35)
    ax.set_xlabel("June day (snapshot at 13:00 stored time)")
    ax.set_ylabel("Cost excess vs full exact flat OT (%)")
    ax.set_title("Absolute headroom: hierarchy versus actual full-network min-cost benchmark")
    ax.grid(alpha=.2);ax.legend()
    fig.savefig(out/"CROSSDATE_EXACT_MINCOST_GAP.png",dpi=190)
    plt.close(fig)
    doc=["# 跨日期真实库存：Hard / Soft 双层 OT 严格验证","",
         "**固定实验协议**：2026-06 的10个事先确定日期（各选13:00字面时刻），R=I、K=4或8、ε=0.25 km、Soft top-2温度倍率1.0；目标库存半满为人为策略，不是运营商真值。",
         "所有方法同一车站可运整数质量约束，报告连续 P/Q 方案相对于精确整数平坦OT的成本差；连续方案尚非实车整数派车方案。",
         "没有在本轮重新扫描 ε/K/τ，也没有动用预留的2026-07与8-9月数据。","",
         "## 主要结果","",
         "| K | 完成配对的日期 | Soft成本更低的日期 | 平均Soft改善率(%) | 逐日bootstrap 95% CI | 双侧符号检验p（探索性） |",
         "|---:|---:|---:|---:|---:|---:|"]
    for K in (4,8):
        st=stats[f"K{K}"]
        if st.get("n_paired_dates",0):
            ci=st["bootstrap_day_level_95CI_mean_Soft_gain_percent"]
            doc.append(f"| {K} | {st['n_paired_dates']} | {st['Soft_advantage_on_days']} | {st['mean_Soft_gain_percent']:.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] | {st['sign_test_two_sided_p_exploratory_not_iid_guarantee']:.4g} |")
        else:doc.append(f"| {K} | 0 | N/A | N/A | N/A | N/A |")
    doc+=["","## P/Q 机制：严格区分代数分解与因果归因","",
          "对每个固定 K，同一组中心编号意味着Hard与Soft的 组级矩阵P、条件组运输均值C具有相同的索引，但各自组质量、条件边缘随软硬分组变化。",
          "精确恒等式：",
          "",
          "$$",
          r"\Delta T=\langle P_S-P_H,\tfrac12(C_S+C_H)\rangle+\langle\tfrac12(P_S+P_H),C_S-C_H\rangle.",
          "$$",
          "",
          "第一项只表示P变化的对称账面贡献，第二项表示条件Q成本变化的对称账面贡献；因为P和Q相互耦合、组质量边缘不同，**二者不是分别干预P、Q的因果效应**。不能据此单独宣称“优势由P导致”。",
          "",
          "## 数据质量、研究限制",
          "- 每个日期一组真实库存状态，跨日期但全部属于同一个6月；可能有星期/天气/时间相关性，bootstrap和符号检验仅供探索性参考。",
          "- 原始日期没有明确时区标注，13:00为存储字段字面时间。库存均由官方兼容 CityBikes 第三方历史归档实测。",
          "- 总需求不平衡时，按固定比例为所有算法分配相同的可服务源、目标站点整数质量；未满足需求单列保存，不能冒充现实中所有缺口都被满足。",
          "- 成本为大圆地理距离，没有道路、卡车容量、单向交通、排队或运营实际政策信息。",
          "- SA/DAD不是固定地理成本的原生调运算法；WA-I平坦Sinkhorn已作为基线；不捏造未运行的SA/DAD成绩。",
          "",
          "## 图表",
          "- [逐日期Soft相对Hard成本改善](CROSSDATE_SOFT_HARD_COST_GAIN.png)",
          "- [P和条件Q的账面成本分解](CROSSDATE_P_VS_CONDITIONAL_Q_COST_ACCOUNTING.png)",
          "- [和全局平坦OT之间的差距](CROSSDATE_EXACT_MINCOST_GAP.png)",
          "- [逐日期逐模型机器可读表](CITIBIKE_CROSSDATE_VALIDATION_ROWS.csv)",
          "- [完整P和条件成本矩阵、每次质量边缘与求解审计](CITIBIKE_CROSSDATE_VALIDATION_RESULTS.json)",
          ""]
    (out/"CITIBIKE_CROSSDATE_VALIDATION_REPORT_ZH.md").write_text(
        "\n".join(doc),encoding="utf8")
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--epsilon",type=float,default=.25)
    p.add_argument("--range",nargs=2,type=int,default=[0,10],
                   help="predeclared half-open index range in the fixed ten dates")
    args=p.parse_args()
    assert abs(args.epsilon-.25)<1e-10,("frozen",args.epsilon)
    a,b=args.range
    assert 0<=a<b<=len(DATES)
    dates=DATES[a:b]
    inv.SNAPSHOTS=dates
    snapshots,metadata=inv.getdata(args.input)
    results=[]
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    for local_idx,stock in enumerate(snapshots):
        global_idx=a+local_idx
        try:
            row=one_date(stock,global_idx,[4,8],args.epsilon)
        except Exception as exc:
            # All failures preserved, no cherry-picking complete dates.
            row={"snapshot":DATES[global_idx],"failure":repr(exc),
                 "status":"ERROR recorded with full traceback in GitHub Actions log"}
        results.append(row)
        (out/"partial_validation.json").write_text(
            json.dumps({"fixed_dates_subset":dates,"finished_dates":results,
                        "parquet_all_rows_read":metadata["total_parquet_rows_read"]},
                       indent=2,ensure_ascii=False)+"\n")
        print("DATE_VALIDATION_COMPLETED",DATES[global_idx],
              {k:v for k,v in row.items() if k in ("source_stations","demand_stations",
                 "actual_served_bikes_under_policy","flat_exact_km","failure")},
              {k:v.get("cost_bike_km") for k,v in row.get("models",{}).items()},
              flush=True)
    assert len(results)==b-a
    (out/"subset_results.json").write_text(json.dumps({
        "selected_indices":[a,b],"dates":dates,"epsilon":args.epsilon,
        "parquet_rows":metadata["total_parquet_rows_read"],
        "date_results":results},ensure_ascii=False,indent=2)+"\n")
    if a==0 and b==10 and all("failure" not in x for x in results):
        generate(results,out,args.epsilon)
    print("CROSSDATE_SUBSET_DONE",a,b,flush=True)

if __name__=="__main__":
    main()
