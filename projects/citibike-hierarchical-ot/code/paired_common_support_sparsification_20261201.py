"""Real Citi Bike OT comparison: ORIGINAL OTT-JAX LRSinkhorn vs
AN ADAPTED MULTISCALE-inspired coarse-to-fine sparse min-cost flow.

The Multiscale-inspired support restriction is NOT a reproduction of
Gerber & Maggioni (2017) or Schmitzer's C++ MultiScaleOT code. We make
the limitation explicit; no published multiscale software is disguised
as our own reproduction.

LOW-RANK: ott-jax==0.6.0's LRSinkhorn(rank=r) on an EXACT SAME observed
great-circle cost matrix (as our existing city OT), not POT's squared
Euclidean low-rank API. We evaluate REAL geographic cost <C,Gamma>,
not entropic/regularized objective, and independently audit marginals.

DATA: CityBikes June2026 verified actual historical station inventories,
assumed target of half each station capacity. Target is NOT actual
reported operator dispatch desire. Deterministic station subsets
and same proportional-served integer quotas for all solvers.

COST: great-circle km, physically-meaningful geographic proxy. No roads.
SIZES: <=150, <=350, entire active city (all count nonzero). Two
predeclared different calendar dates June05 and June26, both previously
used in benchmark exploration. This is SCALE preflight, not blinded test.
Runs with any failure/numerical issue are recorded, not silently dropped.
"""
from __future__ import annotations
import argparse, csv, json, math, resource, time, warnings, traceback
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix
from sklearn.cluster import KMeans
from ortools.graph.python import min_cost_flow
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import preflight_actual_inventory_snapshots as inv
from validate_crossday_real_stock_hard_soft import DATES, proportionally_allocate
from run_first_real_stock_hierarchical_ot import dist_km, exact_transport_cost_integer
from sweep_real_stock_ot_epsilon_groups_softness import geo_groups, softly_assigned, conditional_Q_pairwise, sinkhorn_with_audit

LOCKED_EPSILON=.25
DATES_SELECTED=("2026-06-05 13:00:00","2026-06-26 13:00:00")
SIZES=(150,350,0)  # 0 = all source AND all demand nodes
LOW_RANKS=(8,16,32)
ALLOWED_GROUP_K=8


def stage_case(data,size):
    loc=[data[k] for k in sorted(data)]
    real=np.array([z["bikes"] for z in loc],dtype=np.int64)
    dock=np.array([z["slots"] for z in loc],dtype=np.int64)
    half=dock//2
    supply=np.maximum(real-half,0)
    demand=np.maximum(half-real,0)
    if size:
        s=np.flatnonzero(supply>0)
        t=np.flatnonzero(demand>0)
        # Fixed rank selection: largest source and target station deviations,
        # stable station ID tie break because loc is sorted by station UID.
        s=s[np.argsort(-supply[s],kind="stable")[:size]]
        t=t[np.argsort(-demand[t],kind="stable")[:size]]
        mask_s=np.zeros(len(loc),bool);mask_t=np.zeros(len(loc),bool)
        mask_s[s]=True;mask_t[t]=True
        supply[~mask_s]=0;demand[~mask_t]=0
    total=min(int(supply.sum()),int(demand.sum()))
    assert total>500,(size,total)
    a0=proportionally_allocate(supply,total)
    b0=proportionally_allocate(demand,total)
    i=np.flatnonzero(a0>0);j=np.flatnonzero(b0>0)
    a=a0[i];b=b0[j]
    assert a.sum()==b.sum()==total
    lat=np.array([r["lat"] for r in loc]);lon=np.array([r["lon"] for r in loc])
    C=dist_km(lat[i],lon[i],lat[j],lon[j])
    x=np.stack([(lon-lon.mean())*111.32*np.cos(np.deg2rad(lat.mean())),
                (lat-lat.mean())*111.32],axis=1)
    return {"a":a,"b":b,"C":C,"coord_all":x,
            "coord_src":x[i],"coord_tgt":x[j],
            "lat_src":lat[i],"lon_src":lon[i],
            "lat_tgt":lat[j],"lon_tgt":lon[j],
            "src_indices":i,"tgt_indices":j,
            "total_real_status_stations":len(loc),
            "source_nodes":len(a),"target_nodes":len(b),
            "bikes":int(total),
            "unserved_policy_deficit":int(demand.sum()-total),
            "unused_policy_supply":int(supply.sum()-total)}


def lowrank_ott_arbitrary_cost(C,a,b,r):
    # Important: JAX lowrank factors Q,R,g are NOT the HiWA group P/Q.
    import jax
    import jax.numpy as jnp
    import ott
    from ott.geometry import geometry
    from ott.problems.linear import linear_problem
    from ott.solvers.linear import sinkhorn_lr
    t0=time.perf_counter()
    geom=geometry.Geometry(
        cost_matrix=jnp.asarray(C,dtype=jnp.float64),
        epsilon=LOCKED_EPSILON,
        scale_cost=1.)
    prob=linear_problem.LinearProblem(geom,
        a=jnp.asarray(a/a.sum(),dtype=jnp.float64),
        b=jnp.asarray(b/b.sum(),dtype=jnp.float64))
    solver=sinkhorn_lr.LRSinkhorn(
        rank=int(r),initializer=None,epsilon=0.,
        max_iterations=250,threshold=1e-4,
        inner_iterations=10)
    with warnings.catch_warnings(record=True) as stack:
        warnings.simplefilter("always")
        result=solver(prob)
        # Materialize actual coupling only for audit. Main LR factorization is
        # stored as Q,R,g and scales approximately (n+m)*rank.
        transport=np.asarray(jax.device_get(result.matrix),dtype=float)
        converged=bool(np.asarray(jax.device_get(result.converged)))
        steps=int(np.asarray(jax.device_get(result.n_iters)))
        emitted=[str(x.message)[:250] for x in stack]
    elapsed=time.perf_counter()-t0
    if not np.all(np.isfinite(transport)) or np.min(transport)<-1e-12:
        raise RuntimeError("nonfinite or negative lowrank transport")
    physical=transport*a.sum()
    error=float(max(np.max(abs(physical.sum(1)-a)),np.max(abs(physical.sum(0)-b))))
    return {
        "algorithm":"OTT-JAX 0.6.0 LRSinkhorn original factor algorithm on direct supplied cost_matrix",
        "rank":int(r),"original_haversine_cost":True,
        "solver_converged":converged,"marginal_error_bikes":error,
        "feasible_transport":bool(converged and error<.025),
        "linear_cost_bike_km":float(np.sum(physical*C)),
        "runtime_incl_jax_compilation_and_materialization_s":elapsed,
        "n_iterations":steps,"warning_messages":emitted,
        "ott_version":getattr(ott,"__version__","0.6.0"),
        "no_real_vehicle_integer_dispatch":True}


def lowcost_group_coarse(Psrc,Ptgt,a,b,K):
    """One coarse unregularized KxK LP, used to build multiscale support."""
    sf=KMeans(n_clusters=K,random_state=42,n_init=10).fit(Psrc)
    tf=KMeans(n_clusters=K,random_state=42,n_init=10).fit(Ptgt)
    ai=np.bincount(sf.labels_,weights=a,minlength=K).astype(np.int64)
    bi=np.bincount(tf.labels_,weights=b,minlength=K).astype(np.int64)
    assert ai.sum()==bi.sum() and min(ai)>0 and min(bi)>0
    C=np.linalg.norm(sf.cluster_centers_[:,None,:]-tf.cluster_centers_[None,:,:],axis=2)
    sol=min_cost_flow.SimpleMinCostFlow()
    for k in range(K):
        for l in range(K):
            sol.add_arc_with_capacity_and_unit_cost(k,K+l,int(min(ai[k],bi[l])),int(round(1000*C[k,l])))
    for k in range(K):sol.set_node_supply(k,int(ai[k]))
    for l in range(K):sol.set_node_supply(K+l,-int(bi[l]))
    status=sol.solve()
    assert status==sol.OPTIMAL,("coarse flow failed",status)
    P=np.zeros((K,K),dtype=int)
    for arc in range(sol.num_arcs()):
        P[sol.tail(arc),sol.head(arc)-K]=sol.flow(arc)
    assert np.array_equal(P.sum(1),ai) and np.array_equal(P.sum(0),bi)
    return P,sf.labels_,tf.labels_


def solve_sparse_cost(a,b,C,edges):
    n,m=C.shape
    solver=min_cost_flow.SimpleMinCostFlow()
    for i,j in sorted(edges):
        solver.add_arc_with_capacity_and_unit_cost(
            int(i),int(n+j),int(min(a[i],b[j])),
            int(round(float(C[i,j])*1000)))
    for i in range(n):solver.set_node_supply(i,int(a[i]))
    for j in range(m):solver.set_node_supply(n+j,-int(b[j]))
    start=time.perf_counter()
    status=solver.solve()
    secs=time.perf_counter()-start
    if status!=solver.OPTIMAL:
        return None,secs,str(status)
    cost=solver.optimal_cost()/1000.
    assert cost>=0
    return float(cost),secs,"OPTIMAL"


def multiscale_adapted_sparse(a,b,C,xyx,xyy,coarse_K=8):
    """Coarse KMeans mass LP -> sparse candidate links -> expand k until feasible.

    ADAPTATION: It is NOT published Gerber/Maggioni algorithm or C++ ShortCut.
    Preserves all physical source/target margins exactly, integer vehicles.
    It is a first honest coarse-to-fine comparison on same city dataset.
    """
    t0=time.perf_counter()
    P,sl,tl=lowcost_group_coarse(xyx,xyy,a,b,coarse_K)
    n,m=C.shape
    positive={k:set(np.flatnonzero(P[k]>0)) for k in range(coarse_K)}
    attempts=[]
    # Adaptive coarse-to-fine support. Full cost is materialized for
    # nearest neighbor candidates. This implementation is NOT linear-memory.
    for k_near in (4,8,16,32,64,128,max(n,m)):
        links=set()
        ksrc=min(k_near,m);ktgt=min(k_near,n)
        # Source nearest destinations + coarse transport group-aware candidates.
        for i in range(n):
            nearest=np.argpartition(C[i],ksrc-1)[:ksrc]
            links.update((int(i),int(j)) for j in nearest)
            allowed=np.flatnonzero(np.isin(tl,list(positive[int(sl[i])])))
            if len(allowed):
                z=min(max(2,k_near//2),len(allowed))
                ids=allowed[np.argpartition(C[i,allowed],z-1)[:z]]
                links.update((int(i),int(j)) for j in ids)
        # Every deficit has candidate suppliers: correct column feasibility.
        for j in range(m):
            nearest=np.argpartition(C[:,j],ktgt-1)[:ktgt]
            links.update((int(i),int(j)) for i in nearest)
        cost,solving,status=solve_sparse_cost(a,b,C,links)
        attempts.append({"nearest_k":k_near,"candidate_arcs":len(links),
                         "solver_seconds":solving,"status":status})
        if cost is not None:
            return {
              "algorithm":"ADAPTED coarse-KMeans-to-fine adaptive sparse integer min-cost OT (not published MultiscaleOT solver)",
              "solver_converged":True,"feasible_transport":True,
              "linear_cost_bike_km":cost,
              "candidate_arcs":len(links),
              "all_possible_arcs":n*m,
              "fraction_transport_arcs_kept":len(links)/(n*m),
              "coarse_K":coarse_K,"adaptive_steps":attempts,
              "runtime_incl_dense_cost_support_construction_s":time.perf_counter()-t0,
              "original_haversine_cost":True,"marginal_error_bikes":0.,
              "integral_vehicle_dispatch":True}
    return {"algorithm":"ADAPTED coarse-to-fine sparse mincost","solver_converged":False,
            "feasible_transport":False,"adaptive_steps":attempts,
            "runtime_incl_dense_cost_support_construction_s":time.perf_counter()-t0}


def run_case(snapshot,date,size):
    d=stage_case(snapshot,size)
    a,b,C=d["a"],d["b"],d["C"]
    exact_start=time.perf_counter()
    opt,flow=exact_transport_cost_integer(a,b,C,return_edges=False)
    opt_time=time.perf_counter()-exact_start
    optcost=opt["cost_integer_km"]
    baseline={"method":"Full exact min-cost flow",
              "feasible_transport":True,"solver_converged":True,
              "linear_cost_bike_km":optcost,"marginal_error_bikes":0.,
              "runtime_s":opt_time,
              "all_possible_arcs":C.size,"integral_vehicle_dispatch":True}
    t0=time.perf_counter()
    q,md=sinkhorn_with_audit(a/a.sum(),b/b.sum(),C,LOCKED_EPSILON,maxiter=8000)
    flat={"method":"Flat Sinkhorn / WA-I (same epsilon)",
          "feasible_transport":q is not None,
          "solver_converged":q is not None,
          "linear_cost_bike_km":float(q.sum() * 0 + np.sum(q*C)*a.sum()) if q is not None else None,
          "marginal_error_bikes":float(md["max_prob_marginal_error"]*a.sum()) if q is not None else None,
          "runtime_s":time.perf_counter()-t0,
          "convergence_detail":md,"integral_vehicle_dispatch":False}
    if flat["feasible_transport"]:
        assert flat["linear_cost_bike_km"]>=optcost-.2
    out={"date":date,"limit_each_domain":size if size else "FULL",
         "source_nodes":d["source_nodes"],"target_nodes":d["target_nodes"],
         "ship_bikes":d["bikes"],"full_station_status_nodes":d["total_real_status_stations"],
         "unserved_deficit":d["unserved_policy_deficit"],
         "cost":"Great-circle geodesic km, as old frozen HiWA comparison",
         "policy":"Assumed each dock at half capacity, not measured operator demand",
         "methods":{"full_exact_min_cost":baseline,"flat_sinkhorn":flat}}
    # KMeans hard/soft same original P/Q conditional solver for all scales.
    # Kmeans spatial citywide partition may have NO source mass or NO target
    # mass on a top-N node subset. Empty group makes conditional Q invalid.
    # Pre-registered fallback K=8→6→4→2 based ONLY on group mass
    # feasibility, never on transport cost / Hard-vs-Soft performance.
    groupfit_start=time.perf_counter()
    for km in (8,6,4,2):
        sq,two,H,tau=geo_groups(d["coord_all"],km)
        if np.min(a@H[d["src_indices"]])>.01 and np.min(b@H[d["tgt_indices"]])>.01:
            break
    else: raise RuntimeError("No nonempty source+target hard group partition")
    S=softly_assigned(sq,two,km,tau)
    groupfit_seconds=time.perf_counter()-groupfit_start
    for label,A in [("Hard_PQ",H),("Soft_PQ",S)]:
        t0=time.perf_counter()
        _,rec=conditional_Q_pairwise(a,b,C,A[d["src_indices"]],A[d["tgt_indices"]],
                                    LOCKED_EPSILON,save_plan=False)
        entry={
            "method":label,"K":km,"K_selected_mass_feasible_not_cost_tuned":True,"solver_converged":bool(rec["converged"]),
            "feasible_transport":bool(rec["converged"] and
                  rec.get("max_conditional_prob_margin_err",np.inf)<3e-8 and
                  rec.get("P_max_row_col_error_bikes",np.inf)<2e-5),
            "linear_cost_bike_km":rec.get("cost_bike_km"),
            "marginal_error_bikes":None if not rec["converged"] else
                 float(rec["max_conditional_prob_margin_err"]*max(d["bikes"],1)),
            "runtime_s":time.perf_counter()-t0+groupfit_seconds,
            "group_fit_s":groupfit_seconds,
            "integral_vehicle_dispatch":False}
        out["methods"][label]=entry
    multi=multiscale_adapted_sparse(a,b,C,d["coord_src"],d["coord_tgt"],coarse_K=km)
    multi["runtime_s"]=multi["runtime_incl_dense_cost_support_construction_s"]
    out["methods"]["coarse_to_fine_sparse_adapted"]=multi
    for rank in LOW_RANKS:
        name=f"OTT_LRSinkhorn_rank{rank}"
        try:
            x=lowrank_ott_arbitrary_cost(C,a,b,rank)
            x["runtime_s"]=x["runtime_incl_jax_compilation_and_materialization_s"]
            out["methods"][name]=x
        except Exception as e:
            out["methods"][name]={
                "method":name,"solver_converged":False,
                "feasible_transport":False,"error":repr(e),
                "traceback":traceback.format_exc()[-2500:]}
    for name,obj in out["methods"].items():
        if obj.get("feasible_transport") and obj.get("linear_cost_bike_km") is not None:
            value=obj["linear_cost_bike_km"]
            obj["gap_vs_exact_percent"]=100*(value/optcost-1)
            assert value>=optcost-.3,(name,value,optcost)
        print("CASE_RESULT",date,size,name,
              obj.get("linear_cost_bike_km"),"valid",obj.get("feasible_transport"),
              "time",obj.get("runtime_s"),"error",obj.get("error"),flush=True)
    return out


def write_results(out,data):
    rows=[]
    for d in data["cases"]:
        for name,m in d["methods"].items():
            rows.append({"date":d["date"],"limit":d["limit_each_domain"],
             "source_nodes":d["source_nodes"],"target_nodes":d["target_nodes"],
             "bikes":d["ship_bikes"],"method":name,
             "cost_bike_km":m.get("linear_cost_bike_km"),
             "gap_pct":m.get("gap_vs_exact_percent"),
             "wall_s":m.get("runtime_s"),
             "feasible":m.get("feasible_transport"),
             "converged":m.get("solver_converged"),
             "marginal_error_bikes":m.get("marginal_error_bikes"),
             "candidate_arcs":m.get("candidate_arcs"),
             "failure_reason":m.get("error")})
    with (out/"REAL_CITY_OT_LOW_RANK_MULTISCALE_SCALING.csv").open("w",newline="") as f:
        keys=list(rows[0])
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader();w.writerows(rows)
    fig,axes=plt.subplots(1,2,figsize=(14,5.8),layout="constrained")
    palette={"full_exact_min_cost":"#333333","flat_sinkhorn":"#659777",
      "Hard_PQ":"#336f9c","Soft_PQ":"#d58945",
      "coarse_to_fine_sparse_adapted":"#806db5",
      "OTT_LRSinkhorn_rank8":"#cb6b73",
      "OTT_LRSinkhorn_rank16":"#a1a653",
      "OTT_LRSinkhorn_rank32":"#a56295"}
    for method,color in palette.items():
        selected=[r for r in rows if r["method"]==method and r["feasible"] and
                  r["gap_pct"] is not None]
        # Average over the two dates at exactly the same requested size.
        xs=[];ys=[];ts=[]
        for size in SIZES:
            rr=[r for r in selected if r["limit"]==(size if size else "FULL")]
            if len(rr)==len(DATES_SELECTED):
                xs.append(float(np.mean([r["source_nodes"]*r["target_nodes"] for r in rr])))
                ys.append(float(np.mean([r["gap_pct"] for r in rr])))
                ts.append(float(np.mean([r["wall_s"] for r in rr])))
        if xs:
            axes[0].plot(xs,ys,marker="o",color=color,label=method)
            axes[1].plot(xs,ts,marker="o",color=color,label=method)
    axes[0].set_ylabel("Pure geographic cost gap vs EXACT full flow (%)")
    axes[1].set_ylabel("Wall-clock seconds (includes JAX compilation for low rank)")
    for ax in axes:
        ax.set_xlabel("Source × target candidate edges (n × m)")
        ax.set_xscale("log")
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    fig.suptitle("Citi Bike REAL stock: 2 dates, same margins and haversine cost | LR true OTT, multiscale-inspired adapted")
    fig.savefig(out/"CITY_OT_COST_GAP_RUNTIME_SCALING.png",dpi=185)
    plt.close(fig)
    report=["# Citi Bike：Low-Rank Sinkhorn 与粗到细稀疏 OT 规模对比",
       "",
       "**所有数字均来自真实历史库存，但目标库存“车站半满”是实验假设，不是运营方的真实调度需求。**",
       "源数据为CityBikes 2026-06 真实库存，源文件SHA已在脚本与工作流冻结。",
       "成本统一为实际站点地理球面距离（km）乘以运输辆数，不改变为平方欧氏距离。",
       "对比两个预设六月日期（06-05、06-26）、三组规模（前150供给/需求站、前350供给/需求站、全市非零站点）。这些日期在先前分析中已使用，不能作为新的盲测。",
       "",
       "## 实现忠实性声明",
       "- Low-Rank Sinkhorn：直接调用 **OTT-JAX 0.6.0** 的 LRSinkhorn，使用自定义原始距离成本矩阵，rank=8、16和32。这是官方库对Scetbon–Cuturi–Peyré低秩算法的实现；非负低秩因子不是HiWA组级P/Q。",
       "- **粗到细稀疏网络流：自编适配版，不是Gerber–Maggioni 2017或Schmitzer C++ MultiScaleOT原版复现。** 先对供给/需求建立空间簇，粗级求整数最小费用流，再构造细级的局部稀疏运输图；必要时自适应扩大邻接集合，最终求精确整数网络流。",
       "- 由于当前适配版先明确计算n×m成本矩阵，再为稀疏图构建候选边，它**不能宣称O(n)空间**，只可以对比实际稀疏网络流求解时间和边数；若要复现原版MultiscaleOT，须单独接入并验证原作者源码与参数。",
       "- Hard/Soft、Flat Sinkhorn、精确mincost流复用本项目上一轮求解器；Hard/Soft时间现计入地理KMeans分组拟合。",
       "- 低秩解作为连续运输，可能不收敛或质量边缘不满足严格物理容差；这些失败保留、不进入有效成绩曲线。",
       "- 所有wall时间只计算求解器调用/局部构图和必要JAX编译，不含数据ZIP下载与读取Parquet，跨框架运行时间仍需更多重复预热后比较。",
       "",
       "## 数值结果",
       "",
       "| 日期 | 每域选取最大站点数 | 实际源×目标 | 方法 | 可行/收敛 | 纯运输成本辆·km | 对精确最优额外成本% | 求解秒 |",
       "|---|---:|---|---|---|---:|---:|---:|"]
    for row in rows:
        try:
            lim=int(row["limit"])
        except (ValueError,TypeError):lim="全市"
        fmt=lambda x:f"{float(x):.3f}" if x is not None else "未得到"
        report.append(f"| {row['date'][:10]} | {lim} | {row['source_nodes']}×{row['target_nodes']} | {row['method']} | {row['feasible']} / {row['converged']} | {fmt(row['cost_bike_km'])} | {fmt(row['gap_pct'])} | {fmt(row['wall_s'])} |")
    report += ["","## 后续",
      "1. 若低秩方法未在公平数值容差下收敛，须调节OTT的收敛阈值、迭代次数并冻结新协议后再做新日期验证，不能直接删掉失败方法。",
      "2. 若低秩、分层的成本与速度不能竞争应如实承认；自编多尺度先计算完整n×m成本，稀疏运输弧不等于稀疏成本矩阵。",
      "3. 原版Gerber–Maggioni/Schmitzer多尺度求解器未运行，**必须与此适配版分开标识**。",
      "4. 尚未接入SA/DAD的物流适配版；它们原本用于几何空间对齐，不应冒充独立车辆运输算法。",
      "",
      "[规模曲线](CITY_OT_COST_GAP_RUNTIME_SCALING.png)",
      "[原始逐案例机器可读CSV](REAL_CITY_OT_LOW_RANK_MULTISCALE_SCALING.csv)",
      "[完整数值求解审计JSON](REAL_CITY_OT_LOW_RANK_MULTISCALE_SCALING.json)",
      ""]
    (out/"CITIBIKE_REAL_LOW_RANK_MULTISCALE_REPORT_ZH.md").write_text("\n".join(report),encoding="utf8")
    (out/"REAL_CITY_OT_LOW_RANK_MULTISCALE_SCALING.json").write_text(
        json.dumps(data,indent=2,ensure_ascii=False)+"\n")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--parquet",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    inv.SNAPSHOTS=list(DATES_SELECTED)
    data,meta=inv.getdata(args.parquet)
    assert meta["total_parquet_rows_read"]==12258719
    results={"study":"true OTT lowrank geodesic OT + adapted coarse-to-fine multiscale-inspired sparse mincost",
      "source_sha256":"ec50b1797c08b11bf79593aaa588a54a35d0effb4c1e00add6e7dd84ba394576",
      "case_dates":list(DATES_SELECTED),"sizes":[150,350,"FULL"],
      "lowrank_ranks":list(LOW_RANKS),"epsilon_km":LOCKED_EPSILON,
      "note":"CityBikes true actual historical stock / ASSUMED 50% station target; no operator-demand claims",
      "paper_reproduction_status":{"lowrank":"OTT-JAX 0.6.0 original solver, arbitrary cost matrix",
        "multiscale":"ADAPTED hierarchical sparse mincost flow, NOT Gerber-Maggioni original code"},
      "cases":[]}
    for date,raw in zip(DATES_SELECTED,data):
        for size in SIZES:
            start=time.perf_counter()
            try:
                row=run_case(raw,date,size)
            except Exception as exc:
                row={"date":date,"limit_each_domain":size if size else "FULL",
                     "failure":repr(exc),"traceback":traceback.format_exc()[-5000:]}
            row["elapsed_total_s"]=time.perf_counter()-start
            results["cases"].append(row)
            (args.output/"INCREMENTAL_SCALE_RESULTS.json").write_text(
                json.dumps(results,indent=2,ensure_ascii=False)+"\n")
            print("SCALE_CASE_FINISHED",date,size,"failure",row.get("failure"),
                  "duration",round(row["elapsed_total_s"],2),flush=True)
    if all("failure" not in row for row in results["cases"]):
        write_results(args.output,results)
        print("ALL_REAL_CITY_SCALE_BENCHMARK_COMPLETE",flush=True)
    else:
        print("SOME_CASES_FAILED_RECORD_NOT_HIDDEN",flush=True)



# ADDITIONAL CONTROLLED STUDY: same fixed kNN geographical mask, before/after
# for different OT models. No regularization/parameter tuning on results.
from scipy.special import logsumexp
from scipy.optimize import linprog
import warnings

COMMON_K=4
FRACTION=.35
DATES_SELECTED=("2026-06-05 13:00:00","2026-06-26 13:00:00")
SIZES=(150,350)

def make_mask(C):
    n,m=C.shape
    q=max(2,int(math.ceil(FRACTION*min(n,m))))
    mask=np.zeros((n,m),dtype=bool)
    idx=np.arange(n)[:,None]
    mask[idx,np.argpartition(C,q-1,axis=1)[:,:q]]=True
    cols=np.arange(m)[None,:]
    mask[np.argpartition(C,q-1,axis=0)[:q,:],cols]=True
    return mask,q

def masked_entropic(a,b,C,mask,eps=.25,maxiter=2500,tol=5e-8):
    start=time.perf_counter()
    if not mask.any(axis=0).all() or not mask.any(axis=1).all():
        return None,{"status":"isolated_station","elapsed_s":time.perf_counter()-start}
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    a=a/a.sum();b=b/b.sum()
    L=np.where(mask,-(C-float(C[mask].min()))/eps,-np.inf)
    f=np.zeros(len(a));g=np.zeros(len(b));err=float("inf")
    for it in range(maxiter):
        f=np.log(a)-logsumexp(L+g[None,:],axis=1)
        g=np.log(b)-logsumexp(L+f[:,None],axis=0)
        if not np.isfinite(f).all() or not np.isfinite(g).all():break
        if (it+1)%25==0:
            with np.errstate(under="ignore"):
                Q=np.exp(L+f[:,None]+g[None,:])
            err=float(max(np.max(abs(Q.sum(0)-b)),np.max(abs(Q.sum(1)-a))))
            if err<tol:
                return Q,{"status":"valid","elapsed_s":time.perf_counter()-start,
                           "max_prob_marginal_error":err,"iterations":it+1}
    return None,{"status":"not_converged","elapsed_s":time.perf_counter()-start,
                 "max_prob_marginal_error":err}

def masked_hierarchical(a,b,C,mask,A,B):
    start=time.perf_counter()
    n,m=C.shape;K=A.shape[1]
    ga=a[:,None]*A; gb=b[:,None]*B
    alpha=ga.sum(0);beta=gb.sum(0)
    if min(alpha.min(),beta.min())<=0:
        return {"status":"empty_group","cost":None,"seconds":time.perf_counter()-start}
    cc=np.zeros((K,K));good=np.zeros((K,K),bool);qs={}
    failures={}
    for k in range(K):
        I=np.flatnonzero(ga[:,k]>1e-12)
        for l in range(K):
            J=np.flatnonzero(gb[:,l]>1e-12)
            submask=mask[np.ix_(I,J)]
            if not submask.any(0).all() or not submask.any(1).all():
                failures[f"{k},{l}"]="at least one mandatory group station isolated"
                continue
            q,d=masked_entropic(ga[I,k],gb[J,l],C[np.ix_(I,J)],submask)
            if q is None:
                failures[f"{k},{l}"]=d["status"]
                continue
            good[k,l]=True
            cc[k,l]=np.sum(q*C[np.ix_(I,J)])
            qs[k,l]=(I,J,q)
    E=lil_matrix((2*K,K*K))
    for k in range(K):
        for l in range(K):
            E[k,k*K+l]=1; E[K+l,k*K+l]=1
    res=linprog(cc.ravel(),A_eq=E.tocsr(),b_eq=np.r_[alpha,beta],
       bounds=[(0,None) if good[k,l] else (0,0) for k in range(K) for l in range(K)],
       method="highs")
    out={"valid_group_pairs":int(good.sum()),"total_group_pairs":K*K,
         "conditional_failures":failures,
         "seconds":time.perf_counter()-start}
    if not res.success:
        return {**out,"status":"P_infeasible_on_common_mask","cost":None,
                "LP_message":res.message}
    P=res.x.reshape(K,K);gamma=np.zeros_like(C)
    for (k,l),(I,J,q) in qs.items():
        gamma[np.ix_(I,J)]+=P[k,l]*q
    error=float(max(np.max(abs(gamma.sum(0)-b)),np.max(abs(gamma.sum(1)-a))))
    if error>=.04:
        return {**out,"status":"marginal_not_conserved","cost":None,
                "marginal_error_bikes":error}
    assert float(gamma[~mask].sum())<1e-7
    return {**out,"status":"valid","cost":float(np.sum(gamma*C)),
            "seconds":time.perf_counter()-start,
            "marginal_error_bikes":error}

def main_sparse():
    p=argparse.ArgumentParser()
    p.add_argument("--parquet",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    ar=p.parse_args()
    ar.output.mkdir(parents=True,exist_ok=True)
    inv.SNAPSHOTS=list(DATES_SELECTED)
    obs,meta=inv.getdata(ar.parquet)
    assert meta["total_parquet_rows_read"]==12258719
    cases=[];rows=[]
    for date,raw in zip(DATES_SELECTED,obs):
      for cap in SIZES:
        d=stage_case(raw,cap);a,b,C=d["a"],d["b"],d["C"]
        t=time.perf_counter();mask,k=make_mask(C);tmask=time.perf_counter()-t
        n,m=C.shape;edges=set((int(i),int(j)) for i,j in zip(*np.nonzero(mask)))
        t=time.perf_counter();exact,_=exact_transport_cost_integer(a,b,C,return_edges=False);texact=time.perf_counter()-t
        exactval=float(exact["cost_integer_km"])
        scost,ssec,sstatus=solve_sparse_cost(a,b,C,edges)
        # Numerically feasible low-rank cannot impose the exact zero support
        # under this same library solver. Report N/A rather than a made up result.
        start=time.perf_counter()
        flat,fmeta=sinkhorn_with_audit(a/a.sum(),b/b.sum(),C,.25,maxiter=2400)
        tflat=time.perf_counter()-start
        q,qmeta=masked_entropic(a,b,C,mask)
        clusterstart=time.perf_counter()
        sq,top2,H,tau=geo_groups(d["coord_all"],COMMON_K)
        S=softly_assigned(sq,top2,COMMON_K,tau)
        tcluster=time.perf_counter()-clusterstart
        methods={
          "Exact":{"before":{"cost":exactval,"seconds":texact,"status":"valid"},
                   "after":{"cost":scost,"seconds":tmask+ssec,
                            "status":"valid" if scost is not None else sstatus}},
          "Flat Sinkhorn":{
             "before":{"cost":float((flat*C).sum()*a.sum()) if flat is not None else None,
                       "seconds":tflat,"status":"valid" if flat is not None else "failed"},
             "after":{"cost":float((q*C).sum()*a.sum()) if q is not None else None,
                      "seconds":tmask+qmeta["elapsed_s"],"status":qmeta["status"],
                      "details":qmeta}}}
        for name,W in [("Hard P/Q",H),("Soft P/Q",S)]:
            t=time.perf_counter()
            _,result=conditional_Q_pairwise(a,b,C,W[d["src_indices"]],W[d["tgt_indices"]],
                                             .25,save_plan=False)
            tbase=time.perf_counter()-t
            new=masked_hierarchical(a,b,C,mask,W[d["src_indices"]],W[d["tgt_indices"]])
            methods[name]={"before":{"cost":result.get("cost_bike_km"),"status":
                           "valid" if result.get("converged") else result.get("reason"),
                           "seconds":tbase+tcluster},
                           "after":{"cost":new.get("cost"),"seconds":new["seconds"]+tcluster+tmask,
                                    "status":new["status"],"audit":new}}
        for name,pair in methods.items():
            pre=pair["before"];post=pair["after"]
            rows.append({"date":date[:10],"limit":cap,"nodes":f"{n}x{m}",
                "method":name,"retained_pct":100*mask.mean(),
                "pre_cost":pre.get("cost"),"post_cost":post.get("cost"),
                "cost_change_pct":100*(post["cost"]/pre["cost"]-1)
                    if pre.get("cost") and post.get("cost") else None,
                "pre_s":pre.get("seconds"),"post_s":post.get("seconds"),
                "post_status":post.get("status")})
            print("PAIRED_SUPPORT_RESULT",date,cap,name,"ratio",round(mask.mean(),4),
                  "full",pre.get("cost"),"sparse",post.get("cost"),
                  "status",post.get("status"),flush=True)
        cases.append({"date":date,"limit_per_domain":cap,"n_source":n,"n_target":m,
                      "mass_bikes":int(a.sum()),"mask_fraction":float(mask.mean()),
                      "mask_construct_s":tmask,"knn":k,"methods":methods})
        (ar.output/"INCREMENTAL_COMMON_SUPPORT.json").write_text(json.dumps(cases,indent=2,ensure_ascii=False))
    with (ar.output/"COMMON_SUPPORT_BEFORE_AFTER.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (ar.output/"COMMON_SUPPORT_BEFORE_AFTER.json").write_text(json.dumps({
       "status":"observational exploratory comparison, reused June dates",
       "mask":"same symmetric 35%-nearest neighbour union for every solver",
       "mask_independent_of_optimal_plan":True,"group_K":COMMON_K,
       "epsilon_km":.25,"cases":cases},indent=2,ensure_ascii=False))
    notes=["# 统一空间稀疏化：运输算法前后对比",
         "",
         "**研究问题**：将同一距离筛选的候选运输边作为公共前置操作，是否能够加速 Exact、Flat Sinkhorn、Hard P/Q、Soft P/Q？",
         "",
         "## 方法与限制",
         "",
         "- 真实数据：CityBikes 2026-06-05 与 2026-06-26 的库存快照，半满目标为人为策略。",
         "- 每域最多150/350站点，固定源/目标车辆边缘；ε=0.25 km、K=4。",
         "- 候选路线：每个供给站取最近的35%目标站，且每个需求站取最近35%源站，取并集；不使用最优解信息生成边。",
         "- 前后变化仅为**禁止mask之外的路线**；没有额外最小费用流投影偷换Hard/Soft求解器。",
         "- Exact的稀疏化为整数最小费用流；Sinkhorn使用零核屏蔽；Hard/Soft对每个条件Q使用同一屏蔽，并将不可行组对在P中禁止。可能不可行是结构上的真实结果。",
         "- OTT Low-Rank Sinkhorn的现成低秩因子一般给出稠密耦合，无法简单直接把同一支持约束插入求解器；此轮不伪造对照。",
         "- 计算耗时计入同一mask构建时间和聚类时间，仍有CPU数值波动。",
         "",
         "## 实际数据",
         "",
         "| 日期 | 规模 | 模型 | 保留候选边 | 原成本（辆·km） | 统一稀疏化后成本（辆·km） | 成本变化% | 原计算秒 | 稀疏后计算秒 | 处理状态 |",
         "|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for row in rows:
        num=lambda x,dig=3: "—" if x is None else f"{x:.{dig}f}"
        notes.append(f"| {row['date']} | {row['nodes']} | {row['method']} | {num(row['retained_pct'],1)}% | {num(row['pre_cost'])} | {num(row['post_cost'])} | {num(row['cost_change_pct'],3)} | {num(row['pre_s'],4)} | {num(row['post_s'],4)} | {row['post_status']} |")
    notes.extend(["",
       "## 解释",
       "",
       "严格删除运输候选边不能降低Exact在原完整可行域上的最小成本；若运输精度不变是因为保留了足够多的关键边。",
       "如果同一mask使Flat或P/Q不可行，不能事后补边只给某一个模型：那样失去公平的共同比较基础。",
       "对于P/Q，即使稀疏平坦运输满足完整站点供需，每个条件Q的独立组边缘要求仍可能令模型不可行。",
       "本轮只有两个早已探索过的六月日期，属于机制性预实验，不能证明一般速度收益或外部泛化。",
       "",
       "[完整审计JSON](COMMON_SUPPORT_BEFORE_AFTER.json)；[逐案例CSV](COMMON_SUPPORT_BEFORE_AFTER.csv)。",""])
    (ar.output/"COMMON_SUPPORT_BEFORE_AFTER_REPORT_ZH.md").write_text("\n".join(notes),encoding="utf8")
    print("COMMON_SUPPORT_FINISHED",len(rows),flush=True)

if __name__=="__main__": main_sparse()
