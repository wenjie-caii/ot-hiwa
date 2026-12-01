"""Reproduce actual NYC inventory SAME-DATE transport matrices for nine
methods and render coherent 48x48 mass-preserving grouped views. No
invented/illustrative transport plan. All nine panels use exactly the same
station marginals, KMeans-hard ordering, spatial bins and color scale.
Historical June data, scenario target half station capacity (assumed).
Coarse-only, lowrank and sparse OT appear in different numeric controls,
not passed off as same 10-date nine-way matrix benchmark.
"""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import preflight_actual_inventory_snapshots as inv
from validate_crossday_real_stock_hard_soft import DATES,proportionally_allocate
from run_first_real_stock_hierarchical_ot import dist_km,exact_transport_cost_integer
from sweep_real_stock_ot_epsilon_groups_softness import (
    conditional_Q_pairwise,sinkhorn_with_audit)
from benchmark_real_grouping_fcm_gmm_coarse_20261130 import group_candidates

CASE_IDS=[6,0,3] # June 20 Soft win / June 02 loss / June 11 near tie
K=4;EPS=.25
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,
 "savefig.facecolor":"white","figure.facecolor":"white",
 "axes.facecolor":"#fbfcfe","axes.spines.top":False,"axes.spines.right":False})

def scenario(raw):
    loc=[raw[key] for key in sorted(raw)]
    bikes=np.array([x["bikes"] for x in loc],int)
    slots=np.array([x["slots"] for x in loc],int)
    sup=np.maximum(bikes-slots//2,0)
    req=np.maximum(slots//2-bikes,0)
    M=min(int(sup.sum()),int(req.sum()))
    aa=proportionally_allocate(sup,M)
    bb=proportionally_allocate(req,M)
    I=np.flatnonzero(aa>0);J=np.flatnonzero(bb>0)
    lat=np.array([x["lat"] for x in loc])
    lon=np.array([x["lon"] for x in loc])
    coord=np.c_[lon,lat]
    xy=np.c_[(lon-lon.mean())*111.32*np.cos(np.deg2rad(lat.mean())),
             (lat-lat.mean())*111.32]
    return dict(a=aa[I],b=bb[J],I=I,J=J,M=M,xy=xy,
      src=coord[I],tgt=coord[J],
      cost=dist_km(lat[I],lon[I],lat[J],lon[J]))

def ordering(A,xy):
    grp=np.argmax(A,axis=1)
    idx=np.lexsort((xy[:,1],xy[:,0],grp))
    return idx,grp[idx]

def groupsplit(primary):
    result=np.zeros(len(primary),dtype=int)
    for g in range(4):
        ids=np.flatnonzero(primary==g)
        assert len(ids)>=12
        for j,subset in enumerate(np.array_split(ids,12)):
            result[subset]=12*g+j
    return result

def binning(G,so,to,si,tj):
    A=np.zeros((48,48),float)
    np.add.at(A,(si[:,None],tj[None,:]),G[np.ix_(so,to)])
    assert abs(A.sum()-G.sum())<.08
    return A

def compare_one(raw,index,expected,out):
    date=DATES[index][:10];data=scenario(raw)
    a,b,C=data["a"],data["b"],data["cost"]
    groups=group_candidates(data["xy"],4,index)
    assert int(a.sum())==int(b.sum())
    exact,e=exact_transport_cost_integer(a,b,C,return_edges=True)
    exactcost=float(exact["cost_integer_km"])
    q,md=sinkhorn_with_audit(a/a.sum(),b/b.sum(),C,EPS,maxiter=2200,tol=2.5e-9)
    assert q is not None,md
    methods={"Exact":e.astype(np.float32),
             "Flat Sinkhorn":(q*data["M"]).astype(np.float32)}
    costs={"Exact":exactcost,"Flat Sinkhorn":float(np.sum(q*C)*data["M"])}
    for family in ("KMeans","FCM","GMM"):
        for typ in ("Hard","Soft"):
            name=f"{family} {typ}"
            A=groups[family][typ]
            G,meta=conditional_Q_pairwise(a,b,C,A[data["I"]],A[data["J"]],EPS,save_plan=True)
            assert G is not None and meta["converged"],(date,name,meta)
            assert np.max(abs(G.sum(1)-a))<.01
            assert np.max(abs(G.sum(0)-b))<.01
            costs[name]=float(meta["cost_bike_km"])
            methods[name]=G.astype(np.float32)
    A=groups["Random"]["Hard"]
    G,meta=conditional_Q_pairwise(a,b,C,A[data["I"]],A[data["J"]],EPS,save_plan=True)
    assert G is not None and meta["converged"],(date,"Random Hard",meta)
    methods["Random Hard"]=G.astype(np.float32)
    costs["Random Hard"]=float(meta["cost_bike_km"])
    for name,expected_value in expected.items():
        assert abs(costs[name]-expected_value)<.2,(
           date,name,costs[name],expected_value)
    names=["Exact","Flat Sinkhorn","KMeans Hard","KMeans Soft",
           "FCM Hard","FCM Soft","GMM Hard","GMM Soft","Random Hard"]
    coords=data["src"];target=data["tgt"]
    kHard=groups["KMeans"]["Hard"]
    so,sg=ordering(kHard[data["I"]],coords)
    to,tg=ordering(kHard[data["J"]],target)
    si=groupsplit(sg);tj=groupsplit(tg)
    bins={name:binning(methods[name],so,to,si,tj) for name in names}
    # COMMON legend across all panels
    vals=np.concatenate([mat.ravel() for mat in bins.values()])
    vmax=max(10.,np.quantile(vals,.994))
    fig,axs=plt.subplots(3,3,figsize=(14.5,13.5),layout="constrained")
    for ax,name in zip(axs.flat,names):
        M=bins[name]
        im=ax.imshow(np.log1p(M),cmap="magma",vmin=0,
                     vmax=np.log1p(vmax),aspect="equal",interpolation="nearest")
        for x in (11.5,23.5,35.5):
            ax.axhline(x,lw=.7,c="white",alpha=.78)
            ax.axvline(x,lw=.7,c="white",alpha=.78)
        ax.set_xticks([5.5,17.5,29.5,41.5],["G1","G2","G3","G4"])
        ax.set_yticks([5.5,17.5,29.5,41.5],["G1","G2","G3","G4"])
        ax.set_xlabel("Target longitude bins")
        ax.set_ylabel("Source longitude bins")
        ax.set_title(f"{name} | cost {costs[name]:,.0f} bike-km",fontsize=11)
    fig.suptitle(
       f"REAL CITYBIKES {date} | SAME {len(a)} × {len(b)} stations | K=4\n"
       "Nine methods, common Hard-KMeans station order, each group split into 12 bins; all flow mass retained",
       fontsize=13,fontweight="bold")
    fig.colorbar(im,ax=axs,shrink=.55,label="log(1 + total bikes in visual tile)")
    path=out/f"{date}_K4_NINE_METHODS_AGGREGATED.png"
    fig.savefig(path,dpi=175,bbox_inches="tight")
    plt.close(fig)
    # Full-resolution: same station order and shared asinh-style contrast,
    # zero/missed edges naturally dark, no white masks, not a ground-truth error map.
    fig,axs=plt.subplots(3,3,figsize=(16.5,14.2),layout="constrained")
    limit=.9
    for ax,name in zip(axs.flat,names):
        G=methods[name][np.ix_(so,to)]
        im=ax.imshow(np.arcsinh(G/.20),vmin=0,
             vmax=np.arcsinh(limit/.20),aspect="auto",cmap="magma",
             interpolation="nearest",rasterized=True)
        for k in np.flatnonzero(np.diff(sg)!=0)+.5:ax.axhline(k,c="white",alpha=.55,lw=.45)
        for k in np.flatnonzero(np.diff(tg)!=0)+.5:ax.axvline(k,c="white",alpha=.55,lw=.45)
        ax.set_title(name,fontsize=11)
        ax.set_xlabel("Target station order");ax.set_ylabel("Source station order")
    fig.suptitle(f"{date} | FULL {len(a)} × {len(b)} station-pair matrices | same asinh contrast, all data",fontsize=13,fontweight="bold")
    fig.colorbar(im,ax=axs,shrink=.55,label="asinh(transport mass / 0.20)")
    fullpath=out/f"{date}_K4_NINE_METHODS_ALL_POINTS_APPENDIX.png"
    fig.savefig(fullpath,dpi=170,bbox_inches="tight")
    plt.close(fig)
    rec={"date":date,"K":K,"mass_bikes":int(data["M"]),
         "n_source":len(a),"n_target":len(b),"method_costs":costs}
    print("SAME_DATE_NINE_METHODS_OK",json.dumps(rec),flush=True)
    return rec

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--parquet",required=True,type=Path)
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--comparison-csv",required=True,type=Path)
    ar=ap.parse_args();ar.output.mkdir(parents=True,exist_ok=True)
    with ar.comparison_csv.open(encoding="utf8") as f:
        baseline=list(csv.DictReader(f))
    inv.SNAPSHOTS=[DATES[i] for i in CASE_IDS]
    observations,meta=inv.getdata(ar.parquet)
    assert meta["total_parquet_rows_read"]==12258719
    results=[]
    for raw,idx in zip(observations,CASE_IDS):
        date=DATES[idx][:10]
        records=[r for r in baseline if r["date"]==date and r["K"]=="4" and r["converged"]=="True"]
        expected={"Exact":float(records[0]["global_exact_bike_km"]),
                  "Flat Sinkhorn":float(records[0]["flat_sinkhorn_bike_km"])}
        for r in records:
            key=r["group_family"]+" "+r["membership"]
            if key in ("KMeans Hard","KMeans Soft","FCM Hard","FCM Soft","GMM Hard","GMM Soft","Random Hard"):
                expected[key]=float(r["cost_bike_km"])
        assert len(expected)==9
        results.append(compare_one(raw,idx,expected,ar.output))
    (ar.output/"NINE_MODEL_COMPARISON_AUDIT.json").write_text(json.dumps({
        "confirmed":"reproduced same-date actual stock and every established model cost",
        "dates_not_blind":True,
        "same_supply_and_demand_nodes_within_each_date":True,
        "same_kmeans_primary_group_order_all_models":True,
        "mass_preserved_all_visual_bins":True,"source":"CityBikes June 2026",
        "half_full_target":"ASSUMED not observed operator dispatch",
        "models":results},indent=2,ensure_ascii=False),encoding="utf8")
    text=["# CitiBike 九方法真实点级运输矩阵对比","","同一日期、同一源/目标站点、同一运输质量、同一球面地理成本；硬分组、软分组均使用K=4，条件正则ε=0.25km。","",
       "全部九方法热力图采用 **K-means Hard 主组→经度** 相同排序与 **48×48** 质量守恒聚合；每组划分为12个连续站点区间。",
       "散点、组间流图仅在K-means Hard/Soft机制图展示；FCM/GMM等分组并非相同地理簇，不要把参考排序解释成这些方法自身的组标签。","",
       "Low-Rank、Sparse OT没有在这一数据尺度和相同10天统一运行，放在独立规模比较中，不填伪造矩阵。",""]
    for r in results:
        date=r["date"]
        text+= [f"## {date}","",
            "| 方法 | 运输成本（辆·km） | 相比 Exact |","|---|---:|---:|"]
        for method,cost in r["method_costs"].items():
            text.append(f"| {method} | {cost:,.2f} | {100*(cost/r['method_costs']['Exact']-1):+.2f}% |")
        text+=["",f"![Nine methods aggregated]({date}_K4_NINE_METHODS_AGGREGATED.png)","",
          f"![Nine methods full stations]({date}_K4_NINE_METHODS_ALL_POINTS_APPENDIX.png)",""]
    (ar.output/"NINE_METHODS_COMPARISON_REPORT_ZH.md").write_text("\n".join(text),encoding="utf8")
    print("NINE_METHOD_COMPARISON_ALL_FINISHED",flush=True)
if __name__=="__main__":main()
