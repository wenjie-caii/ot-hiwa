"""Auditable visualization of REAL CityBikes June 2026 full-point optimal
transport: Exact, KMeans Hard/Soft P/Q. All n*m matrix entries shown in
heatmaps; source→target Sankey uses EVERY station and curves covering
>=99.5% of total mass. Same hard-primary-group/longitude order for ALL
matrix panels, keeping signed comparisons meaningful. No synthetic flows.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm, Normalize, to_rgba
from matplotlib.collections import LineCollection
import preflight_actual_inventory_snapshots as inv
from validate_crossday_real_stock_hard_soft import proportionally_allocate
from run_first_real_stock_hierarchical_ot import dist_km,exact_transport_cost_integer
from sweep_real_stock_ot_epsilon_groups_softness import geo_groups,softly_assigned,conditional_Q_pairwise

CASES=[
("2026-06-20 13:00:00","soft_win",19941.533,17895.658,13858.982),
("2026-06-02 13:00:00","soft_loss",14020.948,15244.761,11161.585),
("2026-06-11 13:00:00","near_tie",18569.357,18919.436,15594.594)]
COLORS=["#366d93","#d18a43","#4c9a81","#9470a9"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,
 "savefig.facecolor":"white","figure.facecolor":"white",
 "axes.facecolor":"#fdfefe","axes.spines.top":False,"axes.spines.right":False})

def snapshot(raw):
    loc=[raw[k] for k in sorted(raw)]
    bikes=np.array([r["bikes"] for r in loc],int)
    slots=np.array([r["slots"] for r in loc],int)
    plus=np.maximum(bikes-slots//2,0);minus=np.maximum(slots//2-bikes,0)
    mass=min(int(plus.sum()),int(minus.sum()))
    full_a=proportionally_allocate(plus,mass)
    full_b=proportionally_allocate(minus,mass)
    I=np.flatnonzero(full_a);J=np.flatnonzero(full_b)
    lat=np.array([r["lat"] for r in loc])
    lon=np.array([r["lon"] for r in loc])
    xy=np.c_[((lon-lon.mean())*111.32*np.cos(np.deg2rad(lat.mean()))),
              ((lat-lat.mean())*111.32)]
    return dict(a=full_a[I],b=full_b[J],I=I,J=J,xy=xy,
      src=np.c_[lon[I],lat[I]],tgt=np.c_[lon[J],lat[J]],
      ids_src=np.array([loc[k]["nuid"] for k in I]),
      ids_tgt=np.array([loc[k]["nuid"] for k in J]),
      C=dist_km(lat[I],lon[I],lat[J],lon[J]),
      n_raw=len(loc),mass=mass)

def plans(d,record):
    exact,E=exact_transport_cost_integer(d["a"],d["b"],d["C"],return_edges=True)
    squared,top2,hard,tau=geo_groups(d["xy"],4)
    soft=softly_assigned(squared,top2,4,tau)
    z={"Exact":E.astype(np.float32),"ExactCost":exact["cost_integer_km"]}
    for name,A in (("Hard",hard),("Soft",soft)):
        G,meta=conditional_Q_pairwise(
          d["a"],d["b"],d["C"],A[d["I"]],A[d["J"]],.25,save_plan=True)
        assert meta["converged"],(name,meta)
        assert np.max(abs(G.sum(1)-d["a"]))<.01
        assert np.max(abs(G.sum(0)-d["b"]))<.01
        z[name]={"Gamma":G.astype(np.float32),
                 "P":np.array(meta["P"]),
                 "Cg":np.array(meta["expected_transport_cost_C_km"]),
                 "srcAssign":A[d["I"]],"tgtAssign":A[d["J"]],
                 "cost":meta["cost_bike_km"]}
    assert abs(z["ExactCost"]-record[4])<.02
    for name,expect in [("Hard",record[2]),("Soft",record[3])]:
        assert abs(z[name]["cost"]-expect)<.1, (name,z[name]["cost"],expect)
    return z

def sorting(A,xy):
    main=np.argmax(A,axis=1)
    order=np.lexsort((xy[:,1],xy[:,0],main))
    grp=main[order]
    bounds=np.flatnonzero(np.diff(grp)!=0)+1
    return order,bounds

def markbounds(ax,nb,mb):
    for x in nb:ax.axhline(x-.5,c="white",lw=.65)
    for x in mb:ax.axvline(x-.5,c="white",lw=.65)
    ax.set_xlabel("Demand stations: Hard primary group → longitude",fontsize=8)
    ax.set_ylabel("Supply stations: same order",fontsize=8)
    ax.tick_params(labelsize=7)

def fmap(ax,xy,weights,A,limits,title):
    group=np.argmax(A,axis=1)
    for k in range(4):
        use=(group==k)
        ax.scatter(xy[use,0],xy[use,1],s=2+1.75*np.sqrt(weights[use]),
          c=COLORS[k],alpha=.72,lw=0,rasterized=True)
    ambiguous=1-A.max(axis=1)>.2
    ax.scatter(xy[ambiguous,0],xy[ambiguous,1],
       s=6+2*np.sqrt(weights[ambiguous]),facecolors="none",
       edgecolors="#213848",linewidths=.3,alpha=.55,rasterized=True)
    ax.set_xlim(*limits[0]);ax.set_ylim(*limits[1])
    ax.set_aspect(1/np.cos(np.deg2rad(xy[:,1].mean())))
    ax.set_xlabel("Longitude");ax.set_ylabel("Latitude")
    ax.tick_params(labelsize=7);ax.grid(alpha=.12);ax.set_title(title,fontsize=10)

def strip(ax,A,order,title):
    group=np.argmax(A[order],axis=1)
    v=np.array([to_rgba(COLORS[k]) for k in group])
    ax.imshow(v[::-1,None,:],extent=[0,.75,0,1],aspect="auto",
       interpolation="nearest")
    uncertainty=1-A[order].max(axis=1)
    overlay=np.zeros((len(order),1,4))
    overlay[:,:,0:3]=(.1,.2,.3)
    overlay[:,0,3]=np.clip(uncertainty[::-1]*2,0,1)
    ax.imshow(overlay,extent=[.79,1,0,1],aspect="auto",
             interpolation="nearest")
    for g in range(1,4):
        m=int(np.sum(group<g))
        if 0<m<len(group):ax.axhline(1-m/len(group),c="white",lw=1.1)
    ax.set_xlim(0,1);ax.set_ylim(0,1)
    ax.axis("off");ax.set_title(title,fontsize=9)

def flow(ax,G,src_order,tgt_order,A,title):
    mat=G[np.ix_(src_order,tgt_order)]
    yy,xx=np.nonzero(mat>1e-9)
    vals=mat[yy,xx].astype(float)
    if not len(vals):raise RuntimeError("no transport edges")
    bymass=np.argsort(vals)[::-1]
    count=int(np.searchsorted(np.cumsum(vals[bymass]),
              .995*mat.sum())+1)
    assert count<=len(vals)
    selection=bymass[:count];selection=selection[np.argsort(vals[selection])]
    i=yy[selection];j=xx[selection];v=vals[selection]
    t=np.linspace(0,1,12)
    s=3*t**2-2*t**3
    lines=np.empty((len(v),len(t),2),dtype=np.float32)
    lines[:,:,0]=t
    ys=1-(i+.5)/G.shape[0]
    yt=1-(j+.5)/G.shape[1]
    lines[:,:,1]=ys[:,None]*(1-s)[None,:]+yt[:,None]*s[None,:]
    group=np.argmax(A[src_order],axis=1)[i]
    cols=np.array([to_rgba(COLORS[k]) for k in group])
    scale=max(1,float(np.quantile(v,.995)))
    cols[:,3]=np.clip(.05+.36*np.sqrt(v/scale),.05,.65)
    thickness=.08+.98*np.sqrt(v/scale)
    ax.add_collection(LineCollection(lines,colors=cols,
        linewidths=thickness,rasterized=True))
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    cov=float(v.sum()/mat.sum())
    ax.set_title(title+f"\n{len(v):,} flows, {cov:.2%} of mass, ALL stations",fontsize=10)
    return {"shown_edges":len(v),"all_positive_edges":len(vals),
            "displayed_mass_fraction":cov}

def spatial_sankey(folder,tag,d,z):
    gs=plt.figure(figsize=(22,10),layout="constrained")
    grid=gs.add_gridspec(2,7,width_ratios=[3,.45,.47,8,.47,.45,3],
                         hspace=.24,wspace=.08)
    coords=np.vstack((d["src"],d["tgt"]))
    limits=((coords[:,0].min()-.018,coords[:,0].max()+.018),
            (coords[:,1].min()-.014,coords[:,1].max()+.014))
    audit={}
    for r,name in enumerate(("Hard","Soft")):
        m=z[name]
        si,_=sorting(m["srcAssign"],d["src"])
        tj,_=sorting(m["tgtAssign"],d["tgt"])
        fmap(gs.add_subplot(grid[r,0]),d["src"],d["a"],m["srcAssign"],
             limits,f"{name}: supply stations")
        fmap(gs.add_subplot(grid[r,6]),d["tgt"],d["b"],m["tgtAssign"],
             limits,f"{name}: demand stations")
        strip(gs.add_subplot(grid[r,2]),m["srcAssign"],si,"Source ordered")
        strip(gs.add_subplot(grid[r,4]),m["tgtAssign"],tj,"Target ordered")
        flowax=gs.add_subplot(grid[r,3])
        audit[name]=flow(flowax,m["Gamma"],si,tj,m["srcAssign"],
             f"{name} | cost {m['cost']:,.1f} bike-km")
        for col,label in [(1,"sort →"),(5,"→ map")]:
            ax=gs.add_subplot(grid[r,col])
            ax.text(.5,.5,label,ha="center",va="center",fontsize=10,
                    color="#536b7c",rotation=90 if col==1 else 0)
            ax.axis("off")
    gs.suptitle(f"{tag}: spatial sources → primary group/longitude order → ALL-point Sankey → targets\n"
       "Full station nodes; main curves cover at least 99.5% transported mass | group colors + secondary-membership rail",
        fontsize=14,fontweight="bold")
    gs.savefig(folder/(tag+"_01_SPATIAL_TO_POINT_SANKEY.png"),dpi=155,bbox_inches="tight")
    plt.close(gs)
    return audit

def group_heatmaps(folder,tag,z):
    H=z["Hard"];S=z["Soft"]
    fig,axes=plt.subplots(2,3,figsize=(12.8,7.5),layout="constrained")
    for rr,(a,b,title) in enumerate(((H["P"],S["P"],"Group mass P (bikes)"),
                                     (H["Cg"],S["Cg"],"Conditional C (km)"))):
        md=max(a.max(),b.max())
        diff=b-a;bound=max(abs(diff).max(),1e-6)
        for cc,(m,label) in enumerate(((a,"Hard"),(b,"Soft"),(diff,"Soft − Hard"))):
            ax=axes[rr,cc]
            img=ax.imshow(m,cmap="RdBu_r" if cc==2 else "YlGnBu",
              vmin=-bound if cc==2 else 0,vmax=bound if cc==2 else md,
              aspect="equal")
            ax.set_title(title+" | "+label)
            ax.set_xticks(range(4));ax.set_yticks(range(4))
            ax.set_xlabel("Target group");ax.set_ylabel("Source group")
            for i in range(4):
                for j in range(4):
                    ax.text(j,i, (f"{m[i,j]:+.0f}" if cc==2 else f"{m[i,j]:.1f}"),
                      ha="center",va="center",fontsize=7,
                      color="white" if cc!=2 and m[i,j]>md*.65 else "#283848")
            fig.colorbar(img,ax=ax,shrink=.71)
    fig.suptitle(tag+": group transport and conditional transport cost",fontsize=13,fontweight="bold")
    fig.savefig(folder/(tag+"_02_GROUP_P_C_HEATMAP.png"),dpi=175,bbox_inches="tight")
    plt.close(fig)

def full_coupling_heatmaps(folder,tag,d,z):
    so,bo=sorting(z["Hard"]["srcAssign"],d["src"])
    to,bt=sorting(z["Hard"]["tgtAssign"],d["tgt"])
    H=z["Hard"]["Gamma"];S=z["Soft"]["Gamma"];E=z["Exact"]
    fig,axes=plt.subplots(2,2,figsize=(16,12),layout="constrained")
    vmax=max(1.,np.percentile(np.r_[E.ravel(),H.ravel(),S.ravel()],99.93))
    content=[(E,"Exact: integer global optimum"),(H,"Hard P/Q: continuous"),
       (S,"Soft P/Q: continuous"),(S-H,"Soft − Hard: all station-pair changes")]
    for ax,(m,title) in zip(axes.flat,content):
        if "changes" in title:
            bb=max(.1,np.percentile(abs(m),99.9))
            norm=SymLogNorm(linthresh=.04,vmin=-bb,vmax=bb)
            cmap="RdBu_r"
        else:
            norm=Normalize(vmin=0,vmax=vmax)
            cmap="magma"
        im=ax.imshow(m[np.ix_(so,to)],aspect="auto",cmap=cmap,
                     norm=norm,interpolation="nearest",rasterized=True)
        markbounds(ax,bo,bt);ax.set_title(title)
        fig.colorbar(im,ax=ax,shrink=.74,label="Transported bikes")
    fig.suptitle(tag+": ALL point-level matrices | same ordering in every panel",
                 fontsize=14,fontweight="bold")
    fig.savefig(folder/(tag+"_03_FULL_POINT_COUPLING_HEATMAP.png"),
                dpi=160,bbox_inches="tight")
    plt.close(fig)

def error_heatmaps(folder,tag,d,z):
    so,bo=sorting(z["Hard"]["srcAssign"],d["src"])
    to,bt=sorting(z["Hard"]["tgtAssign"],d["tgt"])
    H=z["Hard"]["Gamma"].astype(float);S=z["Soft"]["Gamma"].astype(float)
    E=z["Exact"].astype(float)
    EH=abs(H-E);ES=abs(S-E);I=EH-ES
    v=max(1.,np.percentile(np.r_[EH.ravel(),ES.ravel()],99.93))
    w=max(.04,np.percentile(abs(I),99.93))
    fig,axes=plt.subplots(1,3,figsize=(21.4,7.7),layout="constrained")
    for ax,m,title,norm,cmap in zip(axes,[EH,ES,I],[
      "|Hard − Exact|","|Soft − Exact|","Improvement = error(H) − error(S)"],
      [Normalize(0,v),Normalize(0,v),
       SymLogNorm(linthresh=.04,vmin=-w,vmax=w)],
      ["magma","magma","RdBu"]):
        im=ax.imshow(m[np.ix_(so,to)],aspect="auto",cmap=cmap,
             norm=norm,interpolation="nearest",rasterized=True)
        markbounds(ax,bo,bt);ax.set_title(title,fontsize=11)
        fig.colorbar(im,ax=ax,shrink=.7,label="Difference of transport mass (bikes)")
    fig.suptitle(tag+": ALL point-level deviation from ONE Exact optimal plan\n"
        f"L1(H,Exact)={EH.sum():,.0f} bikes; L1(S,Exact)={ES.sum():,.0f} bikes"
        " | blue = Soft closer in final panel",
        fontsize=13,fontweight="bold")
    fig.savefig(folder/(tag+"_04_FULL_POINT_ERROR_IMPROVEMENT_HEATMAP.png"),
      dpi=155,bbox_inches="tight")
    plt.close(fig)
    return {"full_pair_count":int(E.size),"L1_hard_exact":float(EH.sum()),
      "L1_soft_exact":float(ES.sum()),
      "total_variation_hard":float(EH.sum()/(2*d["mass"])),
      "total_variation_soft":float(ES.sum()/(2*d["mass"]))}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--parquet",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    inv.SNAPSHOTS=[x[0] for x in CASES]
    stocks,metadata=inv.getdata(args.parquet)
    assert metadata["total_parquet_rows_read"]==12258719
    audit=[]
    md=["---","title: Citi Bike 软分组作用机制全点级可视化",
        "date: 2026-12-01","tags: [最优传输, 可视化, 软分组]",
        "---","# Soft/Hard 全站点传输可视化","",
        "实测CityBikes库存；半满库存目标是人工假设，不是实际调度。",
        "所有热力图包含完整n×m站点对。所有站点均出现在桑基图条带中，"
        "曲线仅显示累计99.5%以上运输质量的主要关系。",
        "所有矩阵比较保持同一Hard主组→经度→纬度排序；桑基图分别按自身主组排序。",
        "点对误差以一个Exact整数最优方案为参照，不代表观测的真实调度误差；"
        "Exact最优耦合可能不唯一。",""]
    for raw,case in zip(stocks,CASES):
        date,typ=case[:2]
        tag=date[5:10].replace("-","")+"_"+typ+"_K4"
        folder=args.out/tag;folder.mkdir(exist_ok=True)
        d=snapshot(raw);z=plans(d,case)
        print("COMPUTED_REAL_FULL_MATRICES",date,len(d["a"]),len(d["b"]),
              z["ExactCost"],z["Hard"]["cost"],z["Soft"]["cost"],flush=True)
        sankey=spatial_sankey(folder,tag,d,z)
        print("RENDERED_SANKEY",tag,sankey,flush=True)
        group_heatmaps(folder,tag,z)
        full_coupling_heatmaps(folder,tag,d,z)
        err=error_heatmaps(folder,tag,d,z)
        np.savez_compressed(folder/(tag+"_FULL_POINT_DATA.npz"),
           Gamma_exact=z["Exact"],Gamma_hard=z["Hard"]["Gamma"],
           Gamma_soft=z["Soft"]["Gamma"],distance_km=d["C"].astype(np.float32),
           a=d["a"],b=d["b"],src_xy=d["src"],tgt_xy=d["tgt"],
           src_station_ids=d["ids_src"],tgt_station_ids=d["ids_tgt"],
           Asrc_hard=z["Hard"]["srcAssign"],Atgt_hard=z["Hard"]["tgtAssign"],
           Asrc_soft=z["Soft"]["srcAssign"],Atgt_soft=z["Soft"]["tgtAssign"],
           P_hard=z["Hard"]["P"],P_soft=z["Soft"]["P"],
           C_hard=z["Hard"]["Cg"],C_soft=z["Soft"]["Cg"])
        record={"date":date,"scenario":typ,"tag":tag,
           "n_source":len(d["a"]),"n_target":len(d["b"]),
           "mass_bikes":int(d["mass"]),
           "exact_cost":float(z["ExactCost"]),
           "hard_cost":float(z["Hard"]["cost"]),
           "soft_cost":float(z["Soft"]["cost"]),
           "soft_gain_pct":float(100*(z["Hard"]["cost"]-z["Soft"]["cost"])/z["Hard"]["cost"]),
           "sankey":sankey,"errors":err}
        audit.append(record)
        md.extend([f"## {date[:10]}：{typ}","",
          f"站点数：{record['n_source']}源 × {record['n_target']}目标；Exact={record['exact_cost']:.2f}，Hard={record['hard_cost']:.2f}，Soft={record['soft_cost']:.2f} 辆·km。","",
          f"Soft 相对 Hard 成本改善：{record['soft_gain_pct']:+.2f}%。",""])
        for filename,label in [("_01_SPATIAL_TO_POINT_SANKEY.png","空间 → 排序 → 桑基"),
             ("_02_GROUP_P_C_HEATMAP.png","组级P与条件成本C"),
             ("_03_FULL_POINT_COUPLING_HEATMAP.png","完整点级Gamma"),
             ("_04_FULL_POINT_ERROR_IMPROVEMENT_HEATMAP.png","完整点级误差与改善")]:
            md.extend([f"![{label}]({tag}/{tag}{filename})",""])
        print("RENDERED_COMPLETE",tag,flush=True)
    (args.out/"VISUALIZATION_AUDIT.json").write_text(json.dumps({
       "raw_source":"CityBikes 2026-06 real station inventory",
       "assumed_target":"half station capacity",
       "strict_full_point_matrix":True,
       "sankey_main_mass_threshold":.995,
       "note":"Historical June already explored. Pointwise exact-coupling deviation not operator ground truth.",
       "records":audit},ensure_ascii=False,indent=2),encoding="utf8")
    (args.out/"OBSIDIAN_VISUALIZATION_REPORT.md").write_text("\n".join(md),encoding="utf8")
    print("ALL_FULL_POINT_VISUALS_FINISHED",len(audit),flush=True)

if __name__=="__main__":main()
