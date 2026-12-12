import json, sys, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=json.load(open(sys.argv[1] if len(sys.argv)>1 else 'results_realdata/realdata_results.json'))
BLUE="#2a78d6"; ORANGE="#eb6834"; INK="#333333"; MUTED="#777777"
plt.rcParams.update({"font.size":9,"axes.edgecolor":MUTED,"axes.labelcolor":INK,"xtick.color":MUTED,"ytick.color":MUTED,"axes.spines.top":False,"axes.spines.right":False})
fig,axes=plt.subplots(1,3,figsize=(10.5,3.3))
ORDER=[k for k in R if k.startswith("NCCTG")]+[k for k in R if k.startswith("VA")]+[k for k in R if k.startswith("GBSG2")]
ORDER+=[k for k in R if k not in ORDER]                     # NCCTG first, as in the paper
for ax,(name,rec) in zip(axes,[(k,R[k]) for k in ORDER]):
    cv=rec["band"]; p=np.array([c["p"] for c in cv["curve"]]); dh=np.array([c["dhat"] for c in cv["curve"]])
    lo_id,hi_id=-rec["tmax"][1],rec["tmax"][0]          # identifiable range [-max T2, max T1]
    raw_pw=np.array([c["pw"] for c in cv["curve"]],float); raw_bd=np.array([c["band"] for c in cv["curve"]],float)
    clip=lambda v: np.clip(v,lo_id,hi_id)
    pw=clip(raw_pw); bd=clip(raw_bd); na=np.array([c["na"] for c in cv["curve"]])
    # limits not determined within follow-up: drawn at the identifiable limit and marked by arrows
    for arr,col in ((raw_bd,BLUE),(raw_pw,"#1b4f8f")):
        up=~(arr[:,1]<hi_id); dn=~(arr[:,0]>lo_id)
        if up.any(): ax.plot(p[up],np.full(up.sum(),hi_id),ls="none",marker="^",ms=4,color=col,zorder=5)
        if dn.any(): ax.plot(p[dn],np.full(dn.sum(),lo_id),ls="none",marker="v",ms=4,color=col,zorder=5)
    ax.fill_between(p,bd[:,0],bd[:,1],color=BLUE,alpha=0.13,lw=0,label="95% simultaneous band (PROEL)")
    ax.fill_between(p,pw[:,0],pw[:,1],color=BLUE,alpha=0.30,lw=0,label="95% pointwise CI (PROEL)")
    ax.plot(p,na[:,0],color=ORANGE,lw=1.4,ls="--",label="95% pointwise NA"); ax.plot(p,na[:,1],color=ORANGE,lw=1.4,ls="--")
    ax.plot(p,dh,color=INK,lw=2,label=r"$\hat\Delta(p)$")
    ax.axhline(0,color=MUTED,lw=0.8)
    lo=min(np.nanmin(pw[:,0]),np.nanmin(na[:,0])); hi=np.nanmax(pw[:,1])
    span=hi-lo; ax.set_ylim(lo-0.6*span, hi+0.6*span)
    ax.set_title(name,fontsize=9,color=INK); ax.set_xlabel("quantile level p"); 
    ax.grid(axis="y",color="#e6e6e6",lw=0.6)
axes[0].set_ylabel(r"$\Delta(p)=Q_1(p)-Q_2(p)$ (days)")
h,l=axes[0].get_legend_handles_labels()
h.append(plt.Line2D([],[],ls="none",marker="^",ms=5,color=BLUE)); l.append("limit not determined within follow-up")
fig.legend(h,l,loc="lower center",ncol=5,frameon=False,fontsize=8)
fig.tight_layout(rect=(0,0.08,1,1)); od=os.path.dirname(sys.argv[1]) if len(sys.argv)>1 else "results_realdata"; fig.savefig(os.path.join(od,"fig_realdata.png"),dpi=200); fig.savefig(os.path.join(od,"fig_realdata.pdf"))
