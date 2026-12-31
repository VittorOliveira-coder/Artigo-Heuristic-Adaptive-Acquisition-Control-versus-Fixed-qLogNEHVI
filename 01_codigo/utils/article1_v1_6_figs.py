import sys, json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D, A, OLD, OUT = sys.argv[1:5]
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":300,"savefig.bbox":"tight"})
CF, CA = "#3b4a6b", "#c8961e"; LAB={"baseline":"Fixed qLogNEHVI","agent":"Adaptive control"}; COL={"baseline":CF,"agent":CA}
H=pd.read_csv(f"{A}/hv_fixed_reference_histories.csv"); M=pd.read_csv(f"{A}/metrics_by_seed.csv"); hv0=json.load(open(f"{A}/inference.json"))["hv_doe"]
# fig 1
fig,ax=plt.subplots(figsize=(6.4,3.8))
for st in ("baseline","agent"):
    h=H[H.strategy==st].pivot(index="evaluations",columns="seed",values="hv"); h.loc[50]=hv0; h=h.sort_index()
    m,s=h.mean(1),h.std(1); ax.plot(h.index,m,color=COL[st],lw=2,label=LAB[st]); ax.fill_between(h.index,m-s,m+s,color=COL[st],alpha=.18,lw=0)
ax.set_xlabel("Cumulative evaluations"); ax.set_ylabel(r"$\mathrm{HV}_{r^\star}$"); ax.legend(frameon=False,loc="lower right"); fig.savefig(f"{OUT}/fig_v16_01_fixed_reference_hv.png"); plt.close()
# fig 2
P=M.pivot(index="seed",columns="strategy",values="auc")
fig,ax=plt.subplots(figsize=(5.2,3.8))
for s,r in P.iterrows():
    c=CA if r.agent>r.baseline else CF
    ax.plot([0,1],[r.baseline,r.agent],"-o",color=c,lw=1.3,ms=4); ax.text(1.04,r.agent,str(s),va="center",fontsize=8)
ax.set_xticks([0,1]); ax.set_xticklabels([LAB["baseline"],LAB["agent"]]); ax.set_xlim(-.2,1.25); ax.set_ylabel("AUC-HV (fixed reference)")
fig.savefig(f"{OUT}/fig_v16_02_paired_auc_hv.png"); plt.close()
# fig 3 direction
dg=pd.read_csv(f"{A}/search_diagnostics.csv")
fig,ax=plt.subplots(1,2,figsize=(10,3.8),gridspec_kw={"width_ratios":[1.5,1]})
lab=[("F" if r.strategy=="baseline" else "A")+str(r.seed) for r in dg.itertuples()]; x=np.arange(len(dg))
ax[0].bar(x-.2,dg.new_in_min_front,.4,color="#2f7d5b",label="Minimization ND"); ax[0].bar(x+.2,dg.new_in_max_front,.4,color="#b0b7c3",label="Maximization ND")
ax[0].set_xticks(x); ax[0].set_xticklabels(lab,rotation=90,fontsize=8); ax[0].set_ylabel("New designs (of 20)"); ax[0].legend(frameon=False,fontsize=8); ax[0].set_title("(a)",loc="left")
names=["WB$_4$","W","B$_4$C","UHMWPE","SiC","HDPE-BN-Gd"]; MT=[f"mat{i}" for i in range(1,7)]
doe=pd.read_csv(f"{D}/openmc_results_v1_6.csv")
E16=pd.concat([pd.read_csv(f"{D}/al_results_v1_6/{st}/seed_{s}/all_evaluations.csv") for st in ("baseline","agent") for s in range(44,52)])
E14=pd.concat([pd.read_csv(f"{OLD}/al_results/{st}/seed_{s}/all_evaluations.csv") for st in ("baseline","agent") for s in range(44,50)])
sh=lambda df:[100*(df[MT].to_numpy()==k).mean() for k in range(6)]
w=.27; xx=np.arange(6)
for i,(nm,dfx,c) in enumerate([("Initial designs",doe,"#d9dde3"),("v1.4 new designs (inverted)",E14,"#8a93a3"),("v1.6 new designs",E16,"#2f7d5b")]):
    ax[1].bar(xx+(i-1)*w,sh(dfx),w,color=c,label=nm)
ax[1].set_xticks(xx); ax[1].set_xticklabels(names,rotation=35,ha="right",fontsize=8); ax[1].set_ylabel("Share of layer assignments (%)"); ax[1].legend(frameon=False,fontsize=7.5); ax[1].set_title("(b)",loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_v16_03_search_direction.png"); plt.close()
print("v1.4 material shares", np.round(sh(E14),1), "v1.6", np.round(sh(E16),1), "doe", np.round(sh(doe),1))
# fig 4 precision
old=pd.read_csv(f"{OLD}/openmc_results_ready.csv")
fig,ax=plt.subplots(1,2,figsize=(9,3.6),sharey=False)
for j,c in enumerate(["radial","axial"]):
    data=[old[f"rel_error_{c}_pct"].to_numpy(), (100*doe[f"dose_{c}_std_mSv_s"]/doe[f"dose_{c}_mSv_s"]).to_numpy(), (100*E16[f"dose_{c}_std"]/E16[f"dose_{c}"]).to_numpy()]
    bp=ax[j].boxplot(data,widths=.5,showfliers=False,patch_artist=True)
    for b,cc in zip(bp["boxes"],["#8a93a3","#9fc5b3","#2f7d5b"]): b.set_facecolor(cc)
    for k,dd in enumerate(data): ax[j].scatter(np.full(len(dd),k+1)+np.random.default_rng(1).uniform(-.15,.15,len(dd)),dd,s=4,color="k",alpha=.35,zorder=3)
    ax[j].axhline(10,ls="--",color="r",lw=1); ax[j].set_yscale("log"); ax[j].set_xticks([1,2,3]); ax[j].set_xticklabels(["v1.4 initial\n(100/20, point)","v1.6 initial\n(180/100, unif.)","v1.6 campaign\n(320)"],fontsize=8)
    ax[j].set_ylabel(f"Relative standard error, {c} (%)"); ax[j].set_title("(a)" if j==0 else "(b)",loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_v16_04_tally_precision.png"); plt.close()
# fig 5 candidates
F=pd.read_csv(f"{A}/fv_v1_6.csv")
RC=["dose_radial","dose_axial","peso_kg","volume_m3"]
allv=pd.concat([doe.rename(columns={"dose_radial_mSv_s":"dose_radial","dose_axial_mSv_s":"dose_axial"})[RC],E16[RC]])
fig,ax=plt.subplots(figsize=(6.2,4.2))
ax.scatter(allv.dose_radial,allv.dose_axial,s=6,color="#c9ced6",label="All evaluated designs")
sc=ax.scatter(F.Drad,F.Dax,s=F.Mex/400,c=F.Vex,cmap="viridis",edgecolor="k",zorder=3)
for r in F.itertuples(): ax.annotate(r.FV,(r.Drad,r.Dax),xytext=(6,4),textcoords="offset points",fontsize=9)
ax.errorbar(F.Drad,F.Dax,xerr=F.Drad*F.Rrad/100,yerr=F.Dax*F.Rax/100,fmt="none",ecolor="k",lw=.8,zorder=2)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(r"$D_{\mathrm{rad}}$ (mSv cm$^3$ s$^{-1}$)"); ax.set_ylabel(r"$D_{\mathrm{ax}}$ (mSv cm$^3$ s$^{-1}$)")
cb=fig.colorbar(sc,ax=ax); cb.set_label(r"Exact volume (m$^3$)"); ax.legend(frameon=False,fontsize=8,loc="upper left")
fig.savefig(f"{OUT}/fig_v16_05_candidates.png"); plt.close()
# fig 6 DOE v1.4 vs v1.6
fig,ax=plt.subplots(1,2,figsize=(9,3.8))
for j,c in enumerate(["radial","axial"]):
    a=1000*old[f"dose_{c}_mSv_s"]; b=doe[f"dose_{c}_mSv_s"]
    ax[j].scatter(a,b,s=12,color="#3b4a6b"); lo=min(a.min(),b.min())/2; hi=max(a.max(),b.max())*2
    ax[j].plot([lo,hi],[lo,hi],"k--",lw=.8); ax[j].set_xscale("log"); ax[j].set_yscale("log")
    ax[j].set_xlabel(f"v1.4 initial data, {c} dose score (mSv cm$^3$ s$^{{-1}}$)"); ax[j].set_ylabel(f"v1.6 re-evaluation (mSv cm$^3$ s$^{{-1}}$)"); ax[j].set_title("(a)" if j==0 else "(b)",loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_v16_06_initial_data_v14_v16.png"); plt.close()
