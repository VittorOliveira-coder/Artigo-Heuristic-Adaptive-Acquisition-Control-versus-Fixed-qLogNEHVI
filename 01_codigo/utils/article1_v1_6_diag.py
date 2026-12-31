import sys, json, numpy as np, pandas as pd
D=sys.argv[1]; SEEDS=range(44,52); STR=("baseline","agent")
REF=np.array([1e9,1e9,3e5,35.0]); IC=["dose_radial_mSv_s","dose_axial_mSv_s","peso_kg","volume_m3"]; RC=["dose_radial","dose_axial","peso_kg","volume_m3"]
T=[f"x{i}" for i in range(1,7)]; MT=[f"mat{i}" for i in range(1,7)]
def ndmask(v):
    dom=(v[:,None,:]<=v[None,:,:]).all(2); sb=(v[:,None,:]<v[None,:,:]).any(2); return ~(dom&sb).any(0)
doe=pd.read_csv(f"{D}/openmc_results_v1_6.csv"); I=doe[IC].to_numpy(float)
rows=[]; allnew=[]
for s in SEEDS:
    for st in STR:
        e=pd.read_csv(f"{D}/al_results_v1_6/{st}/seed_{s}/all_evaluations.csv").sort_values("iteration"); allnew.append(e)
        V=np.vstack((I,e[RC].to_numpy(float))); mn=ndmask(V)[50:]; mx=ndmask(-V)[50:]
        out=(e[RC].to_numpy(float)>REF).any(1)
        nfire=len(pd.read_csv(f"{D}/al_results_v1_6/agent/seed_{s}/agent_actions.csv")) if st=="agent" else None
        rows.append(dict(strategy=st,seed=s,new_in_min_front=int(mn.sum()),new_in_max_front=int(mx.sum()),out_of_box=int(out.sum()),
                         thick_at_upper_pct=float(100*(e[T]>=3.0-1e-9).to_numpy().mean()),thick_at_lower_pct=float(100*(e[T]<=1.0+1e-9).to_numpy().mean()),
                         controller_firings=nfire))
R=pd.DataFrame(rows); E=pd.concat(allnew)
print(R.to_string(index=False))
print(R.groupby("strategy")[["new_in_min_front","new_in_max_front","out_of_box","thick_at_upper_pct","thick_at_lower_pct"]].agg(["mean","sum"]).to_string())
print("controller firings per seed:", R.loc[R.strategy=="agent","controller_firings"].tolist())
print("\nmedians DOE vs new (by strategy):")
med=pd.DataFrame({"DOE":doe[IC].median().values}, index=RC)
for st in STR: med[st]=E[E.strategy==st][RC].median().values
print(med.to_string())
print("\nmaterial usage % (new designs) vs DOE:")
names=["WB4","W","B4C","UHMWPE","SiC","HDPE-BN-Gd"]
mu=pd.DataFrame(index=names)
mu["DOE"]=[100*(doe[MT].to_numpy()==k).mean() for k in range(6)]
for st in STR: mu[st]=[100*(E[E.strategy==st][MT].to_numpy()==k).mean() for k in range(6)]
print(mu.round(1).to_string())
# pooled min front over all 50+320 designs, and how many from each source
A=pd.concat([doe.rename(columns=dict(zip(IC,RC))).assign(src="DOE"), E.assign(src=E.strategy)])
A=A.drop_duplicates(subset=T+MT)
m=ndmask(A[RC].to_numpy(float)); print("\npooled min-front size", m.sum(), A[m].src.value_counts().to_dict())
print("extremes in pooled set: min radial %.3g, min axial %.3g, min mass %.0f kg, min vol %.2f"%tuple(A[RC].min()))
print("DOE extremes: min radial %.3g, min axial %.3g, min mass %.0f, min vol %.2f"%tuple(doe[IC].min()))
R.to_csv(sys.argv[2]+"/search_diagnostics.csv",index=False)
