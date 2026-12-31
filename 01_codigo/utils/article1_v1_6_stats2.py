import sys, json, numpy as np, pandas as pd
from scipy.stats import spearmanr
D=sys.argv[1]; H=pd.read_csv(sys.argv[2]+"/hv_fixed_reference_histories.csv"); M=pd.read_csv(sys.argv[2]+"/metrics_by_seed.csv")
inf=json.load(open(sys.argv[2]+"/inference.json")); hv0=inf["hv_doe"]
IC=["dose_radial_mSv_s","dose_axial_mSv_s","peso_kg","volume_m3"]; RC=["dose_radial","dose_axial","peso_kg","volume_m3"]
T=[f"x{i}" for i in range(1,7)]; MT=[f"mat{i}" for i in range(1,7)]; REF=np.array([1e9,1e9,3e5,35.])
def ndm(v):
    dom=(v[:,None,:]<=v[None,:,:]).all(2); sb=(v[:,None,:]<v[None,:,:]).any(2); return ~(dom&sb).any(0)
doe=pd.read_csv(f"{D}/openmc_results_v1_6.csv")
print("DOE ND count", ndm(doe[IC].to_numpy()).sum(), "max", doe[IC].max().to_dict(), "mean t", doe[T].to_numpy().mean(), "median M", doe.peso_kg.median())
print("DOE R axial min", (100*doe.dose_axial_std_mSv_s/doe.dose_axial_mSv_s).min(), "radial min",(100*doe.dose_radial_std_mSv_s/doe.dose_radial_mSv_s).min())
# AUC table
P=M.pivot(index="seed",columns="strategy",values="auc"); P["d"]=P.agent-P.baseline; P["rel"]=100*P.d/P.baseline
print(P.to_string(float_format=lambda x:"%.5e"%x)); print("median d %.3e"%P.d.median())
print("HV0 %.4e"%hv0)
rows=[]; E=[]
for st in ("baseline","agent"):
    for s in range(44,52):
        e=pd.read_csv(f"{D}/al_results_v1_6/{st}/seed_{s}/all_evaluations.csv").sort_values("iteration"); E.append(e)
        h=H[(H.strategy==st)&(H.seed==s)].sort_values("iteration").hv.to_numpy(); hh=np.concatenate([[hv0],h])
        nup=int((np.diff(hh)>hv0*1e-12).sum())
        V=np.vstack((doe[IC].to_numpy(),e[RC].to_numpy()))
        a=len(pd.read_csv(f"{D}/al_results_v1_6/agent/seed_{s}/agent_actions.csv")) if st=="agent" else None
        rows.append(dict(pol=st,seed=s,dHV=100*(h[-1]/hv0-1),nup=nup,ndmin=int(ndm(V)[50:].sum()),ndmax=int(ndm(-V)[50:].sum()),
            nout=int((e[RC].to_numpy()>REF).any(1).sum()),tbar=e[T].to_numpy().mean(),Mmed=e.peso_kg.median()/1000,a=a))
R=pd.DataFrame(rows); print(R.to_string(float_format=lambda x:"%.2f"%x))
E=pd.concat(E)
out=E[(E[RC].to_numpy()>REF).any(1)]; print("out reasons:", {c:int((out[c]>r).sum()) for c,r in zip(RC,REF)})
A=pd.concat([doe.rename(columns=dict(zip(IC,RC)))[T+MT+RC],E[T+MT+RC]])
print("spearman (370):"); c=spearmanr(A[RC]).correlation; print(pd.DataFrame(c,index=RC,columns=RC).round(2))
print("thick upper %.1f lower %.1f; DOE upper %.1f lower %.1f"%(100*(E[T]>=3-1e-9).to_numpy().mean(),100*(E[T]<=1+1e-9).to_numpy().mean(),100*(doe[T]>=3-1e-9).to_numpy().mean(),100*(doe[T]<=1+1e-9).to_numpy().mean()))
print("mean t new by pol", E.groupby("strategy")[T].apply(lambda g:g.to_numpy().mean()).to_dict(), "median M new", E.groupby("strategy").peso_kg.median().to_dict())
# pooled
Au=pd.concat([doe.rename(columns=dict(zip(IC,RC))).assign(src="DOE"),E.assign(src=E.strategy)]).drop_duplicates(subset=T+MT)
m=ndm(Au[RC].to_numpy()); from pymoo.indicators.hv import HV
print("pooled ND", m.sum(), Au[m].src.value_counts().to_dict(), "pooled HV gain %.2f%%"%(100*(HV(ref_point=REF)(Au[m][RC].to_numpy())/hv0-1)))
