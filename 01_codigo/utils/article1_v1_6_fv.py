import sys, numpy as np, pandas as pd
D=sys.argv[1]
RHO=[12.20,19.25,2.52,0.94,3.21,1.12]; NAMES=["WB$_4$","W","B$_4$C","UHMWPE","SiC","HDPE--BN--Gd"]
def exact(t,m,L=(1203.,234.,239.)):
    tau=0; V=M=0
    for ti,mi in zip(t,m):
        inner=np.prod([l+2*tau for l in L]); outer=np.prod([l+2*tau+2*ti for l in L]); v=(outer-inner)*1e-6
        V+=v; M+=RHO[int(mi)]*v*1e3; tau+=ti   # v in m3; rho g/cm3 -> t/m3 -> kg = rho*v*1000
    return M,V
# check vs v1.4 FV4: SiC1.00, HDPE x 1.00,1.00,1.26,1.22,1.00 -> 12009 kg, 8.378 m3
print("check FV4 v1.4", exact([1.00,1.00,1.00,1.26,1.22,1.00],[4,5,5,5,5,5]))
print("check FV2 v1.4", exact([3,3,3,3,3,2.71],[2,1,1,1,2,1]))
IC=["dose_radial_mSv_s","dose_axial_mSv_s","peso_kg","volume_m3"]; RC=["dose_radial","dose_axial","peso_kg","volume_m3"]
T=[f"x{i}" for i in range(1,7)]; MT=[f"mat{i}" for i in range(1,7)]
doe=pd.read_csv(f"{D}/openmc_results_v1_6.csv").rename(columns={"dose_radial_mSv_s":"dose_radial","dose_axial_mSv_s":"dose_axial","dose_radial_std_mSv_s":"dose_radial_std","dose_axial_std_mSv_s":"dose_axial_std"}).assign(strategy="DOE",seed=-1,iteration=-1)
E=pd.concat([pd.read_csv(f"{D}/al_results_v1_6/{st}/seed_{s}/all_evaluations.csv") for st in ("baseline","agent") for s in range(44,52)])
A=pd.concat([doe,E],ignore_index=True)
# duplicates: keep first occurrence
A=A.drop_duplicates(subset=T+MT).reset_index(drop=True)
v=A[RC].to_numpy(); dom=(v[:,None,:]<=v[None,:,:]).all(2); sb=(v[:,None,:]<v[None,:,:]).any(2); nd=~(dom&sb).any(0)
P=A[nd].copy(); print("pool", len(P))
N=(P[RC]-P[RC].min())/(P[RC].max()-P[RC].min())
used=set(); fv={}
def pick(score,name):
    s=score.drop(index=list(used)); i=s.idxmin(); used.add(i); fv[name]=i
pick(np.sqrt((N**2).sum(1)),"FV1"); pick(N.dose_radial,"FV2"); pick(N.dose_axial,"FV3"); pick(np.sqrt(N.peso_kg**2+N.volume_m3**2),"FV4")
rows=[]
for k,i in fv.items():
    r=P.loc[i]; t=r[T].to_numpy(float); m=r[MT].to_numpy(int); Me,Ve=exact(t,m)
    rows.append(dict(FV=k,src=f"{r.strategy} {int(r.seed)} it{int(r.iteration)}",layers=" | ".join(f"{NAMES[mm]} {tt:.2f}" for tt,mm in zip(t,m)),
        ttot=t.sum(),Drad=r.dose_radial,Rrad=100*r.dose_radial_std/r.dose_radial,Dax=r.dose_axial,Rax=100*r.dose_axial_std/r.dose_axial,
        M1=r.peso_kg,Mex=Me,dM=100*(Me/r.peso_kg-1),V1=r.volume_m3,Vex=Ve,dV=100*(Ve/r.volume_m3-1)))
F=pd.DataFrame(rows); pd.set_option("display.width",250); print(F.to_string())
F.to_csv(sys.argv[2]+"/fv_v1_6.csv",index=False)
# ranks among all
for k,i in fv.items():
    r=P.loc[i]; print(k, {c:int((A[c]<r[c]).sum())+1 for c in RC})
