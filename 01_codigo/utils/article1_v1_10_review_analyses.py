"""Artigo 1 v1.10: análises só de CPU pedidas no 2º parecer (20/12/2026).
A) efeito na escala do ganho sobre o DOE, correlação entre braços
B) sensibilidade do ponto de referência (nadir+10%, espaço log)
Uso: python article1_v1_10_review_analyses.py <D=02_dados/resultados_mobo> <OUT>
"""
import sys, os, json, itertools
import numpy as np, pandas as pd
from pymoo.indicators.hv import HV
from scipy import stats
D, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
SEEDS = tuple(range(44, 52)); STR = ("baseline", "agent")
RSTAR = np.array([1e9, 1e9, 3e5, 35.0])
IC = ("dose_radial_mSv_s","dose_axial_mSv_s","peso_kg","volume_m3"); RC = ("dose_radial","dose_axial","peso_kg","volume_m3")
def nd(v):
    dom=(v[:,None,:]<=v[None,:,:]).all(2); sb=(v[:,None,:]<v[None,:,:]).any(2); return v[~(dom&sb).any(0)]
def signflip(d):
    o=abs(d.mean()); n=np.array([np.mean(np.array(s)*d) for s in itertools.product((-1.,1.),repeat=len(d))]); return float(np.mean(np.abs(n)>=o-1e-12))
def boot(d, s=20260923):
    r=np.random.default_rng(s); m=d[r.integers(0,len(d),(10000,len(d)))].mean(1); return np.quantile(m,(.025,.975))
init = pd.read_csv(f"{D}/openmc_results_v1_6.csv").loc[:, IC].to_numpy(float)
runs = {(st,s): pd.read_csv(f"{D}/al_results_v1_6/{st}/seed_{s}/all_evaluations.csv").sort_values("iteration").loc[:, RC].to_numpy(float) for s in SEEDS for st in STR}
pool = np.vstack([init]+list(runs.values()))
def analyse(tf, ref, name):
    hvf = lambda v: float(HV(ref_point=ref)(nd(tf(v))))
    hv0 = hvf(init); A = {}; F = {}
    for k,e in runs.items():
        h = [hvf(np.vstack((init, e[:i+1]))) for i in range(20)]
        A[k] = float(np.trapezoid(h)); F[k] = h[-1]
    a = np.array([A[("agent",s)] for s in SEEDS]); f = np.array([A[("baseline",s)] for s in SEEDS])
    d = a-f; base = 19*hv0; g = f.mean()-base
    sd = d.std(ddof=1); tq = stats.t.ppf(.975,7); ci = boot(d)
    mde = (stats.t.ppf(.975,7)+stats.t.ppf(.8,7))*sd/np.sqrt(8)
    out = dict(name=name, ref=[float(x) for x in ref], hv_doe=hv0, baseline_share_pct=100*base/f.mean(),
        rel_auc_pct=100*d.mean()/f.mean(), rel_gain_pct=100*d.mean()/g,
        boot_ci_gain_pct=[100*x/g for x in ci], t_ci_gain_pct=[100*(d.mean()-tq*sd/np.sqrt(8))/g, 100*(d.mean()+tq*sd/np.sqrt(8))/g],
        mde_gain_pct=100*mde/g, mde_auc_pct=100*mde/f.mean(), p_signflip=signflip(d), n_pos=int((d>0).sum()),
        r_arms=float(np.corrcoef(f,a)[0,1]), sd_d=float(sd), sd_indep=float(np.sqrt(f.var(ddof=1)+a.var(ddof=1))),
        doe_outside=int((tf(init)>ref).any(1).sum()), new_outside=int(sum((tf(e)>ref).any(1).sum() for e in runs.values())),
        gain_final_pct=100*(np.mean([F[("baseline",s)] for s in SEEDS])/hv0-1))
    return out
ndp = nd(pool); nad, ide = ndp.max(0), ndp.min(0)
res = [analyse(lambda v:v, RSTAR, "r* (primary)"),
       analyse(lambda v:v, nad+0.1*(nad-ide), "nadir+10% of pooled front"),
       analyse(np.log10, np.log10(RSTAR), "log10 space, r*"),
       analyse(np.log10, np.log10(nad)+0.1*(np.log10(nad)-np.log10(ide)), "log10 space, nadir+10%")]
json.dump(dict(pooled_nadir=nad.tolist(), pooled_ideal=ide.tolist(), analyses=res), open(f"{OUT}/sensitivity_and_scale.json","w"), indent=2)
for r in res: print(json.dumps(r))
