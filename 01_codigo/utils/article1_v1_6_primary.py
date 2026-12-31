import sys, os, json, itertools
import numpy as np, pandas as pd
from pymoo.indicators.hv import HV
D = sys.argv[1]; OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
SEEDS = tuple(range(44, 52)); STR = ("baseline", "agent")
REF = np.array([1e9, 1e9, 3e5, 35.0])
IC = ("dose_radial_mSv_s","dose_axial_mSv_s","peso_kg","volume_m3"); RC = ("dose_radial","dose_axial","peso_kg","volume_m3")
def nd(v):
    dom=(v[:,None,:]<=v[None,:,:]).all(2); sb=(v[:,None,:]<v[None,:,:]).any(2); return v[~(dom&sb).any(0)]
def hv(v): return float(HV(ref_point=REF)(nd(v)))
def signflip(d):
    o=abs(d.mean()); n=np.array([np.mean(np.array(s)*d) for s in itertools.product((-1.,1.),repeat=len(d))]); return float(np.mean(np.abs(n)>=o-1e-12))
def boot(d, s=20260923):
    r=np.random.default_rng(s); m=d[r.integers(0,len(d),(10000,len(d)))].mean(1); return [float(x) for x in np.quantile(m,(.025,.975))]
init = pd.read_csv(f"{D}/openmc_results_v1_6.csv").loc[:, IC].to_numpy(float)
assert len(init)==50
hv0 = hv(init)
met, hist = [], []
for s in SEEDS:
    for st in STR:
        e = pd.read_csv(f"{D}/al_results_v1_6/{st}/seed_{s}/all_evaluations.csv").sort_values("iteration")
        cum = init.copy()
        for it in range(20):
            cum = np.vstack((cum, e.loc[e.iteration==it, RC].to_numpy(float)))
            hist.append(dict(strategy=st, seed=s, iteration=it+1, evaluations=len(cum), hv=hv(cum)))
        c = pd.DataFrame([h for h in hist if h["strategy"]==st and h["seed"]==s])
        met.append(dict(strategy=st, seed=s, auc=float(np.trapezoid(c.hv, c.evaluations)), hv_final=float(c.hv.iloc[-1])))
M = pd.DataFrame(met); H = pd.DataFrame(hist)
res = {"hv_doe": hv0}
for k in ("auc","hv_final"):
    P = M.pivot(index="seed", columns="strategy", values=k); d = (P.agent-P.baseline).to_numpy()
    ci = boot(d)
    res[k] = dict(mean_diff=float(d.mean()), median_diff=float(np.median(d)), rel_mean_pct=float(100*d.mean()/P.baseline.mean()),
                  ci95=ci, ci95_rel_pct=[100*x/P.baseline.mean() for x in ci], p_signflip=signflip(d), n_pos=int((d>0).sum()), n=len(d),
                  per_seed_rel_pct={int(i): float(100*(P.agent[i]-P.baseline[i])/P.baseline[i]) for i in P.index})
# HV gain over DOE
Pf = M.pivot(index="seed", columns="strategy", values="hv_final")
res["hv_gain_over_doe_pct"] = {st: dict(mean=float(100*(Pf[st]/hv0-1).mean()), min=float(100*(Pf[st]/hv0-1).min()), max=float(100*(Pf[st]/hv0-1).max())) for st in STR}
M.to_csv(f"{OUT}/metrics_by_seed.csv", index=False); H.to_csv(f"{OUT}/hv_fixed_reference_histories.csv", index=False)
json.dump(res, open(f"{OUT}/inference.json","w"), indent=2); print(json.dumps(res, indent=2))
