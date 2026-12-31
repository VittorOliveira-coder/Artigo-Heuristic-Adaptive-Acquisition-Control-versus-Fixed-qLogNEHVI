"""Artigo 1 v1.11: análises só de CPU, sem OpenMC (22/12/2026).
1) conferência do AUC: histórico de HV gravado pela produção x análise, 16 execuções
2) convergência da fonte por critério com tolerância (definido após ver os dados)
3) curva HV x n dos 50 pontos Sobol do DOE (ordem Sobol e ordens aleatórias)
4) baseline Sobol por emulador: GP (log10 da dose) treinado nas 370 avaliações,
   M e V exatos da fórmula de produção. EXPLORATÓRIO.
Uso: python article1_v1_11_analyses.py <D=02_dados/resultados_mobo> <VAL=dir validacao_fv> <OUT>
"""
import sys, os, json, glob, warnings
import numpy as np, pandas as pd, torch, gpytorch
from pymoo.indicators.hv import HV
from scipy.stats import qmc
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood
warnings.filterwarnings("ignore"); torch.set_num_threads(2)
D, VAL, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True); DT = torch.float64
SEEDS = tuple(range(44,52)); STR = ("baseline","agent"); R = np.array([1e9,1e9,3e5,35.])
XC = [f"x{i}" for i in range(1,7)]+[f"mat{i}" for i in range(1,7)]
IC = ("dose_radial_mSv_s","dose_axial_mSv_s","peso_kg","volume_m3"); RC = ("dose_radial","dose_axial","peso_kg","volume_m3")
RHO = np.array([12.2, 19.25, 2.52, 0.94, 3.21, 1.12]); L = (1203., 235., 239.)
def mv(t, m):
    ta = 0.; M = 0.; V = 0.
    for ti, mi in zip(t, m):
        a,b,c = (l+2*ta for l in L); A = 2*(a*b+a*c+b*c); M += RHO[int(mi)]*A*ti/1000.; V += A*ti/1e6; ta += ti
    return M, V
def nd(v):
    dom=(v[:,None,:]<=v[None,:,:]).all(2); sb=(v[:,None,:]<v[None,:,:]).any(2); return v[~(dom&sb).any(0)]
hvf = lambda v: float(HV(ref_point=R)(nd(v))) if len(v) else 0.
res = {}
doe = pd.read_csv(f"{D}/openmc_results_v1_6.csv").sort_values("doe_index")
Y0 = doe[list(IC)].to_numpy(float); X0 = doe[XC].to_numpy(float); hv0 = hvf(Y0)
runs = {(st,s): pd.read_csv(f"{D}/al_results_v1_6/{st}/seed_{s}/all_evaluations.csv").sort_values("iteration") for s in SEEDS for st in STR}
# 1) AUC
mx = 0.; r51 = []
for (st,s), e in runs.items():
    h = np.array([hvf(np.vstack((Y0, e[list(RC)].to_numpy(float)[:i+1]))) for i in range(20)])
    p = pd.read_csv(f"{D}/al_results_v1_6/{st}/seed_{s}/hv_fixed_reference_history.csv").hv_fixo.to_numpy()
    mx = max(mx, float(np.max(np.abs(p/h-1)))); r51.append(h[0]/hv0-1)
res["auc_check"] = dict(max_rel_diff_production_vs_analysis=mx, hv51_over_hv50_minus1=[min(r51), max(r51)])
# 2) convergência com tolerância
conv = []
for f in sorted(glob.glob(f"{VAL}/FV*_rep*/entropia_k_por_lote.csv")):
    e = pd.read_csv(f); H = e.entropia.to_numpy(); b = e.batch.to_numpy()
    Hinf = H[150:].mean(); sd = H[150:].std(ddof=1); ma = pd.Series(H).rolling(10).mean().to_numpy()
    def first(ok):
        ok = ok.copy()
        for i in range(len(ok)-2, -1, -1): ok[i] = ok[i] and ok[i+1]
        i = np.where(ok)[0]; return int(b[i[0]]) if len(i) else None
    conv.append(dict(run=os.path.basename(os.path.dirname(f)), H_plateau=Hinf, sd_batch=sd, sd_rel_pct=100*sd/Hinf,
        b_3sd=first(np.abs(H-Hinf) <= 3*sd), b_ma10_005pct=first(np.nan_to_num(np.abs(ma-Hinf), nan=9.) <= 5e-4*Hinf)))
pd.DataFrame(conv).to_csv(f"{OUT}/entropy_tolerance_criterion.csv", index=False); res["entropy_tolerance"] = conv
# 3) curva HV x n do DOE
h_sob = [hvf(Y0[:n]) for n in range(1,51)]
rng = np.random.default_rng(20261222); perm = []
for _ in range(200):
    o = rng.permutation(50); perm.append([hvf(Y0[o[:n]]) for n in range(1,51)])
perm = np.array(perm)
pd.DataFrame(dict(n=range(1,51), hv_sobol_order=h_sob, hv_random_mean=perm.mean(0), hv_random_p05=np.quantile(perm,.05,0), hv_random_p95=np.quantile(perm,.95,0))).to_csv(f"{OUT}/doe_hv_vs_n.csv", index=False)
g30_50 = perm[:,49]/perm[:,29]-1
# extrapolação log-linear do ganho por ponto entre n=30 e 50, até n=70
slope = np.polyfit(np.log(np.arange(30,51)), np.log(perm.mean(0)[29:50]), 1)[0]
res["doe_curve"] = dict(gain_30_to_50_sobol_order_pct=100*(h_sob[49]/h_sob[29]-1), gain_30_to_50_random_mean_pct=100*g30_50.mean(),
    gain_30_to_50_random_p05_p95_pct=[100*np.quantile(g30_50,.05), 100*np.quantile(g30_50,.95)],
    powerlaw_exponent_n30_50=float(slope), extrapolated_gain_50_to_70_pct=100*((70/50)**slope-1))
# 4) emulador
allX = np.vstack([X0]+[e[XC].to_numpy(float) for e in runs.values()]); allY = np.vstack([Y0]+[e[list(RC)].to_numpy(float) for e in runs.values()])
LB = np.array([1.]*6+[0.]*6); UB = np.array([3.]*6+[5.]*6); nrm = lambda X: (X-LB)/(UB-LB)
def fit(X, y):
    torch.manual_seed(0); m = SingleTaskGP(torch.tensor(nrm(X),dtype=DT), torch.tensor(y[:,None],dtype=DT))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(m.likelihood, m)); m.eval(); return m
def pred(m, X, sample=False, gen=None):
    with torch.no_grad():
        p = m.posterior(torch.tensor(nrm(X),dtype=DT), observation_noise=True)
        mu = p.mean.numpy().ravel(); sd = p.variance.sqrt().numpy().ravel()
    return mu + (gen.standard_normal(len(mu))*sd if sample else 0.)
ly = np.log10(allY[:,:2])
# validação do emulador: 5 partições
kf = np.random.default_rng(1).permutation(len(allX)) % 5; err = {0:[],1:[]}
for k in range(5):
    tr, te = kf!=k, kf==k
    for j in (0,1):
        m = fit(allX[tr], ly[tr,j]); err[j] += list(10**(pred(m, allX[te])-ly[te,j])-1)
res["emulator_cv"] = {RC[j]: dict(median_abs_rel_err_pct=100*float(np.median(np.abs(err[j]))), p90_abs_rel_err_pct=100*float(np.quantile(np.abs(err[j]),.9))) for j in (0,1)}
em = [fit(allX, ly[:,j]) for j in (0,1)]
def emulate(X, sample=False, gen=None):
    d = np.column_stack([10**pred(em[j], X, sample, gen) for j in (0,1)])
    mvv = np.array([mv(x[:6], x[6:]) for x in X]); return np.column_stack((d, mvv))
def auc(Ynew):
    h = [hvf(np.vstack((Y0, Ynew[:i+1]))) for i in range(20)]; return float(np.trapezoid(h)), h[-1]
rows = []
for s in SEEDS:
    u = qmc.Sobol(d=12, scramble=True, seed=s).random(32)[:20]
    Xs = LB + u*(UB-LB); Xs[:,6:] = np.clip(np.round(Xs[:,6:]),0,5)
    a_mean, f_mean = auc(emulate(Xs)); a_smp, f_smp = auc(emulate(Xs, True, np.random.default_rng(s)))
    row = dict(seed=s, sobol_emul_mean=a_mean, sobol_emul_sample=a_smp, sobol_final_mean=f_mean)
    for st in STR:
        e = runs[(st,s)]; row[f"{st}_sim"], row[f"{st}_final_sim"] = auc(e[list(RC)].to_numpy(float))
        row[f"{st}_emul"], _ = auc(emulate(e[XC].to_numpy(float)))
    rows.append(row)
E_ = pd.DataFrame(rows); E_.to_csv(f"{OUT}/emulator_sobol_baseline.csv", index=False)
base = 19*hv0; g = lambda a: 100*(a-base)/base
res["emulator_baseline"] = dict(hv_doe=hv0,
    gain_auc_pct_mean={c: float(g(E_[c]).mean()) for c in ("sobol_emul_mean","sobol_emul_sample","baseline_sim","agent_sim","baseline_emul","agent_emul")},
    gain_final_pct_mean=dict(sobol_emul_mean=float(100*(E_.sobol_final_mean/hv0-1).mean()), baseline_sim=float(100*(E_.baseline_final_sim/hv0-1).mean()), agent_sim=float(100*(E_.agent_final_sim/hv0-1).mean())),
    n_seeds_fixed_beats_sobol_emul=int((E_.baseline_emul > E_.sobol_emul_mean).sum()), n_seeds_adaptive_beats_sobol_emul=int((E_.agent_emul > E_.sobol_emul_mean).sum()))
json.dump(res, open(f"{OUT}/v1_11_analyses.json","w"), indent=2, default=float); print(json.dumps(res, indent=1, default=float))
