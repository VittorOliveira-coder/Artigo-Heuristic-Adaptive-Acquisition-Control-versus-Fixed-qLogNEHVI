"""Artigo 1 v1.10: validação do surrogate (LOO-CV analítico, cobertura, ARD) e
autoridade do controlador (argmax com r e 0,97 r), só CPU, sem OpenMC.
Reconstrói X_norm com os materiais ARREDONDADOS (o orquestrador guardou no X_norm
o candidato não arredondado, que não foi salvo).
Uso: python article1_v1_10_surrogate_controller.py <D> <trace.csv> <OUT>
"""
import sys, os, json, re, warnings
import numpy as np, pandas as pd, torch, gpytorch
from botorch.models import SingleTaskGP, ModelListGP
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
from botorch.sampling import SobolQMCNormalSampler
from botorch.optim import optimize_acqf
warnings.filterwarnings("ignore"); torch.set_num_threads(1)
D, TRACE, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)
SEEDS = tuple(range(44, 52)); DT = torch.float64
LB = np.array([1.]*6+[0.]*6); UB = np.array([3.]*6+[5.]*6)
XC = [f"x{i}" for i in range(1,7)]+[f"mat{i}" for i in range(1,7)]
IC = ("dose_radial_mSv_s","dose_axial_mSv_s","peso_kg","volume_m3"); RC = ("dose_radial","dose_axial","peso_kg","volume_m3")
RSTAR = np.array([1e9,1e9,3e5,35.])
doe = pd.read_csv(f"{D}/openmc_results_v1_6.csv")
X0 = (doe[XC].to_numpy(float)-LB)/(UB-LB); Y0 = doe[list(IC)].to_numpy(float)
mu, sd = Y0.mean(0), Y0.std(0, ddof=1)
def fit(X, Yn):
    ms=[]
    for i in range(Yn.shape[1]):
        m = SingleTaskGP(torch.tensor(X,dtype=DT), torch.tensor(Yn[:,i:i+1],dtype=DT))
        m.likelihood.noise_covar.register_prior("noise_prior", gpytorch.priors.GammaPrior(1.1,0.05), "noise")
        m.likelihood.noise_covar.noise = torch.tensor(1e-4, dtype=DT)
        fit_gpytorch_mll(ExactMarginalLogLikelihood(m.likelihood, m)); ms.append(m)
    return ms
def loo(m):
    m.eval(); X = m.train_inputs[0]; y = m.train_targets
    with torch.no_grad():
        K = m.covar_module(X).to_dense() + m.likelihood.noise*torch.eye(len(y),dtype=DT)
        Ki = torch.linalg.inv(K); a = Ki@(y-m.mean_module.constant)
        z = (a/torch.sqrt(torch.diag(Ki))).numpy()   # (y_i - mu_-i)/sigma_-i
    return z
rows=[]; ls=[]
def runs_data(st, s):
    e = pd.read_csv(f"{D}/al_results_v1_6/{st}/seed_{s}/all_evaluations.csv").sort_values("iteration")
    return (e[XC].to_numpy(float)-LB)/(UB-LB), e[list(RC)].to_numpy(float)
sets = [("DOE", None, X0, Y0)]
SKIP_LOO = os.environ.get('SKIP_LOO')=='1'
for st in ("baseline","agent"):
    for s in SEEDS:
        Xe, Ye = runs_data(st, s); sets.append((st, s, np.vstack((X0,Xe)), np.vstack((Y0,Ye))))
for name, s, X, Y in ([] if SKIP_LOO else sets):
    torch.manual_seed(0)
    ms = fit(X, -(Y-mu)/sd)
    for j,m in enumerate(ms):
        z = loo(m)
        rows.append(dict(set=name, seed=s, obj=RC[j], n=len(z), rmse_z=float(np.sqrt(np.mean(z**2))), cov95=float(np.mean(np.abs(z)<1.96)), cov68=float(np.mean(np.abs(z)<1.0)),
                         noise=float(m.likelihood.noise.item())))
        l = m.covar_module.lengthscale.detach().numpy().ravel(); ls.append(dict(set=name, seed=s, obj=RC[j], **{c: float(v) for c,v in zip(XC,l)}))
if not SKIP_LOO:
  L = pd.DataFrame(rows); LS = pd.DataFrame(ls)
  L.to_csv(f"{OUT}/loo_cv.csv", index=False); LS.to_csv(f"{OUT}/ard_lengthscales.csv", index=False)
  print(L.groupby(["obj", L.set=="DOE"])[["rmse_z","cov95","cov68","noise"]].median())
  print(LS.drop(columns=["seed"]).groupby("obj").median(numeric_only=True).round(2))
# ---------- autoridade do controlador ----------
tr = pd.read_csv(TRACE); tr = tr[(tr.politica=="agent") & tr.ref_novo.notna() & (tr.iteracao<19)]  # contração na última iteração não afeta nenhuma escolha
if os.environ.get('SEEDS_SUB'): tr = tr[tr.seed.isin([int(v) for v in os.environ['SEEDS_SUB'].split(',')])]
auth=[]
def argmax(ms, X, r, seed):
    torch.manual_seed(seed)
    acq = qLogNoisyExpectedHypervolumeImprovement(model=ModelListGP(*ms), ref_point=(-torch.tensor(r,dtype=DT)).tolist(),
            X_baseline=torch.tensor(X,dtype=DT), sampler=SobolQMCNormalSampler(sample_shape=torch.Size([256])))
    c,v = optimize_acqf(acq, bounds=torch.tensor([[0.]*12,[1.]*12],dtype=DT), q=1, num_restarts=10, raw_samples=256, options={"batch_limit":5,"maxiter":30})
    return c.numpy().ravel(), acq
def phys(c):
    x = c*(UB-LB)+LB; x[6:] = np.clip(np.round(x[6:]),0,5); return x
for _,row in tr.iterrows():
    s, it = int(row.seed), int(row.iteracao)
    fl = lambda t: np.array([float(v) for v in re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', t)])
    r_old = fl(row.ref_antigo); r_new = fl(row.ref_novo)
    Xe, Ye = runs_data("agent", s); X = np.vstack((X0, Xe[:it+1])); Y = np.vstack((Y0, Ye[:it+1]))
    torch.manual_seed(s); ms = fit(X, -(Y-mu)/sd)
    c_old, a_old = argmax(ms, X, r_old, 1000*s+it); c_new, a_new = argmax(ms, X, r_new, 1000*s+it)
    c_rep, _ = argmax(ms, X, r_old, 1000*s+it+777)   # mesma r, outra semente: variabilidade do otimizador
    p_old, p_new, p_rep = phys(c_old), phys(c_new), phys(c_rep)
    with torch.no_grad():
        cand = torch.tensor(np.vstack((c_old,c_new)),dtype=DT).unsqueeze(1)
        v_new_at = a_new(cand).numpy()
    auth.append(dict(seed=s, iteration=it, dist_contr=float(np.linalg.norm(c_old-c_new)), dist_rep=float(np.linalg.norm(c_old-c_rep)),
        same_mats_contr=bool((p_old[6:]==p_new[6:]).all()), same_mats_rep=bool((p_old[6:]==p_rep[6:]).all()),
        maxdt_contr_cm=float(np.abs(p_old[:6]-p_new[:6]).max()), maxdt_rep_cm=float(np.abs(p_old[:6]-p_rep[:6]).max()),
        regret_new_acq=float(v_new_at[1]-v_new_at[0])))
    print(auth[-1], flush=True)
A = pd.DataFrame(auth); A.to_csv(f"{OUT}/controller_authority{os.environ.get('SEEDS_SUB','').replace(',','_')}.csv", index=False)
print(A.describe().T[["mean","50%","min","max"]])
print("same mats contr", A.same_mats_contr.mean(), "rep", A.same_mats_rep.mean())
