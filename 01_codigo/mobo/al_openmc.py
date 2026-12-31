#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Orquestrador de Otimização Bayesiana Multiobjetivo (MOBO): Baseline (fixa) vs Agente (adaptativa)

Obs.: Esse script serve para rodar o baseline e para rodar o agente também. Esse script está sem features.

Dependências:
    pip install botorch gpytorch torch pyro-ppl pandas numpy matplotlib scipy pymoo

###############################################################################################
Para testar o fluxo (baseline): !python al_openmc.py --strategy baseline --test
Para testar o fluxo (agente): !python al_openmc.py --strategy agent --test
Para testar o fluxo (ambos, em sequência): !python al_openmc.py --strategy both --test
###############################################################################################
Ao rodar no novo servidor: Número de partículas (no al_openmc.py): 1.000.000; threads (no simulate_reutilizavel.py): 6.
"""
import os
import sys
import json
import time
import shutil
import warnings
import logging
import matplotlib.pyplot as plt
from datetime import datetime
import tempfile
import numpy as np
import pandas as pd
import torch
import gpytorch
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.models import SingleTaskGP, ModelListGP
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
from botorch.optim import optimize_acqf
from botorch.utils.transforms import normalize, unnormalize
from botorch.utils.multi_objective.pareto import is_non_dominated
from botorch.exceptions.errors import OptimizationGradientError
from botorch.sampling import SobolQMCNormalSampler
from pymoo.indicators.hv import HV
from pymoo.indicators.igd import IGD
from pymoo.indicators.gd_plus import GDPlus
from pymoo.util.ref_dirs import get_reference_directions
from concurrent.futures import ThreadPoolExecutor, as_completed

# Caminhos relativos à raiz reorganizada do projeto.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OPENMC_MODULE_DIR = os.path.join(PROJECT_ROOT, "01_codigo", "openmc")
if OPENMC_MODULE_DIR not in sys.path:
    sys.path.insert(0, OPENMC_MODULE_DIR)
from simulate_reutilizavel import evaluate_batch

# Suprimir warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings('ignore')

# Configuração de logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# ============================================================================
# 1. CARREGAR CONFIGURAÇÃO
# ============================================================================
# Windows
CONFIG_PATH = os.environ.get("AL_OPENMC_CONFIG",
                             os.path.join(os.path.dirname(__file__), "config.json"))

# Linux
# CONFIG_PATH = "/home/jovyan/work/config.json"
# if not os.path.exists(CONFIG_PATH):
#     # Fallback para caminho relativo
#     CONFIG_PATH = "config.json"
#    if not os.path.exists(CONFIG_PATH):
#        raise FileNotFoundError("Arquivo config.json não encontrado.")

with open(CONFIG_PATH, "r") as f:
    config = json.load(f)

BASE_DIR = config.get("base_dir", ".")
N_INICIAL = config.get("n_inicial", 50)
N_ITERACOES = config.get("n_iteracoes", 200)
LOTE = config.get("lote", 1)
DIM = config.get("dim_continuous", 6)
N_CAMADAS = config.get("n_camadas", 6)
N_OBJ = config.get("n_obj", 4)  # 4 objetivos
SEED_INICIAL = config.get("seed_inicial", 42)
N_REPETICOES = config.get("n_repeticoes", 3)
MATERIAL_NAMES = config.get("materials", ["WB4","Tungsten","B4C","UHMWPE","SiC","HDPE-BN-Gd2O3"])

# Limites das espessuras (atualizados para 1-3 cm)
LOWER_BOUND_CONT = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
UPPER_BOUND_CONT = np.array([3.0, 3.0, 3.0, 3.0, 3.0, 3.0])
LOWER_BOUND_DISC = np.zeros(N_CAMADAS)
UPPER_BOUND_DISC = np.ones(N_CAMADAS) * (len(MATERIAL_NAMES) - 1)
bounds = torch.tensor(
    [list(LOWER_BOUND_CONT) + list(LOWER_BOUND_DISC),
     list(UPPER_BOUND_CONT) + list(UPPER_BOUND_DISC)],
    dtype=torch.float64
)

# Ponto de referência físico (pior que qualquer solução viável para 4 objetivos)
FIXED_REF_POINT = torch.tensor(config.get("fixed_ref_point", [1e6, 1e6, 2000.0, 300.0]), dtype=torch.float64)

# Fator aplicado às doses do DOE inicial ao carregá-lo. O DOE histórico foi
# gerado antes da correção pSv->mSv de simulate_reutilizavel.py (divisão por
# 1e12 em vez de 1e9); as novas avaliações já saem em mSv/s. Sem este fator a
# campanha misturaria duas unidades. Ver 06_documentacao/verificacao/
# article1_dose_unit_correction.md.
INITIAL_DOSE_UNIT_SCALE = float(config.get("initial_dose_unit_scale", 1.0))

# Escalar o DOE só faz sentido se o simulador já estiver corrigido (pSv->mSv
# com 1e9). Uma cópia antiga de simulate_reutilizavel.py (1e12) misturaria as
# unidades em silêncio, então aborta antes de gastar qualquer avaliação.
import simulate_reutilizavel as _sim
if INITIAL_DOSE_UNIT_SCALE != 1.0 and getattr(_sim, "PSV_PER_MSV", None) != 1e9:
    raise RuntimeError(
        "initial_dose_unit_scale != 1, mas simulate_reutilizavel.py não define "
        "PSV_PER_MSV = 1e9 (versão antiga, divisão por 1e12). Atualize "
        "01_codigo/openmc/simulate_reutilizavel.py antes de rodar a v1.5."
    )

# Transporte (protocolo v1.6). Sem o bloco "transport" o comportamento é o da
# v1.5: 20 inativos, fonte padrão do OpenMC, sem seed, sem deduplicação.
# "inactive": null significa "pendente do diagnóstico de convergência": a
# campanha de produção aborta até o valor ser fixado.
TRANSPORT = config.get("transport", {})
TRANSPORT_INACTIVE = TRANSPORT.get("inactive", 20)
TRANSPORT_SOURCE_MODE = TRANSPORT.get("source_mode", "default")
OPENMC_SEED_BASE = TRANSPORT.get("openmc_seed_base")
DEDUPE_CANDIDATES = bool(TRANSPORT.get("dedupe_candidates", False))
RECORD_TALLY_STD = bool(TRANSPORT.get("record_tally_std", False))
if TRANSPORT_SOURCE_MODE not in ("default", "uniform"):
    raise ValueError(f"transport.source_mode inválido: {TRANSPORT_SOURCE_MODE!r}")


def openmc_seed_for(seed, it, i, q):
    """Seed do OpenMC de uma avaliação: única por (seed da campanha, iteração,
    posição no lote), igual entre políticas (números aleatórios comuns) e
    estável ao retomar de checkpoint."""
    if OPENMC_SEED_BASE is None:
        return None
    return int(OPENMC_SEED_BASE) + 1000 * int(seed) + int(it) * int(q) + int(i)


def _design_key(x_phys):
    th = np.round(np.asarray(x_phys[:DIM], dtype=float), 3)
    mats = np.clip(np.round(np.asarray(x_phys[DIM:], dtype=float)), 0, len(MATERIAL_NAMES) - 1)
    return tuple(th.tolist()) + tuple(mats.astype(int).tolist())


def pick_unseen_candidate(cands_norm, acq_vals, X_seen_norm):
    """Entre os reinícios de optimize_acqf (return_best_only=False), devolve o
    de maior aquisição cujo projeto arredondado (espessura a 0,01 mm, material
    inteiro) ainda não foi avaliado. Se todos já foram, devolve o melhor."""
    seen = {_design_key(x) for x in unnormalize(X_seen_norm, bounds).numpy()}
    order = torch.argsort(acq_vals.reshape(-1), descending=True).tolist()
    for rank, r in enumerate(order):
        key = _design_key(unnormalize(cands_norm[r, 0], bounds).numpy())
        if key not in seen:
            if rank > 0:
                logger.info(f"      ↺ Candidato repetido descartado; usando o {rank+1}º reinício.")
            return cands_norm[r], rank
    logger.warning("      ⚠️ Todos os reinícios propõem projetos já avaliados; mantendo o melhor (réplica).")
    return cands_norm[order[0]], -1


# Volume de referência (produto dos valores do ref_point) - apenas para diagnóstico
REF_VOLUME = torch.prod(FIXED_REF_POINT).item()

# Arquivo de dados iniciais (caminho absoluto para Windows)
INITIAL_RESULTS_CSV = os.path.join(PROJECT_ROOT, config.get(
    "initial_results_csv", os.path.join("02_dados", "resultados_mobo", "openmc_results_ready.csv")))

# Arquivo de dados iniciais (caminho absoluto para Linux)
# INITIAL_RESULTS_CSV = "/home/jovyan/work/openmc_results_ready.csv"

# Windows
# Campanhas novas gravam em diretório próprio para nunca reaproveitar os
# completion_manifest.json da campanha arquivada (v1.4, al_results).
OUT_DIR = os.path.join(PROJECT_ROOT, "02_dados", "resultados_mobo", config.get("output_dir_name", "al_results"))

# ============================================================================
# DIRETÓRIOS DE SAÍDA (forçado para Linux)
# ============================================================================
# OUT_DIR = "/home/jovyan/work/output/al_results"
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

# ============================================================================
# 2. FUNÇÕES AUXILIARES
# ============================================================================
def load_initial_data():
    """Carrega os dados iniciais (4 objetivos)."""
    if not os.path.exists(INITIAL_RESULTS_CSV):
        raise FileNotFoundError(f"Arquivo não encontrado: {INITIAL_RESULTS_CSV}")

    df = pd.read_csv(INITIAL_RESULTS_CSV)
    logger.info(f"📂 Lendo {len(df)} linhas de {INITIAL_RESULTS_CSV}")

    # Verifica colunas esperadas
    expected_x = [f"x{i+1}" for i in range(DIM)]
    expected_mat = [f"mat{i+1}" for i in range(N_CAMADAS)]
    expected_y = ["dose_radial_mSv_s", "dose_axial_mSv_s", "peso_kg", "volume_m3"]
    all_cols = expected_x + expected_mat + expected_y
    missing = [c for c in all_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Colunas faltando no CSV: {missing}")

    X = df[expected_x + expected_mat].values.astype(np.float64)
    Y = df[expected_y].values.astype(np.float64)  # (n, 4)

    # Remover NaNs
    mask = ~(np.isnan(X).any(axis=1) | np.isnan(Y).any(axis=1))
    if np.sum(~mask) > 0:
        logger.warning(f"Removidas {np.sum(~mask)} linhas com NaN.")
        X = X[mask]
        Y = Y[mask]

    Y[:, :2] *= INITIAL_DOSE_UNIT_SCALE

    # Garantir que materiais sejam inteiros
    X[:, DIM:] = np.round(X[:, DIM:])
    X[:, DIM:] = np.clip(X[:, DIM:], 0, len(MATERIAL_NAMES)-1)

    logger.info(f"✅ Dados carregados: {len(X)} configurações, {Y.shape[1]} objetivos.")
    return torch.tensor(X, dtype=torch.float64), torch.tensor(Y, dtype=torch.float64)

def save_checkpoint(iteration, X_norm, Y_norm, hv_history, hv_fixo_history, Y_mean, Y_std,
                    ref_point_norm, strategy, seed, ckpt_file, actions=None, evaluations=None):
    """Salva checkpoint (atômico)."""
    data = {
        "iteration": iteration,
        "X_norm": X_norm.numpy(),
        "Y_norm": Y_norm.numpy(),
        "hv_history": np.array(hv_history),
        "hv_fixo_history": np.array(hv_fixo_history),
        "Y_mean": Y_mean,
        "Y_std": Y_std,
        "ref_point_norm": ref_point_norm,
        "strategy": strategy,
        "seed": seed
    }
    # Listas de dicionários vão como JSON: um array de objetos no .npz não
    # volta como lista e quebrava a retomada do agente.
    if actions is not None:
        data["actions_json"] = json.dumps(actions, default=float)
    if evaluations is not None:
        data["evaluations_json"] = json.dumps(evaluations, default=float)
    with tempfile.NamedTemporaryFile(mode='wb', dir=os.path.dirname(ckpt_file), delete=False) as tmp:
        np.savez(tmp, **data)
        tmp_path = tmp.name
    os.replace(tmp_path, ckpt_file)

def load_checkpoint(ckpt_file):
    """Carrega checkpoint."""
    data = np.load(ckpt_file, allow_pickle=True)
    return {
        "iteration": int(data["iteration"]),
        "X_norm": torch.tensor(data["X_norm"], dtype=torch.float64),
        "Y_norm": torch.tensor(data["Y_norm"], dtype=torch.float64),
        "hv_history": data["hv_history"].tolist(),
        "hv_fixo_history": data.get("hv_fixo_history", []).tolist() if "hv_fixo_history" in data else [],
        "Y_mean": data["Y_mean"],
        "Y_std": data["Y_std"],
        "ref_point_norm": torch.tensor(data["ref_point_norm"], dtype=torch.float64),
        "strategy": str(data["strategy"]),
        "seed": int(data["seed"]),
        "actions": (json.loads(str(data["actions_json"])) if "actions_json" in data
                    else list(data["actions"]) if "actions" in data else None),
        "evaluations": json.loads(str(data["evaluations_json"])) if "evaluations_json" in data else [],
    }

def train_gp_model(X_norm, Y):
    """Treina um ModelListGP com um GP para cada objetivo."""
    models = []
    for i in range(Y.shape[1]):
        model = SingleTaskGP(X_norm, Y[:, i:i+1])
        model.likelihood.noise_covar.register_prior(
            "noise_prior",
            gpytorch.priors.GammaPrior(1.1, 0.05),
            "noise"
        )
        model.likelihood.noise_covar.noise = torch.tensor(1e-4, dtype=torch.float64)
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll)
        models.append(model)
    return ModelListGP(*models)

def compute_hypervolume(Y, ref_point):
    """Calcula hipervolume (minimização)."""
    if torch.is_tensor(ref_point):
        ref_point = ref_point.numpy().flatten()
    if torch.is_tensor(Y):
        Y = Y.numpy()
    hv = HV(ref_point=ref_point)
    return hv(Y)

def pareto_mask_min(Y):
    """Máscara não dominada para MINIMIZAÇÃO (o padrão do BoTorch é maximizar)."""
    return is_non_dominated(Y, maximize=False)

def build_acquisition(model, ref_point_norm, X_baseline, sampler):
    """qLogNEHVI no espaço de maximização.

    O BoTorch assume maximização em todas as aquisições. Os objetivos deste
    problema são minimizados e estão padronizados em ``Y_norm``; por isso o GP
    é treinado em ``-Y_norm`` e o ponto de referência passado à aquisição é
    ``-ref_point_norm``. O controlador continua atuando sobre ``ref_point_norm``
    no espaço de minimização.
    """
    return qLogNoisyExpectedHypervolumeImprovement(
        model=model,
        ref_point=(-ref_point_norm).squeeze(0).tolist(),
        X_baseline=X_baseline,
        sampler=sampler,
    )

def compute_spread(Y):
    """Calcula spread da fronteira (métrica de diversidade)."""
    # Versão simplificada: desvio padrão da distância euclidiana entre pontos consecutivos
    if len(Y) < 2:
        return 0.0
    # Normaliza cada objetivo para [0,1]
    Y_norm = (Y - Y.min(axis=0)) / (Y.max(axis=0) - Y.min(axis=0) + 1e-10)
    # Ordena pelo primeiro objetivo
    idx = np.argsort(Y_norm[:, 0])
    Y_sorted = Y_norm[idx]
    dists = np.linalg.norm(np.diff(Y_sorted, axis=0), axis=1)
    return np.std(dists)

def compute_igd(Y, ref_front):
    """Calcula IGD (Inverted Generational Distance)."""
    if len(Y) == 0 or len(ref_front) == 0:
        return np.inf
    igd = IGD(ref_front)
    return igd(Y)

# ============================================================================
# 3. FUNÇÃO DE ACTIVE LEARNING (comum para Baseline e Agente)
# ============================================================================
def run_active_learning(seed, strategy, config_params):
    """
    Executa o loop de AL para uma semente e estratégia ('baseline' ou 'agent').
    Retorna dicionário com histórico, dados finais, ações (se agente), etc.
    """

    N_ITER = config_params["n_iteracoes"]
    Q = config_params["lote"]
    bounds = config_params["bounds"]
    ref_point_phys = config_params["fixed_ref_point"]
    DIM = config_params["dim_continuous"]
    N_CAMADAS = config_params["n_camadas"]
    MATERIAL_NAMES = config_params["materials"]
    evaluate_batch_func = config_params["evaluate_batch_func"]
    sim_params = config_params["sim_params"]
    verbose = config_params.get("verbose", True)

    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    # Nome do diretório para esta execução
    subdir = os.path.join(OUT_DIR, strategy, f"seed_{seed}")
    os.makedirs(subdir, exist_ok=True)
    ckpt_file = os.path.join(CKPT_DIR, f"{strategy}_seed{seed}_checkpoint.npz")
    completion_file = os.path.join(subdir, "completion_manifest.json")

    # Uma seed completamente concluída não deve ser repetida após reiniciar o
    # lançador. O manifesto inclui o orçamento para não confundir resultados
    # legados de campanhas com configurações diferentes.
    if os.path.exists(completion_file):
        with open(completion_file, encoding="utf-8") as handle:
            completion = json.load(handle)
        evaluations_file = os.path.join(subdir, "all_evaluations.csv")
        pareto_file = os.path.join(subdir, "pareto_front.csv")
        history_file = os.path.join(subdir, "hv_history.csv")
        expected_rows = N_ITER * Q
        if (completion.get("n_iterations") == N_ITER
                and completion.get("batch_size") == Q
                and os.path.exists(evaluations_file)
                and len(pd.read_csv(evaluations_file)) == expected_rows
                and os.path.exists(pareto_file)
                and os.path.exists(history_file)):
            pareto = pd.read_csv(pareto_file)[
                ["dose_radial_msv_s", "dose_axial_msv_s", "peso_kg", "volume_m3"]
            ].to_numpy(float)
            history = pd.read_csv(history_file)["hv"].to_numpy(float).tolist()
            logger.info(f"   ✅ {strategy} seed {seed} já concluída; pulando via manifesto.")
            return {
                "strategy": strategy, "seed": seed, "hv_history": history,
                "pareto_Y": pareto, "pareto_X": np.array([]), "actions": [],
                "elapsed": 0.0,
            }
        logger.warning(f"Manifesto de conclusão inválido para {strategy} seed {seed}; retomando execução.")

    # Inicializar variáveis
    hv_history = []
    hv_fixo_history = []
    actions = []
    all_evaluations = []  # cada entrada: (iteration, X_fisico, Y_fisico)
    start_iter = 0
    X_norm = None
    Y_norm = None
    Y_mean = None
    Y_std = None
    ref_point_norm = None
    converted_to_double = False

    # Tentar carregar checkpoint
    if os.path.exists(ckpt_file):
        logger.info(f"🔄 Checkpoint encontrado para {strategy} seed {seed}. Retomando...")
        ckpt = load_checkpoint(ckpt_file)
        start_iter = ckpt["iteration"] + 1
        X_norm = ckpt["X_norm"]
        Y_norm = ckpt["Y_norm"]
        hv_history = ckpt["hv_history"]
        hv_fixo_history = ckpt.get("hv_fixo_history", [])
        
        # Converte Y_mean e Y_std de volta para tensores (caso sejam arrays NumPy)
        Y_mean = torch.tensor(ckpt["Y_mean"], dtype=torch.float64)
        Y_std = torch.tensor(ckpt["Y_std"], dtype=torch.float64)
        ref_point_norm = ckpt["ref_point_norm"]
        
        # Recalcular ref_point fixo a partir dos dados carregados
        ref_point_phys_t = ref_point_phys.clone().detach().to(torch.float64)
        ref_point_fixo_norm = (ref_point_phys_t - Y_mean.squeeze(0)) / Y_std.squeeze(0)
        ref_point_fixo_norm = ref_point_fixo_norm.unsqueeze(0)
        
        if strategy == "agent" and ckpt.get("actions"):
            actions = ckpt["actions"]
        all_evaluations = ckpt["evaluations"]
        logger.info(f"   Retomando da iteração {start_iter}/{N_ITER}")
    else:
        logger.info(f"🚀 Iniciando nova execução: {strategy} seed={seed}")
        X_orig, Y_phys = load_initial_data()
        # Normalizar Y
        Y_mean = Y_phys.mean(dim=0, keepdim=True)
        Y_std = Y_phys.std(dim=0, keepdim=True)
        Y_std = torch.clamp(Y_std, min=1e-8)
        Y_norm = (Y_phys - Y_mean) / Y_std
        # Normalizar ref_point
        ref_point_phys_t = ref_point_phys.clone().detach().to(Y_phys.dtype)
        ref_point_norm = (ref_point_phys_t - Y_mean.squeeze(0)) / Y_std.squeeze(0)
        ref_point_norm = ref_point_norm.unsqueeze(0)  # (1, n_obj)
        
        # Ponto de referência fixo (para comparação justa)
        ref_point_fixo_norm = ref_point_norm.clone()
        
        # Normalizar X
        X_norm = normalize(X_orig, bounds)
        start_iter = 0
        hv_history = []
        hv_fixo_history = []
        actions = []

    if start_iter >= N_ITER:
        logger.info(f"   ✅ {strategy} seed {seed} já concluída.")
        return {
            "strategy": strategy,
            "seed": seed,
            "hv_history": hv_history,
            "X_norm": X_norm.numpy(),
            "Y_norm": Y_norm.numpy(),
            "Y_mean": Y_mean.numpy(),
            "Y_std": Y_std.numpy(),
            "actions": actions,
            "elapsed": 0.0
        }

    start_time = time.time()
    DIM_TOTAL = DIM + N_CAMADAS
    stagnated_count = 0
    hv_prev = hv_history[-1] if hv_history else 0.0

    for it in range(start_iter, N_ITER):
        logger.info(f"   [{strategy}] Iteração {it+1}/{N_ITER} (seed={seed})")

        # 1. Treinar GP
        logger.info("      • Treinando GPs...")
        model = train_gp_model(X_norm, -Y_norm)

        # 2. Configurar aquisição (apenas ref_point é ajustado pelo agente; demais parâmetros fixos)
        logger.info("      • Configurando qLogNEHVI...")
        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([256]))
        try:
            acq = build_acquisition(model, ref_point_norm, X_norm, sampler)
        except Exception as e:
            logger.error(f"      ❌ Erro ao criar aquisição: {e}. Pulando iteração.")
            continue

        # 3. Otimizar aquisição
        logger.info("      • Otimizando aquisição...")
        candidates_norm = None
        dedupe = DEDUPE_CANDIDATES and Q == 1
        dedupe_rank = 0
        for attempt in range(3):
            try:
                candidates_norm, acq_vals = optimize_acqf(
                    acq_function=acq,
                    bounds=torch.tensor([[0.0]*DIM_TOTAL, [1.0]*DIM_TOTAL], dtype=torch.float64),
                    q=Q,
                    num_restarts=10,
                    raw_samples=256,
                    options={"batch_limit": 5, "maxiter": 30},
                    return_best_only=not dedupe
                )
                if dedupe:
                    candidates_norm, dedupe_rank = pick_unseen_candidate(candidates_norm, acq_vals, X_norm)
                break
            except OptimizationGradientError as e:
                logger.warning(f"      ⚠️ Gradiente NaN (tentativa {attempt+1})")
                if not converted_to_double:
                    logger.info("      🧮 Convertendo dados para float64 e tentando novamente...")
                    X_norm = X_norm.double()
                    Y_norm = Y_norm.double()
                    model = train_gp_model(X_norm, -Y_norm)
                    acq = build_acquisition(model, ref_point_norm, X_norm, sampler)
                    converted_to_double = True
                    continue
                else:
                    logger.error("      ❌ Gradiente persiste mesmo após conversão. Abortando iteração.")
                    break
        if candidates_norm is None:
            logger.warning(f"      ❌ Falha ao obter candidatos. Pulando iteração {it+1}.")
            continue

        # 4. Converter para espaço físico
        candidates = unnormalize(candidates_norm, bounds)
        candidates[:, DIM:] = torch.round(candidates[:, DIM:])
        candidates[:, DIM:] = torch.clamp(candidates[:, DIM:], 0, len(MATERIAL_NAMES)-1)

        # 5. Avaliar com OpenMC
        logger.info(f"      • Avaliando {Q} novos pontos no OpenMC...")
        new_configs = []
        for i in range(Q):
            th = candidates[i, :DIM].numpy().tolist()
            mats = candidates[i, DIM:].numpy().astype(int).tolist()
            new_configs.append((th, mats))
        eval_seeds = [openmc_seed_for(seed, it, i, Q) for i in range(Q)]

        try:
            Y_new_full = evaluate_batch_func(
                new_configs,
                output_base=os.path.join(OUT_DIR, f"temp_{strategy}_seed{seed}_iter{it+1}"),
                batches=sim_params["batches"],
                particles=sim_params["particles"],
                inactive=sim_params["inactive"],
                generate_plots=False,
                verbose=verbose,
                parallel=True,
                max_workers=sim_params["execution_workers"],
                openmc_threads=sim_params["openmc_threads"],
                random_seeds=eval_seeds,
                source_mode=sim_params["source_mode"],
                return_std=RECORD_TALLY_STD
            )
            Y_new_phys = Y_new_full[:, :4]
        except Exception as e:
            logger.error(f"      ❌ Erro ao avaliar lote: {e}")
            
            # ==== REMOVER PASTA TEMPORÁRIA MESMO EM CASO DE ERRO ====
            temp_dir = os.path.join(OUT_DIR, f"temp_{strategy}_seed{seed}_iter{it+1}")
            if os.path.exists(temp_dir):
                try:
                    shutil.rmtree(temp_dir)
                    logger.info(f"   🧹 Pasta temporária removida (após erro): {temp_dir}")
                except Exception as cleanup_error:
                    logger.warning(f"   ⚠️ Não foi possível remover pasta temporária: {cleanup_error}")
            continue

        # ===== REMOVER PASTA TEMPORÁRIA APÓS SUCESSO =====
        temp_dir = os.path.join(OUT_DIR, f"temp_{strategy}_seed{seed}_iter{it+1}")
        if os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
                logger.info(f"   🧹 Pasta temporária removida: {temp_dir}")
            except Exception as e:
                logger.warning(f"   ⚠️ Não foi possível remover pasta temporária: {e}")

        # ===== REGISTRO DE TODAS AS AVALIAÇÕES =====
        for i in range(Q):
            th = candidates[i, :DIM].numpy().tolist()
            mats = candidates[i, DIM:].numpy().astype(int).tolist()
            all_evaluations.append({
                "iteration": it,
                "seed": seed,
                "strategy": strategy,
                "x1": th[0], "x2": th[1], "x3": th[2],
                "x4": th[3], "x5": th[4], "x6": th[5],
                "mat1": mats[0], "mat2": mats[1], "mat3": mats[2],
                "mat4": mats[3], "mat5": mats[4], "mat6": mats[5],
                "dose_radial": Y_new_phys[i, 0],
                "dose_axial": Y_new_phys[i, 1],
                "peso_kg": Y_new_phys[i, 2],
                "volume_m3": Y_new_phys[i, 3],
                **({"dose_radial_std": Y_new_full[i, 4], "dose_axial_std": Y_new_full[i, 5]}
                   if RECORD_TALLY_STD else {}),
                **({"openmc_seed": eval_seeds[i]} if OPENMC_SEED_BASE is not None else {}),
                **({"dedupe_rank": dedupe_rank} if dedupe else {}),
            })
        # ==========================================
        
        # ===== VERIFICAÇÃO DE NaN =====
        if np.isnan(Y_new_phys).any():
            logger.warning("      ⚠️ Algumas simulações retornaram NaN. Pulando iteração.")
            continue

        if Y_new_phys.shape[1] != 4:
            logger.warning(f" ⚠️ Dimensão inesperada: {Y_new_phys.shape[1]} colunas (esperado 4). Pulando iteração.")
            continue
        # ==============================

        # 6. Normalizar novos valores
        Y_new_phys_t = torch.tensor(Y_new_phys, dtype=X_norm.dtype)
        Y_new_norm = (Y_new_phys_t - Y_mean) / Y_std

        # 7. Atualizar dados
        X_norm = torch.cat([X_norm, candidates_norm])
        Y_norm = torch.cat([Y_norm, Y_new_norm])

        # 8. Calcular HV e outras métricas
        pareto_mask = pareto_mask_min(Y_norm)
        if pareto_mask.sum() > 0:
            hv_val = compute_hypervolume(Y_norm[pareto_mask], ref_point_norm.squeeze(0).numpy())
        else:
            hv_val = 0.0
        hv_history.append(hv_val)
        logger.info(f"      → Hipervolume = {hv_val:.6f}")

        # Calcular HV de avaliação com referência física fixa. Este é o único
        # histórico adequado para comparar políticas quando o controlador muda
        # o ref_point usado internamente pela aquisição.
        if pareto_mask.sum() > 0:
            Y_phys_pareto = (Y_norm[pareto_mask] * Y_std + Y_mean).numpy()
            hv_fixo = compute_hypervolume(Y_phys_pareto, ref_point_phys.numpy())
        else:
            hv_fixo = 0.0
        hv_fixo_history.append(hv_fixo)

        # 9. AGENTE: Lógica de adaptação (somente se strategy == "agent")
        if strategy == "agent":
            # ========== CÁLCULO DE ESTADO DO AGENTE (CORRIGIDO) ==========
            if hv_prev == 0.0:
                # Se o HV anterior é zero, consideramos que houve melhoria
                # apenas se o HV atual for maior que zero.
                if hv_val > 0.0:
                    hv_improvement_rate = 1.0  # melhoria significativa (100%)
                else:
                    hv_improvement_rate = 0.0
            else:
                hv_improvement_rate = (hv_val - hv_prev) / hv_prev
            
            # Só conta estagnação se o HV for positivo e não melhorar mais que 1%
            if hv_val > 0 and hv_improvement_rate < 0.01:
                stagnated_count += 1
            else:
                stagnated_count = 0
            # ============================================================

            # Calcular spread
            Y_phys_pareto = (Y_norm[pareto_mask] * Y_std + Y_mean).numpy() if pareto_mask.sum() > 0 else np.array([])
            spread = compute_spread(Y_phys_pareto)

            # Calcular progresso por objetivo (usando a fronteira atual vs anterior)
            # Simplificado: comparar o mínimo de cada objetivo
            if pareto_mask.sum() > 1:
                min_prev = Y_norm[pareto_mask].min(dim=0)[0]
                # (não temos o anterior facilmente, mas podemos usar uma heurística)
            progress_per_objective = [0.0, 0.0]  # placeholder

            budget_remaining = (N_ITER - it) / N_ITER

            state = {
                "hv": hv_val,
                "hv_improvement_rate": hv_improvement_rate,
                "hv_stagnation": (hv_improvement_rate < 0.01) and (stagnated_count >= 3),
                "spread": spread,
                "budget_remaining": budget_remaining,
                "progress_per_objective": progress_per_objective,
                "correlation_matrix": np.eye(2)  # placeholder
            }

            logger.info(f"      → Estado: stagnation={state['hv_stagnation']}, spread={spread:.4f}, budget_rem={budget_remaining:.2f}")

            # Tomar decisão se estagnado
            if state["hv_stagnation"]:
                logger.info("      🧠 Agente detectou estagnação. Ajustando ref_point...")
                # Ação 1: ajustar ref_point
                old_ref = ref_point_norm.clone()
                # Reduzir componente(s) específico(s) se algum objetivo estagnou
                # Como temos apenas 2 objetivos, vamos reduzir ambos um pouco
                reduction_factor = 0.97  # reduzir 3%
                # Em minimização padronizada, multiplicar por 0.97 só contrai
                # (aproxima o ponto da média observada) se a coordenada for > 0.
                if (ref_point_norm <= 0).any():
                    logger.warning("      ⚠️ ref_point_norm tem coordenada <= 0; o fator 0.97 expande essa coordenada.")
                new_ref_norm = ref_point_norm * reduction_factor
                # Atualizar ref_point_norm
                ref_point_norm = new_ref_norm
                # Registrar ação
                action = {
                    "iteration": it,
                    "type": "ref_point",
                    "old_ref": old_ref.numpy().tolist(),
                    "new_ref": new_ref_norm.numpy().tolist(),
                    "reason": "Estagnação do HV por 3 iterações consecutivas",
                    "hv_before": hv_prev,
                    "hv_after": hv_val
                }
                actions.append(action)
                logger.info(f"      → ref_point ajustado de {old_ref.numpy()} para {new_ref_norm.numpy()}")

                # Ação 2: prune_baseline se spread baixo e orçamento crítico
                if spread < 0.1 and budget_remaining < 0.5:
                    logger.info("      🔪 Ativando prune_baseline (spread baixo e orçamento crítico)")
                    # Nota: o prune_baseline não é diretamente suportado no qLogNEHVI,
                    # mas podemos limitar o X_baseline para a aquisição.
                    # Aqui apenas registramos a ação.
                    action = {
                        "iteration": it,
                        "type": "prune_baseline",
                        "reason": "Spread baixo e orçamento crítico",
                        "description": "Ativado prune_baseline para focar em regiões promissoras"
                    }
                    actions.append(action)

                # Resetar contador de estagnação (já agimos)
                stagnated_count = 0

            # Critério de parada inteligente: se estagnação persistente e orçamento baixo
            if stagnated_count > 10 and budget_remaining < 0.1:
                logger.info(f"      🛑 Parada antecipada (estagnação prolongada e orçamento baixo)")
                break

            hv_prev = hv_val

        # 10. Salvar checkpoint (incluindo ações para o agente)
        save_checkpoint(
            it, X_norm, Y_norm, hv_history, hv_fixo_history,
            Y_mean.numpy(), Y_std.numpy(),
            ref_point_norm.numpy(),
            strategy, seed, ckpt_file,
            actions=actions if strategy == "agent" else None,
            evaluations=all_evaluations
        )
        logger.info(f"      💾 Checkpoint salvo (iteração {it+1})")

    elapsed = time.time() - start_time
    # Remover checkpoint após conclusão
    if os.path.exists(ckpt_file):
        os.remove(ckpt_file)
        logger.info(f"   🧹 Checkpoint removido para {strategy} seed {seed}")

    # Salvar resultados finais (HV history, Pareto front, ações)
    # HV history
    df_hv = pd.DataFrame({"iteration": range(1, len(hv_history)+1), "hv": hv_history})
    df_hv.to_csv(os.path.join(subdir, "hv_history.csv"), index=False)

    # Salvar HV com ref_point fixo
    if hv_fixo_history:
        df_hv_fixo = pd.DataFrame({"iteration": range(1, len(hv_fixo_history)+1), "hv_fixo": hv_fixo_history})
        df_hv_fixo.to_csv(os.path.join(subdir, "hv_fixed_reference_history.csv"), index=False)

    # Pareto front (físico)
    pareto_mask = pareto_mask_min(Y_norm)
    if pareto_mask.sum() > 0:
        X_pareto = X_norm[pareto_mask].numpy()
        Y_pareto_norm = Y_norm[pareto_mask].numpy()
        Y_pareto = Y_pareto_norm * Y_std.numpy() + Y_mean.numpy()
        # Criar DataFrame com X e Y
        columns = [f"x{i+1}" for i in range(DIM)] + [f"mat{i+1}" for i in range(N_CAMADAS)] + ["dose_radial_msv_s", "dose_axial_msv_s", "peso_kg", "volume_m3"]
        df_pareto = pd.DataFrame(np.concatenate([X_pareto, Y_pareto], axis=1), columns=columns)
        df_pareto.to_csv(os.path.join(subdir, "pareto_front.csv"), index=False)

    # Ações do agente
    if strategy == "agent" and actions:
        df_actions = pd.DataFrame(actions)
        df_actions.to_csv(os.path.join(subdir, "agent_actions.csv"), index=False)

    # ===== SALVAR TODAS AS AVALIAÇÕES =====
    df_all = pd.DataFrame(all_evaluations)
    if not df_all.empty:
        df_all.to_csv(os.path.join(subdir, "all_evaluations.csv"), index=False)
    # =======================================

    with open(completion_file, "w", encoding="utf-8") as handle:
        json.dump({
            "strategy": strategy,
            "seed": seed,
            "n_iterations": N_ITER,
            "batch_size": Q,
            "n_new_evaluations": len(all_evaluations),
            "sim_params": config_params["sim_params"],
        }, handle, indent=2)
    
    logger.info(f"   ✅ {strategy} seed {seed} concluída em {elapsed:.1f}s")
    return {
        "strategy": strategy,
        "seed": seed,
        "hv_history": hv_history,
        "X_norm": X_norm.numpy(),
        "Y_norm": Y_norm.numpy(),
        "Y_mean": Y_mean.numpy(),
        "Y_std": Y_std.numpy(),
        "pareto_X": X_pareto if pareto_mask.sum() > 0 else np.array([]),
        "pareto_Y": Y_pareto if pareto_mask.sum() > 0 else np.array([]),
        "actions": actions,
        "elapsed": elapsed
    }

def generate_debug_report(strategies, seeds, out_dir, logger, start_time, sim_params, N_INICIAL, N_ITERACOES, LOTE, all_results=None):
    """
    Gera relatório de debug automático e um arquivo summary_report.txt
    com todas as métricas consolidadas.
    
    Melhorias implementadas:
    1. Doses individuais por iteração (média, min, max)
    2. Comparação de tempos por estratégia
    3. Versão do OpenMC e dependências principais
    4. Tamanho dos arquivos de checkpoint
    5. Estatísticas detalhadas da fronteira por iteração
    """
    import subprocess
    import glob
    
    logger.info("\n" + "="*80)
    logger.info("🔍 AUTOMATED DEBUG REPORT")
    logger.info("="*80)

    # 1. Verificação de arquivos
    logger.info("\n📁 VERIFICANDO ARQUIVOS GERADOS:")
    all_ok = True
    for strat in strategies:
        for seed in seeds:
            subdir = os.path.join(out_dir, strat, f"seed_{seed}")
            hv_file = os.path.join(subdir, "hv_history.csv")
            pf_file = os.path.join(subdir, "pareto_front.csv")
            actions_file = os.path.join(subdir, "agent_actions.csv")

            hv_ok = os.path.exists(hv_file)
            pf_ok = os.path.exists(pf_file)
            status_hv = "✅" if hv_ok else "❌"
            status_pf = "✅" if pf_ok else "❌"
            logger.info(f"   {strat.capitalize()} seed {seed}: HV {status_hv} | Pareto {status_pf}")
            if strat == "agent":
                actions_ok = os.path.exists(actions_file)
                status_act = "✅" if actions_ok else "❌"
                logger.info(f"      → Ações do agente: {status_act}")
                if not hv_ok or not pf_ok:
                    all_ok = False

    # 2. Carregar métricas finais (metrics_final.csv)
    metrics_file = os.path.join(out_dir, "metrics_final.csv")
    df_metrics = pd.read_csv(metrics_file) if os.path.exists(metrics_file) else None

    # =====================================================================
    # 10. ESTATÍSTICAS DE TODAS AS AVALIAÇÕES (por iteração)
    # =====================================================================
    logger.info("\n📊 PROCESSANDO ESTATÍSTICAS DE TODAS AS AVALIAÇÕES...")

    for strat in strategies:
        for seed in seeds:
            all_eval_file = os.path.join(out_dir, strat, f"seed_{seed}", "all_evaluations.csv")
            if os.path.exists(all_eval_file):
                df_all = pd.read_csv(all_eval_file)
                if not df_all.empty:
                    # Calcula estatísticas por iteração
                    stats_by_iter = df_all.groupby('iteration').agg({
                        'dose_radial': ['mean', 'std', 'min', 'max', 'count'],
                        'dose_axial': ['mean', 'std', 'min', 'max'],
                        'peso_kg': ['mean'],
                        'volume_m3': ['mean']
                    }).reset_index()
                    
                    # Achata os nomes das colunas
                    stats_by_iter.columns = [
                        'iteration',
                        'dose_radial_mean', 'dose_radial_std', 'dose_radial_min', 'dose_radial_max', 'n_points',
                        'dose_axial_mean', 'dose_axial_std', 'dose_axial_min', 'dose_axial_max',
                        'peso_mean', 'volume_mean'
                    ]
                    
                    # Salva o resumo como CSV
                    stats_file = os.path.join(out_dir, strat, f"seed_{seed}", "evaluation_stats.csv")
                    stats_by_iter.to_csv(stats_file, index=False)
                    logger.info(f"   ✅ Estatísticas salvas em: {stats_file}")
                    
                    # Adiciona ao relatório (apenas os valores médios de dose radial e axial)
                    # Isso será feito depois na construção do report_lines
                else:
                    logger.warning(f"   ⚠️ all_evaluations.csv vazio para {strat} seed {seed}")
            else:
                logger.warning(f"   ⚠️ all_evaluations.csv não encontrado para {strat} seed {seed}")
    
    # 3. Carregar curvas de convergência
    hv_curves = {}
    for strat in strategies:
        curve_file = os.path.join(out_dir, f"hv_convergence_{strat}.csv")
        if os.path.exists(curve_file):
            df = pd.read_csv(curve_file)
            hv_curves[strat] = df

    # 4. Ações do agente
    agent_actions_found = False
    all_actions = []
    for strat in strategies:
        if strat != "agent":
            continue
        for seed in seeds:
            subdir = os.path.join(out_dir, strat, f"seed_{seed}")
            actions_file = os.path.join(subdir, "agent_actions.csv")
            if os.path.exists(actions_file):
                agent_actions_found = True
                df_actions = pd.read_csv(actions_file)
                all_actions.append(df_actions)

    # 5. Estatísticas das fronteiras (doses, peso, volume) - POR ESTRATÉGIA
    pareto_stats = {}
    for strat in strategies:
        Y_all = []
        for seed in seeds:
            pf_file = os.path.join(out_dir, strat, f"seed_{seed}", "pareto_front.csv")
            if os.path.exists(pf_file):
                df = pd.read_csv(pf_file)
                if not df.empty and "dose_radial_msv_s" in df.columns:
                    Y_all.append(df[["dose_radial_msv_s", "dose_axial_msv_s", "peso_kg", "volume_m3"]].values)
        if Y_all:
            Y_all = np.vstack(Y_all)
            pareto_stats[strat] = {
                "n_points": len(Y_all),
                "dose_radial": (Y_all[:,0].min(), Y_all[:,0].max(), Y_all[:,0].mean(), np.std(Y_all[:,0])),
                "dose_axial": (Y_all[:,1].min(), Y_all[:,1].max(), Y_all[:,1].mean(), np.std(Y_all[:,1])),
                "peso_kg": (Y_all[:,2].min(), Y_all[:,2].max(), Y_all[:,2].mean(), np.std(Y_all[:,2])),
                "volume_m3": (Y_all[:,3].min(), Y_all[:,3].max(), Y_all[:,3].mean(), np.std(Y_all[:,3]))
            }

    # 6. Doses por iteração (extraídas dos pareto_front individuais)
    doses_by_iteration = {}
    for strat in strategies:
        doses_list = []
        for seed in seeds:
            pf_file = os.path.join(out_dir, strat, f"seed_{seed}", "pareto_front.csv")
            if os.path.exists(pf_file):
                df = pd.read_csv(pf_file)
                if not df.empty and "dose_radial_msv_s" in df.columns:
                    # Pega a média das doses na fronteira (como proxy da iteração)
                    doses_list.append(df["dose_radial_msv_s"].mean())
        if doses_list:
            doses_by_iteration[strat] = {
                "mean": np.mean(doses_list),
                "std": np.std(doses_list),
                "min": np.min(doses_list),
                "max": np.max(doses_list)
            }

    # =====================================================================
    # 7. TEMPOS POR ESTRATÉGIA (agregados dos resultados)
    # =====================================================================
    strategy_times = {}
    for strat in strategies:
        # all_results deve ser passado como argumento para a função
        # Se você já passou all_results, use-o; senão, crie um placeholder
        if all_results is not None and strat in all_results:
            times = [res["elapsed"] for res in all_results[strat] if res["elapsed"] > 0]
            if times:
                strategy_times[strat] = {
                    "total": sum(times),
                    "mean": np.mean(times),
                    "std": np.std(times)
                }

    # =====================================================================
    # 8. ITERAÇÕES EFETIVAS (especialmente para o agente, que pode parar antes)
    # =====================================================================
    effective_iters = {}
    if all_results is not None:
        for strat in strategies:
            if strat in all_results:
                iters = [len(res["hv_history"]) for res in all_results[strat] if res["hv_history"]]
                if iters:
                    effective_iters[strat] = {
                        "mean": np.mean(iters),
                        "min": np.min(iters),
                        "max": np.max(iters)
                    }
    
    # 9. Gerar gráfico de convergência
    logger.info("\n📈 GERANDO GRÁFICO DE CONVERGÊNCIA DO HV...")
    try:
        plt.figure(figsize=(10, 6))
        has_data = False
        for strat in strategies:
            if strat in hv_curves:
                df = hv_curves[strat]
                if 'iteration' in df.columns and 'hv_mean' in df.columns:
                    plt.plot(df['iteration'], df['hv_mean'], label=strat.capitalize(), linewidth=2)
                    if 'hv_std' in df.columns:
                        plt.fill_between(df['iteration'],
                                         df['hv_mean'] - df['hv_std'],
                                         df['hv_mean'] + df['hv_std'],
                                         alpha=0.2)
                    has_data = True
        if has_data:
            plt.xlabel('Iteração', fontsize=12)
            plt.ylabel('Hipervolume (HV)', fontsize=12)
            plt.legend(fontsize=12)
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.title('Comparação da Convergência do Hipervolume', fontsize=14)
            plot_path = os.path.join(out_dir, 'hv_convergence_comparison.png')
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            logger.info(f"   ✅ Gráfico salvo em: {plot_path}")
            plt.close()
        else:
            logger.warning("   ⚠️ Nenhum dado de convergência encontrado.")
    except Exception as e:
        logger.warning(f"   ⚠️ Erro ao gerar gráfico: {e}")

    # 10. Tamanho dos checkpoints
    checkpoint_size = 0
    checkpoint_files = glob.glob(os.path.join(out_dir, "checkpoints", "*.npz"))
    for f in checkpoint_files:
        checkpoint_size += os.path.getsize(f)
    checkpoint_size_mb = checkpoint_size / (1024 * 1024)

    # 11. Versão do OpenMC e dependências
    openmc_version = "N/A"
    try:
        result = subprocess.run(["openmc", "--version"], capture_output=True, text=True, timeout=5)
        openmc_version = result.stdout.strip().split('\n')[0] if result.stdout else "N/A"
    except Exception:
        openmc_version = "Não disponível (openmc não encontrado no PATH)"

    # 13. Relatório resumido (summary_report.txt)
    logger.info("\n📝 GERANDO RELATÓRIO RESUMIDO (summary_report.txt)...")
    report_lines = []
    report_lines.append("="*80)
    report_lines.append(f"RELATÓRIO DE EXECUÇÃO - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("="*80)
    report_lines.append("")
    report_lines.append(f"Estratégias executadas: {strategies}")
    report_lines.append(f"Sementes: {seeds}")
    report_lines.append(f"Diretório de saída: {out_dir}")
    report_lines.append("")
    report_lines.append("--- PARÂMETROS GLOBAIS ---")
    report_lines.append(f"N_INICIAL = {N_INICIAL}")
    report_lines.append(f"N_ITERACOES = {N_ITERACOES}")
    report_lines.append(f"LOTE = {LOTE}")
    report_lines.append(f"particles = {sim_params.get('particles', 'N/A')}")
    report_lines.append(f"batches = {sim_params.get('batches', 'N/A')}")
    report_lines.append(f"inactive = {sim_params.get('inactive', 'N/A')}")
    report_lines.append("")
    report_lines.append("--- VERSÃO DO OPENMC E DEPENDÊNCIAS ---")
    report_lines.append(f"OpenMC: {openmc_version}")
    report_lines.append("Dependências principais (pip list):")
    try:
        result = subprocess.run(["pip", "list", "--format=freeze"], capture_output=True, text=True, timeout=10)
        deps = result.stdout.strip().split('\n')
        # Filtra apenas as principais
        key_deps = ["botorch", "gpytorch", "torch", "pymoo", "scipy", "numpy", "pandas", "matplotlib"]
        for dep in deps:
            for key in key_deps:
                if dep.lower().startswith(key.lower()):
                    report_lines.append(f"  {dep}")
                    break
    except Exception:
        report_lines.append("  Não foi possível listar dependências")
    report_lines.append("")

    # Métricas finais
    if df_metrics is not None and not df_metrics.empty:
        report_lines.append("--- MÉTRICAS FINAIS POR ESTRATÉGIA ---")
        for strat in strategies:
            df_strat = df_metrics[df_metrics["strategy"] == strat]
            if not df_strat.empty:
                hv_mean = df_strat["hv_final"].mean()
                hv_std = df_strat["hv_final"].std()
                igd_mean = df_strat["igd"].mean()
                spread_mean = df_strat["spread"].mean()
                report_lines.append(f"\n{strat.upper()}:")
                report_lines.append(f"  HV_final: {hv_mean:.6f} ± {hv_std:.6f}")
                report_lines.append(f"  IGD: {igd_mean:.6f}")
                report_lines.append(f"  Spread: {spread_mean:.6f}")

        report_lines.append(
            "\n--- INFERÊNCIA CONFIRMATÓRIA ---\n"
            "Execute analyze_article1_confirmatory.py; o resumo do orquestrador "
            "não realiza teste estatístico."
        )

    # =====================================================================
    # ESTATÍSTICAS DA FRONTEIRA DE PARETO (valores físicos)
    # =====================================================================
    if pareto_stats:
        report_lines.append("\n--- ESTATÍSTICAS DA FRONTEIRA DE PARETO (valores físicos) ---")
        for strat, stats in pareto_stats.items():
            report_lines.append(f"\n{strat.upper()}: {stats['n_points']} pontos")
            rad_min, rad_max, rad_mean, rad_std = stats["dose_radial"]
            ax_min, ax_max, ax_mean, ax_std = stats["dose_axial"]
            peso_min, peso_max, peso_mean, peso_std = stats["peso_kg"]
            vol_min, vol_max, vol_mean, vol_std = stats["volume_m3"]
            report_lines.append(f"  dose_radial (mSv/s) : min={rad_min:.2e}, max={rad_max:.2e}, média={rad_mean:.2e} ± {rad_std:.2e}")
            report_lines.append(f"  dose_axial (mSv/s)  : min={ax_min:.2e}, max={ax_max:.2e}, média={ax_mean:.2e} ± {ax_std:.2e}")
            report_lines.append(f"  peso (kg)           : min={peso_min:.2f}, max={peso_max:.2f}, média={peso_mean:.2f} ± {peso_std:.2f}")
            report_lines.append(f"  volume (m³)         : min={vol_min:.2f}, max={vol_max:.2f}, média={vol_mean:.2f} ± {vol_std:.2f}")

    # =====================================================================
    # ESTATÍSTICAS DE TODAS AS AVALIAÇÕES (média por iteração)
    # =====================================================================
    report_lines.append("\n--- ESTATÍSTICAS DE TODAS AS AVALIAÇÕES (média por iteração) ---")
    for strat in strategies:
        for seed in seeds:
            stats_file = os.path.join(out_dir, strat, f"seed_{seed}", "evaluation_stats.csv")
            if os.path.exists(stats_file):
                df_stats = pd.read_csv(stats_file)
                if not df_stats.empty:
                    report_lines.append(f"\n{strat.upper()} seed {seed}:")
                    cols = ['iteration', 'dose_radial_mean', 'dose_axial_mean', 'n_points']
                    report_lines.append(df_stats[cols].to_string(index=False))
                else:
                    report_lines.append(f"\n{strat.upper()} seed {seed}: Nenhuma avaliação registrada.")
            else:
                report_lines.append(f"\n{strat.upper()} seed {seed}: Arquivo de estatísticas não encontrado.")
                
        for strat, stats in pareto_stats.items():
            report_lines.append(f"\n{strat.upper()}: {stats['n_points']} pontos")
            rad_min, rad_max, rad_mean, rad_std = stats["dose_radial"]
            ax_min, ax_max, ax_mean, ax_std = stats["dose_axial"]
            peso_min, peso_max, peso_mean, peso_std = stats["peso_kg"]
            vol_min, vol_max, vol_mean, vol_std = stats["volume_m3"]
            report_lines.append(f"  dose_radial (mSv/s) : min={rad_min:.2e}, max={rad_max:.2e}, média={rad_mean:.2e} ± {rad_std:.2e}")
            report_lines.append(f"  dose_axial (mSv/s)  : min={ax_min:.2e}, max={ax_max:.2e}, média={ax_mean:.2e} ± {ax_std:.2e}")
            report_lines.append(f"  peso (kg)           : min={peso_min:.2f}, max={peso_max:.2f}, média={peso_mean:.2f} ± {peso_std:.2f}")
            report_lines.append(f"  volume (m³)         : min={vol_min:.2f}, max={vol_max:.2f}, média={vol_mean:.2f} ± {vol_std:.2f}")

    # Doses por iteração (resumo)
    if doses_by_iteration:
        report_lines.append("\n--- RESUMO DAS DOSES POR ITERAÇÃO (média da fronteira) ---")
        for strat, stats in doses_by_iteration.items():
            report_lines.append(f"\n{strat.upper()}:")
            report_lines.append(f"  dose_radial média: {stats['mean']:.2e} ± {stats['std']:.2e}")
            report_lines.append(f"  dose_radial min/max: {stats['min']:.2e} / {stats['max']:.2e}")

    # Ações do agente
    if agent_actions_found:
        total_actions = sum(len(df) for df in all_actions)
        report_lines.append(f"\n--- AÇÕES DO AGENTE ---")
        report_lines.append(f"Total de ações registradas: {total_actions}")
        all_types = pd.concat(all_actions)["type"].value_counts() if all_actions else {}
        for typ, count in all_types.items():
            report_lines.append(f"  {typ}: {count}")
        if total_actions > 0:
            report_lines.append("\nÚltimas ações (até 5):")
            last_actions = pd.concat(all_actions).tail(5)
            for idx, row in last_actions.iterrows():
                report_lines.append(f"  it={row['iteration']}, tipo={row['type']}, razão={row.get('reason', 'N/A')[:50]}...")
    else:
        report_lines.append("\n--- AÇÕES DO AGENTE ---")
        report_lines.append("Nenhuma ação registrada (estagnação não detectada).")

    # Tamanho dos checkpoints
    report_lines.append(f"\n--- CHECKPOINTS ---")
    report_lines.append(f"Tamanho total dos checkpoints: {checkpoint_size_mb:.2f} MB")
    if checkpoint_size_mb > 0:
        report_lines.append(f"Número de arquivos de checkpoint: {len(checkpoint_files)}")

    # Tempo total
    if start_time is not None:
        elapsed = time.time() - start_time
        report_lines.append(f"\n--- TEMPO DE EXECUÇÃO ---")
        report_lines.append(f"Tempo total: {elapsed/60:.2f} minutos ({elapsed:.2f} segundos)")
        # Estimativa de tempo por simulação (se disponível)
        total_simulations = N_INICIAL + N_ITERACOES * LOTE * len(seeds) * len(strategies)
        if total_simulations > 0:
            avg_time_per_sim = elapsed / total_simulations
            report_lines.append(f"Tempo médio por simulação: {avg_time_per_sim:.2f} segundos")

    # Tempos por estratégia (se disponíveis)
    if strategy_times:
        report_lines.append("\n--- TEMPO POR ESTRATÉGIA ---")
        for strat, stats in strategy_times.items():
            report_lines.append(f"{strat.upper()}: total={stats['total']/60:.2f} min, "
                                f"média={stats['mean']/60:.2f} min ± {stats['std']/60:.2f}")
    
    # Salvar relatório
    report_path = os.path.join(out_dir, "summary_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    logger.info(f"   ✅ Relatório salvo em: {report_path}")

    # Exibir no console apenas as partes mais importantes
    logger.info("\n📋 RESUMO RÁPIDO (veja detalhes no summary_report.txt):")
    if df_metrics is not None:
        for strat in strategies:
            df_strat = df_metrics[df_metrics["strategy"] == strat]
            if not df_strat.empty:
                hv_mean = df_strat["hv_final"].mean()
                hv_std = df_strat["hv_final"].std()
                logger.info(f"   {strat}: HV = {hv_mean:.6f} ± {hv_std:.6f}")
    logger.info(f"   Relatório completo salvo em: {report_path}")
    logger.info(f"   Tamanho dos checkpoints: {checkpoint_size_mb:.2f} MB")
    if start_time is not None:
        elapsed = time.time() - start_time
        logger.info(f"   Tempo total: {elapsed/60:.2f} minutos")

    logger.info("="*80 + "\n")

# ============================================================================
# 4. FUNÇÃO PRINCIPAL
# ============================================================================
def main():

    start_time = time.time()

    import argparse
    parser = argparse.ArgumentParser(description="Orquestrador MOBO para blindagem de microrreatores")
    parser.add_argument(
        '--strategy',
        type=str,
        choices=['baseline', 'agent', 'both'],
        default='both',
        help='Estratégia a executar: baseline, agent, ou both (padrão: both)'
    )
    parser.add_argument(
        '--test',
        action='store_true',
        help='Modo de teste: usa 5 iterações, 1 semente e parâmetros OpenMC reduzidos.'
    )
    parser.add_argument('--seed-start', type=int, default=None,
                        help='Primeira seed da campanha; sobrescreve seed_inicial para esta execução.')
    parser.add_argument('--n-repetitions', type=int, default=None,
                        help='Número de seeds consecutivas a executar; sobrescreve n_repeticoes.')
    parser.add_argument('--execution-workers', type=int, default=3,
                        help='Simulações OpenMC concorrentes por lote (padrão: 3).')
    parser.add_argument('--openmc-threads', type=int, default=8,
                        help='Threads OpenMC por simulação concorrente (padrão: 8).')
    parser.add_argument('--initial-results', type=str, default=None,
                        help='CSV do DOE inicial; sobrescreve o arquivo histórico padrão.')
    args = parser.parse_args()

    logger.info("="*80)
    logger.info("ORQUESTRADOR MOBO - BASELINE vs AGENTE")
    logger.info("="*80)

    # Verificar importação
    try:
        from simulate_reutilizavel import evaluate_batch
        logger.info("✅ Módulo 'simulate_reutilizavel' importado com sucesso.")
    except ImportError as e:
        logger.error(f"❌ Erro ao importar 'simulate_reutilizavel': {e}")
        sys.exit(1)

    # Modo de teste: sobrescreve parâmetros globais
    if args.test:
        logger.info("🧪 MODO DE TESTE ATIVADO – parâmetros reduzidos para validação de fluxo.")
        global N_ITERACOES, N_REPETICOES, SEED_INICIAL
        N_ITERACOES = 5
        N_REPETICOES = 1
    if args.seed_start is not None:
        SEED_INICIAL = args.seed_start
    if args.initial_results is not None:
        global INITIAL_RESULTS_CSV
        INITIAL_RESULTS_CSV = os.path.abspath(args.initial_results)
    if args.n_repetitions is not None:
        if args.n_repetitions < 1:
            parser.error('--n-repetitions must be at least 1')
        N_REPETICOES = args.n_repetitions
    if args.execution_workers < 1 or args.openmc_threads < 1:
        parser.error('--execution-workers e --openmc-threads devem ser pelo menos 1')
    if args.execution_workers * args.openmc_threads > (os.cpu_count() or 1):
        logger.warning(
            "A configuração solicita mais threads OpenMC que CPUs visíveis "
            "ao container; isso pode reduzir o throughput."
        )

    # Parâmetros de simulação (usados no evaluate_batch)
    if args.test:
        sim_params = {
            "batches": 20,
            "particles": 1000000,
            "inactive": 5,
            "source_mode": TRANSPORT_SOURCE_MODE,
            "execution_workers": args.execution_workers,
            "openmc_threads": args.openmc_threads
        }
    else:
        if TRANSPORT_INACTIVE is None:
            parser.error("transport.inactive = null no config: fixe os batches inativos com o "
                         "resultado de diagnose_article1_convergence.py antes da campanha.")
        sim_params = {
            "batches": int(TRANSPORT.get("batches", 100)),
            "particles": int(TRANSPORT.get("particles", 1000000)),
            "inactive": int(TRANSPORT_INACTIVE),
            "source_mode": TRANSPORT_SOURCE_MODE,
            "execution_workers": args.execution_workers,
            "openmc_threads": args.openmc_threads
        }
    sim_params.update(openmc_seed_base=OPENMC_SEED_BASE, dedupe_candidates=DEDUPE_CANDIDATES,
                      record_tally_std=RECORD_TALLY_STD, protocol_version=config.get("protocol_version"))

    # Parâmetros para o AL (o restante permanece igual)
    config_params = {
        "n_iteracoes": N_ITERACOES,
        "lote": LOTE,
        "bounds": bounds,
        "fixed_ref_point": FIXED_REF_POINT,
        "dim_continuous": DIM,
        "n_camadas": N_CAMADAS,
        "materials": MATERIAL_NAMES,
        "evaluate_batch_func": evaluate_batch,
        "sim_params": sim_params
    }

    # Gerar sementes (se for teste, apenas uma)
    seeds = [SEED_INICIAL + i for i in range(N_REPETICOES)]

    # Define quais estratégias rodar com base no argumento passado
    if args.strategy == 'both':
        strategies = ["baseline", "agent"]
    else:
        strategies = [args.strategy]

    logger.info(f"🎯 Estratégias selecionadas: {strategies}")

    # Dicionário para armazenar todos os resultados
    all_results = {strat: [] for strat in strategies}

    # Executar pares completos antes de passar à próxima seed. Isso reduz o
    # risco de uma queda deixar uma campanha longa sem o método pareado.
    for seed in seeds:
        logger.info(f"\n{'='*60}")
        logger.info(f"Seed pareada: {seed}")
        logger.info(f"{'='*60}")
        for strategy in strategies:
            logger.info(f"Estratégia: {strategy.upper()}")
            logger.info(f"\n--- Seed {seed} ---")
            result = run_active_learning(seed, strategy, config_params)
            all_results[strategy].append(result)

    # ========================================================================
    # PÓS-PROCESSAMENTO CONSOLIDADO
    # ========================================================================
    logger.info("\n" + "="*80)
    logger.info("PÓS-PROCESSAMENTO E MÉTRICAS FINAIS")
    logger.info("="*80)

    # 1. Unificar fronteiras para obter referência (união de todas as sementes e estratégias)
    all_pareto_Y = []
    for strat in strategies:
        for res in all_results[strat]:
            if res["pareto_Y"].size > 0:
                all_pareto_Y.append(res["pareto_Y"])
    if all_pareto_Y:
        unified_Y = np.vstack(all_pareto_Y)
        unified_pareto_mask = pareto_mask_min(torch.tensor(unified_Y, dtype=torch.float64))
        unified_front = unified_Y[unified_pareto_mask.numpy()]
    else:
        unified_front = np.array([])
    logger.info(f"Fronteira unificada: {len(unified_front)} pontos")

    # 2. Calcular métricas para cada semente
    metrics_list = []
    for strat in strategies:
        for res in all_results[strat]:
            seed = res["seed"]
            Y = res["pareto_Y"]
            if Y.size == 0:
                hv = 0.0
                igd = np.inf
                spread = 0.0
            else:
                # HV usando o ref_point físico (não normalizado)
                ref_phys = FIXED_REF_POINT.numpy().flatten()
                hv = compute_hypervolume(Y, ref_phys)
                # IGD em relação à fronteira unificada
                if unified_front.size > 0:
                    igd = compute_igd(Y, unified_front)
                else:
                    igd = np.inf
                spread = compute_spread(Y)
            metrics_list.append({
                "strategy": strat,
                "seed": seed,
                "hv_final": hv,
                "igd": igd,
                "spread": spread
            })

    df_metrics = pd.DataFrame(metrics_list)
    df_metrics.to_csv(os.path.join(OUT_DIR, "metrics_final.csv"), index=False)
    logger.info("📊 Métricas finais salvas em metrics_final.csv")

    # 3. HV convergence (média e desvio por estratégia)
    hv_curves = {}
    for strat in strategies:
        hv_matrix = np.array([res["hv_history"] for res in all_results[strat]])
        if hv_matrix.size > 0:
            hv_mean = np.mean(hv_matrix, axis=0)
            hv_std = np.std(hv_matrix, axis=0)
            hv_curves[strat] = (hv_mean, hv_std)
            df_hv_curve = pd.DataFrame({
                "iteration": range(1, len(hv_mean)+1),
                "hv_mean": hv_mean,
                "hv_std": hv_std
            })
            df_hv_curve.to_csv(os.path.join(OUT_DIR, f"hv_convergence_{strat}.csv"), index=False)
            logger.info(f"📈 Curva de convergência {strat} salva.")

    # 4. Inferência é feita apenas no pós-processador independente, que
    # reconstrói AUC-HV com referência física e preserva o pareamento por seed.
    logger.info(
        "\n📊 Inferência confirmatória não é calculada no orquestrador; "
        "execute analyze_article1_confirmatory.py após completar todas as seeds."
    )

    # 5. Sample Efficiency (95% do HV máximo unificado)
    # Calcular HV máximo da fronteira unificada
    if unified_front.size > 0:
        hv_max = compute_hypervolume(unified_front, FIXED_REF_POINT.numpy().flatten())
        if hv_max > 0:
            threshold = 0.95 * hv_max
            logger.info(f"\n🎯 HV máximo unificado: {hv_max:.6f} (95% = {threshold:.6f})")

            # Para cada estratégia, interpolar o número de simulações para atingir threshold
            for strat in strategies:
                n_sim_list = []
                for res in all_results[strat]:
                    hv_hist = np.array(res["hv_history"])
                    # Pular se não houver histórico (segurança)
                    if len(hv_hist) == 0:
                        continue
                    # Se já atingiu o threshold no final, interpola
                    if hv_hist[-1] >= threshold:
                        # Encontrar primeira iteração onde HV >= threshold
                        idx = np.where(hv_hist >= threshold)[0][0]
                        n_sim = N_INICIAL + (idx + 1) * LOTE  # +1 porque iteração começa em 0
                    else:
                        n_sim = N_INICIAL + N_ITERACOES * LOTE  # não atingiu
                    n_sim_list.append(n_sim)
                if n_sim_list:
                    n_sim_mean = np.mean(n_sim_list)
                    n_sim_std = np.std(n_sim_list)
                    logger.info(f"   {strat}: N_sim médio = {n_sim_mean:.1f} ± {n_sim_std:.1f}")
        else:
            logger.warning("⚠️ HV máximo é zero. Sample efficiency não pode ser calculada.")
    else:
        logger.warning("⚠️ Fronteira unificada vazia. Sample efficiency não pode ser calculada.")

    # ========================================================================
    # DEBUG AUTOMÁTICO (verificação de arquivos, ações do agente, gráficos)
    # ========================================================================
    generate_debug_report(strategies, seeds, OUT_DIR, logger, start_time, sim_params,
                      N_INICIAL, N_ITERACOES, LOTE, all_results)
    
    # 6. Resumo final
    logger.info("\n" + "="*80)
    logger.info("📊 RESUMO FINAL")
    logger.info("="*80)
    logger.info(f"Total de iterações: {N_ITERACOES}")
    logger.info(f"Pontos por iteração: {LOTE}")
    logger.info(f"Total de avaliações: {N_INICIAL + N_ITERACOES * LOTE}")
    logger.info(f"Número de sementes: {N_REPETICOES}")
    logger.info(f"Tamanho da fronteira unificada: {len(unified_front)}")
    logger.info("="*80)

if __name__ == "__main__":
    main()
