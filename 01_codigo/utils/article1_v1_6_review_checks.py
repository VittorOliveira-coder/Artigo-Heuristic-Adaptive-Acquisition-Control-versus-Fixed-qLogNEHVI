#!/usr/bin/env python3
"""Verificações da revisão técnica do Artigo 1 (protocolo v1.6).

Reproduz, apenas a partir de arquivos já existentes (sem novo transporte), os
números citados na revisão de 2026-11-12:

  1. Composição efetiva dos materiais de blindagem no OpenMC. O simulador chama
     ``Material.add_nuclide(nuc, valor)`` sem ``percent_type``; no OpenMC
     0.15.3 o padrão é ``'ao'`` (fração atômica), embora a Tabela de materiais
     declare frações mássicas. Compara-se a composição pretendida com a usada.
  2. Fator kappa da Eq. (kappa) para nu-barra em [2,40; 2,50].
  3. Ponto de referência padronizado r~0 (comum a todas as sementes) e após
     4 e 5 contrações, comparado com o maior valor padronizado dos dados iniciais.
  4. Inferência pareada: média, IC t de 95% e 90%, troca de sinais exata, e
     sensibilidade (MDE e poder do teste de troca de sinais por simulação,
     usando o desvio padrão observado das diferenças; análise de sensibilidade,
     não "poder observado").
  5. Indicador indireto de busca não guiada: ganho de hipervolume ao acrescentar
     20 pontos de Sobol a subconjuntos aleatórios de 30 dos 50 projetos iniciais.
  6. Ordem de grandeza da taxa de dose absoluta dos projetos FV1–FV4 (kappa*D).

Uso (a partir da raiz do repositório):
    python3 01_codigo/utils/article1_v1_6_review_checks.py
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "02_dados" / "resultados_mobo"
A = D / "analysis" / "article_01_v1_6"

# --------------------------------------------------------------------------
# 1. Composições (copiadas de 01_codigo/openmc/simulate_reutilizavel.py)
AMU = {"W180": 179.947, "W182": 181.948, "W183": 182.950, "W184": 183.951, "W186": 185.954,
       "B10": 10.0129, "B11": 11.0093, "C0": 12.011, "H1": 1.00783, "Si28": 27.977,
       "N14": 14.0031, "Gd152": 151.920, "O16": 15.995}
W_ISO = [("W182", 0.265), ("W183", 0.1431), ("W184", 0.3064), ("W186", 0.2843), ("W180", 0.0012)]
MATS = {
    "WB4": (12.2, W_ISO + [("B10", 0.0379), ("B11", 0.1525)], {"W": 0.810, "B": 0.190}),
    "W": (19.25, W_ISO, {"W": 1.0}),
    "B4C": (2.52, [("B10", 0.1558), ("B11", 0.6272), ("C0", 0.2170)], {"B": 0.783, "C": 0.217}),
    "UHMWPE": (0.94, [("C0", 0.857), ("H1", 0.143)], {"C": 0.857, "H": 0.143}),
    "SiC": (3.21, [("Si28", 0.7005), ("C0", 0.2995)], {"Si": 0.7005, "C": 0.2995}),
    "HDPE-BN-Gd2O3": (1.12, [("H1", 0.1144), ("C0", 0.6856), ("B10", 0.00868), ("B11", 0.03492),
                             ("N14", 0.0564), ("Gd152", 0.0868), ("O16", 0.0132)],
                      {"H": 0.1144, "C": 0.6856, "B": 0.0436, "N": 0.0564, "Gd": 0.0868, "O": 0.0132}),
}
NA = 0.6022141  # 1e24 / mol -> átomos/(barn cm)


def element(nuc):
    for e in ("Gd", "Si", "W", "B", "C", "H", "N", "O"):
        if nuc.startswith(e):
            return e
    raise KeyError(nuc)


def composition_table():
    rows = []
    for name, (rho, comp, intended_w) in MATS.items():
        f = dict(comp)
        s = sum(f.values())
        abar = sum(v * AMU[k] for k, v in f.items()) / s          # massa atômica média (ao)
        n_tot = rho * NA / abar
        agg = {}
        for k, v in f.items():
            e = element(k)
            a = agg.setdefault(e, {"w_model": 0.0, "N_model": 0.0, "mass": 0.0, "n": 0})
            a["w_model"] += v * AMU[k] / (s * abar)
            a["N_model"] += n_tot * v / s
            a["mass"] += AMU[k]
            a["n"] += 1
        for e, a in agg.items():
            w_int = intended_w[e]
            m_e = a["mass"] / a["n"] if e != "B" else 10.811  # massa elementar aproximada
            if e == "W":
                m_e = 183.84
            n_int = rho * NA * w_int / m_e
            rows.append(dict(material=name, elemento=e, w_pretendida=w_int, w_modelo=a["w_model"],
                             N_pretendida=n_int, N_modelo=a["N_model"], razao_N=a["N_model"] / n_int))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
def main():
    pd.set_option("display.width", 200)
    print("== 1. Composição pretendida (fração mássica) x composição no OpenMC (frações lidas como 'ao')")
    ct = composition_table()
    print(ct.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    print("\n== 2. kappa = nu/(k V)")
    V = 4.0 / 3.0 * np.pi * 22.9 ** 3
    k = 1.1059
    for nu in (2.40, 2.43, 2.50):
        print(f"  nu={nu:.2f}: kappa={nu / (k * V):.3e} cm^-3  (V={V:.4e} cm^3, k={k})")

    print("\n== 3. Ponto de referência padronizado (dados iniciais comuns a todas as sementes)")
    doe = pd.read_csv(D / "openmc_results_v1_6.csv")
    cols = ["dose_radial_mSv_s", "dose_axial_mSv_s", "peso_kg", "volume_m3"]
    Y = doe[cols].to_numpy()
    mu, sd = Y.mean(0), Y.std(0, ddof=1)  # torch.std padrão é não viesado
    r = np.array([1e9, 1e9, 3e5, 35.0])
    r0 = (r - mu) / sd
    zmax = (Y.max(0) - mu) / sd
    print("  r~0          =", np.round(r0, 2))
    print("  r~ após 4 ctr =", np.round(r0 * 0.97 ** 4, 2))
    print("  r~ após 5 ctr =", np.round(r0 * 0.97 ** 5, 2))
    print("  max z inicial =", np.round(zmax, 2))

    print("\n== 4. Inferência pareada (AUC-HV e HV final)")
    m = pd.read_csv(A / "metrics_by_seed.csv")
    eps = np.array(list(itertools.product([-1, 1], repeat=8)))
    out = {}
    for col in ("auc", "hv_final"):
        p = m.pivot(index="seed", columns="strategy", values=col)
        d = (p.agent - p.baseline).to_numpy()
        rel = 100 * d / p.baseline.mean()
        n = len(rel)
        s = rel.std(ddof=1)
        se = s / np.sqrt(n)
        t95, t90 = stats.t.ppf(0.975, n - 1), stats.t.ppf(0.95, n - 1)
        pv = np.mean(np.abs((eps * d).mean(1)) >= abs(d.mean()) * (1 - 1e-12))
        out[col] = dict(mean=rel.mean(), sd=s, t95=(rel.mean() - t95 * se, rel.mean() + t95 * se),
                        t90=(rel.mean() - t90 * se, rel.mean() + t90 * se), p_signflip=pv)
        print(f"  {col}: média {rel.mean():+.2f}%  dp {s:.2f}%  t95 [{out[col]['t95'][0]:+.2f}; {out[col]['t95'][1]:+.2f}]"
              f"  t90 [{out[col]['t90'][0]:+.2f}; {out[col]['t90'][1]:+.2f}]  p={pv:.4f}")
    s = out["auc"]["sd"]
    mde = (stats.t.ppf(0.975, 7) + stats.t.ppf(0.8, 7)) * s / np.sqrt(8)
    print(f"  MDE aproximado (t, alfa=5% bilateral, poder 80%, n=8): {mde:.2f}%")
    rng = np.random.default_rng(20261112)
    for delta in (1.0, 2.0, 2.5, 3.0):
        x = rng.normal(delta, s, size=(4000, 8))
        stat = np.abs(x @ eps.T / 8)
        pvals = (stat >= np.abs(x.mean(1, keepdims=True)) * (1 - 1e-12)).mean(1)
        print(f"  poder do teste de troca de sinais para efeito de {delta:.1f}%: {np.mean(pvals <= 0.05):.2f}")
    for n in (16, 32, 64):
        print(f"  pares necessários: n={n} -> MDE ~ {(stats.t.ppf(.975, n-1) + stats.t.ppf(.8, n-1)) * s / np.sqrt(n):.2f}%")

    print("\n== 5. Ganho de HV com 20 pontos de Sobol adicionais (indicador indireto)")
    try:
        from pymoo.indicators.hv import HV
        hv = HV(ref_point=r)

        def H(Z):
            Z = Z[(Z < r).all(1)]
            return hv(Z) if len(Z) else 0.0
        full = H(Y)
        g = []
        rng = np.random.default_rng(0)
        for _ in range(500):
            idx = rng.choice(50, 30, replace=False)
            g.append(100 * (full / H(Y[idx]) - 1))
        g = np.array(g)
        print(f"  HV(50) / HV(30 aleatórios) - 1: média {g.mean():.1f}%  (p5 {np.percentile(g, 5):.1f}%, p95 {np.percentile(g, 95):.1f}%)")
    except ImportError:
        print("  pymoo indisponível; etapa omitida")

    print("\n== 6. Ordem de grandeza da taxa de dose absoluta (kappa*D) dos FV")
    fv = {"FV1": (1.48e8, 7.02e7), "FV2": (2.33e7, 2.32e7), "FV3": (2.88e7, 2.03e7), "FV4": (6.11e8, 1.41e8)}
    for nu in (2.40, 2.50):
        kap = nu / (k * V)
        txt = "; ".join(f"{n}: {kap*a/1e3:.2f}/{kap*b/1e3:.2f} Sv/s" for n, (a, b) in fv.items())
        print(f"  nu={nu:.2f} (rad/ax): {txt}")


if __name__ == "__main__":
    main()
