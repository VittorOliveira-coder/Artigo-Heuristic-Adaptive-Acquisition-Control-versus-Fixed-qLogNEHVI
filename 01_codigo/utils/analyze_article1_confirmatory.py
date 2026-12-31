#!/usr/bin/env python3
"""Independent, fixed-reference analysis for the seven-day Article 1 campaign."""
from __future__ import annotations

import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from pymoo.indicators.hv import HV


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "02_dados" / "evidence" / "article1_linux_20260929"
DATA = EVIDENCE / "02_dados" / "resultados_mobo"
RESULTS = DATA / "al_results"
OUTPUT = ROOT / "02_dados" / "resultados_mobo" / "analysis" / "article_01_confirmatory"
# Protocol v1.5 rerun: point at the new campaign without touching the archived
# v1.4 evidence, e.g.
#   ARTICLE1_RESULTS_DIR=02_dados/resultados_mobo/al_results_v1_5 \
#   ARTICLE1_OUTPUT_DIR=02_dados/resultados_mobo/analysis/article_01_confirmatory_v1_5 \
#   ARTICLE1_RUN_DOSE_SCALE=1 python 01_codigo/utils/analyze_article1_confirmatory.py
RESULTS = Path(os.environ.get("ARTICLE1_RESULTS_DIR", RESULTS))
OUTPUT = Path(os.environ.get("ARTICLE1_OUTPUT_DIR", OUTPUT))
if not RESULTS.is_absolute():
    RESULTS = ROOT / RESULTS
if not OUTPUT.is_absolute():
    OUTPUT = ROOT / OUTPUT
INITIAL = DATA / "openmc_results_ready.csv"
# Outside the repository snapshot (e.g. the Linux run machine) the shared DOE
# lives in 02_dados/resultados_mobo; ARTICLE1_INITIAL_CSV overrides both.
if not INITIAL.is_file():
    INITIAL = ROOT / "02_dados" / "resultados_mobo" / "openmc_results_ready.csv"
INITIAL = Path(os.environ.get("ARTICLE1_INITIAL_CSV", INITIAL))
if not INITIAL.is_absolute():
    INITIAL = ROOT / INITIAL
SEEDS = (44, 45, 46, 47, 48, 49)
STRATEGIES = ("baseline", "agent")
# Archived dose values were generated with a pSv-to-Sv factor but labelled
# mSv/s.  Transform them by 1e3 and use the correspondingly physical reference.
DOSE_UNIT_SCALE = 1_000.0  # applied to the shared 50-point DOE (always archived units)
# Runs from the corrected simulator (protocol v1.5) are already in mSv/s.
RUN_DOSE_UNIT_SCALE = float(os.environ.get("ARTICLE1_RUN_DOSE_SCALE", DOSE_UNIT_SCALE))
REF_POINT = np.array([1_000_000_000.0, 1_000_000_000.0, 300_000.0, 35.0])
INITIAL_COLUMNS = ("dose_radial_mSv_s", "dose_axial_mSv_s", "peso_kg", "volume_m3")
RUN_COLUMNS = ("dose_radial", "dose_axial", "peso_kg", "volume_m3")


def nondominated(values: np.ndarray) -> np.ndarray:
    dominates = (values[:, None, :] <= values[None, :, :]).all(axis=2)
    strictly_better = (values[:, None, :] < values[None, :, :]).any(axis=2)
    return values[~(dominates & strictly_better).any(axis=0)]


def fixed_hv(values: np.ndarray) -> float:
    return float(HV(ref_point=REF_POINT)(nondominated(values)))


def exact_sign_flip(differences: np.ndarray) -> float:
    observed = abs(float(differences.mean()))
    null_means = np.array([
        np.mean(np.asarray(signs, dtype=float) * differences)
        for signs in itertools.product((-1.0, 1.0), repeat=len(differences))
    ])
    return float(np.mean(np.abs(null_means) >= observed - 1e-12))


def bootstrap_ci(differences: np.ndarray, rng_seed: int = 20260923) -> tuple[float, float]:
    rng = np.random.default_rng(rng_seed)
    samples = differences[rng.integers(0, len(differences), size=(10_000, len(differences)))].mean(axis=1)
    return tuple(float(value) for value in np.quantile(samples, (0.025, 0.975)))


def load_run(strategy: str, seed: int, initial: np.ndarray) -> tuple[dict, pd.DataFrame]:
    path = RESULTS / strategy / f"seed_{seed}" / "all_evaluations.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Resultado ausente: {path}")
    evaluations = pd.read_csv(path)
    if sorted(evaluations.iteration.unique().tolist()) != list(range(20)):
        raise ValueError(f"{path}: esperado exatamente 20 iterações 0..19")
    cumulative = initial.copy()
    history = []
    for iteration in range(20):
        batch = evaluations.loc[evaluations.iteration == iteration, RUN_COLUMNS].to_numpy(float)
        batch[:, :2] *= RUN_DOSE_UNIT_SCALE
        if len(batch) != 1:
            raise ValueError(f"{path}: iteração {iteration} deve conter q=1")
        cumulative = np.vstack((cumulative, batch))
        history.append({
            "strategy": strategy,
            "seed": seed,
            "iteration": iteration + 1,
            "evaluations": len(cumulative),
            "hv_fixed_reference": fixed_hv(cumulative),
        })
    curve = pd.DataFrame(history)
    metric = {
        "strategy": strategy,
        "seed": seed,
        "n_iterations": 20,
        "n_new_evaluations": 20,
        "auc_hv_fixed_reference": float(np.trapezoid(curve.hv_fixed_reference, curve.evaluations)),
        "hv_final_fixed_reference": float(curve.hv_fixed_reference.iloc[-1]),
    }
    return metric, curve


def main() -> None:
    if not INITIAL.is_file():
        raise FileNotFoundError(f"DOE inicial ausente: {INITIAL}")
    initial_frame = pd.read_csv(INITIAL)
    initial = initial_frame.loc[:, INITIAL_COLUMNS].to_numpy(float)
    initial[:, :2] *= DOSE_UNIT_SCALE
    if len(initial) != 50 or not np.isfinite(initial).all():
        raise ValueError("O DOE inicial deve conter 50 linhas finitas")

    metrics, histories = [], []
    for seed in SEEDS:
        for strategy in STRATEGIES:
            metric, history = load_run(strategy, seed, initial)
            metrics.append(metric)
            histories.append(history)
    metrics_frame = pd.DataFrame(metrics).sort_values(["seed", "strategy"])
    histories_frame = pd.concat(histories, ignore_index=True)
    paired = metrics_frame.pivot(index="seed", columns="strategy", values="auc_hv_fixed_reference")
    differences = (paired["agent"] - paired["baseline"]).to_numpy(float)
    ci_low, ci_high = bootstrap_ci(differences)
    inference = {
        "primary_endpoint": "fixed-reference AUC-HV over 20 q=1 iterations",
        "seeds": list(SEEDS),
        "reference_point": REF_POINT.tolist(),
        "dose_unit_correction": "Archived dose columns multiplied by 1000: OpenMC ICRP-116 coefficients are pSv cm2 and output is reported in mSv/s.",
        "mean_paired_difference": float(differences.mean()),
        "median_paired_difference": float(np.median(differences)),
        "relative_mean_difference_pct": float(100 * differences.mean() / paired["baseline"].mean()),
        "paired_bootstrap_95_ci": [ci_low, ci_high],
        "exact_two_sided_sign_flip_p": exact_sign_flip(differences),
        "sign_assignments": 2 ** len(SEEDS),
        "n_pairs": len(SEEDS),
    }
    paired = paired.assign(difference_agent_minus_baseline=differences).reset_index()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metrics_frame.to_csv(OUTPUT / "metrics_by_seed.csv", index=False)
    histories_frame.to_csv(OUTPUT / "hv_fixed_reference_histories.csv", index=False)
    paired.to_csv(OUTPUT / "paired_primary_endpoint.csv", index=False)
    (OUTPUT / "inference.json").write_text(json.dumps(inference, indent=2), encoding="utf-8")
    report = [
        "# Article 1 confirmatory analysis",
        "",
        "The only inferential result is the paired, fixed-reference AUC-HV analysis below.",
        "The orchestrator's legacy Mann-Whitney diagnostic is not used.",
        "",
        "```json",
        json.dumps(inference, indent=2),
        "```",
    ]
    (OUTPUT / "confirmatory_report.md").write_text("\n".join(report), encoding="utf-8")
    print("PASS: confirmatory analysis complete")
    print(json.dumps(inference, indent=2))


if __name__ == "__main__":
    main()
