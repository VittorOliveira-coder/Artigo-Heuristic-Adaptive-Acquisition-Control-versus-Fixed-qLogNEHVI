#!/usr/bin/env python3
"""Select four reproducible, distinct candidates for Article 1 reruns.

This decision-support step is deliberately separate from the confirmatory
policy comparison.  It pools final Pareto candidates from both policies because
the primary paired AUC-HV analysis is not significant.  The resulting reruns
validate engineering candidates; they are not an additional policy test.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "02_dados" / "resultados_mobo" / "al_results"
OUTPUT = ROOT / "02_dados" / "resultados_mobo" / "final_validation"
SEEDS = (44, 45, 46, 47, 48, 49)
STRATEGIES = ("baseline", "agent")
DESIGN_COLUMNS = tuple([f"x{i}" for i in range(1, 7)] + [f"mat{i}" for i in range(1, 7)])
OBJECTIVE_COLUMNS = ("dose_radial_msv_s", "dose_axial_msv_s", "peso_kg", "volume_m3")
THICKNESS_LOWER_CM = 1.0
THICKNESS_UPPER_CM = 3.0
MATERIAL_INDEX_UPPER = 5
VALIDATION_SETTINGS = {
    "batches": 1000,
    "inactive": 200,
    "particles": 1_000_000,
    "threads": 68,
    "target_relative_uncertainty_pct": 10.0,
}


def nondominated(values: np.ndarray) -> np.ndarray:
    dominates = (values[:, None, :] <= values[None, :, :]).all(axis=2)
    strictly_better = (values[:, None, :] < values[None, :, :]).any(axis=2)
    return ~(dominates & strictly_better).any(axis=0)


def minmax(values: np.ndarray) -> np.ndarray:
    lower = values.min(axis=0)
    span = values.max(axis=0) - lower
    return (values - lower) / np.where(span == 0.0, 1.0, span)


def load_candidates() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for strategy in STRATEGIES:
        for seed in SEEDS:
            path = RESULTS / strategy / f"seed_{seed}" / "pareto_front.csv"
            if not path.is_file():
                raise FileNotFoundError(f"Final Pareto front missing: {path}")
            frame = pd.read_csv(path)
            required = set(DESIGN_COLUMNS + OBJECTIVE_COLUMNS)
            missing = required.difference(frame.columns)
            if missing:
                raise ValueError(f"{path}: missing columns {sorted(missing)}")
            frame = frame.loc[:, list(DESIGN_COLUMNS + OBJECTIVE_COLUMNS)].copy()
            # ``pareto_front.csv`` persists X_norm, not physical input X. The
            # standalone simulator expects centimetres and integer material
            # indices, so reconstruct them before deduplication or export.
            for index in range(1, 7):
                thickness = f"x{index}"
                material = f"mat{index}"
                frame[f"source_{thickness}_normalized"] = frame[thickness]
                frame[f"source_{material}_normalized"] = frame[material]
                frame[thickness] = THICKNESS_LOWER_CM + frame[thickness] * (
                    THICKNESS_UPPER_CM - THICKNESS_LOWER_CM
                )
                frame[material] = np.rint(frame[material] * MATERIAL_INDEX_UPPER).astype(int)
            frame.insert(0, "source_seed", seed)
            frame.insert(0, "source_strategy", strategy)
            frames.append(frame)
    candidates = pd.concat(frames, ignore_index=True)
    if not np.isfinite(candidates.loc[:, OBJECTIVE_COLUMNS].to_numpy(float)).all():
        raise ValueError("Pareto candidates contain non-finite objective values")

    # Multiple runs can carry the shared initial DOE point. Keep one identical
    # physical design deterministically, before forming the pooled Pareto set.
    candidates = candidates.sort_values(["source_strategy", "source_seed"], kind="stable")
    candidates = candidates.drop_duplicates(subset=list(DESIGN_COLUMNS), keep="first").reset_index(drop=True)
    mask = nondominated(candidates.loc[:, OBJECTIVE_COLUMNS].to_numpy(float))
    pooled = candidates.loc[mask].reset_index(drop=True)
    if len(pooled) < 4:
        raise ValueError(f"Only {len(pooled)} unique pooled Pareto candidates; four are required")
    return pooled


def pick_distinct(pooled: pd.DataFrame) -> pd.DataFrame:
    objectives = pooled.loc[:, OBJECTIVE_COLUMNS].to_numpy(float)
    normalized = minmax(objectives)
    work = pooled.copy()
    for index, name in enumerate(("norm_radial", "norm_axial", "norm_weight", "norm_volume")):
        work[name] = normalized[:, index]

    # Predetermined complementary decision views; the same point cannot fill
    # more than one slot, so the four reruns cover different engineering needs.
    rules = (
        ("balanced_compromise", np.linalg.norm(normalized, axis=1)),
        ("minimum_radial_dose", normalized[:, 0]),
        ("minimum_axial_dose", normalized[:, 1]),
        ("minimum_mass_volume", np.linalg.norm(normalized[:, 2:4], axis=1)),
    )
    selected: list[pd.Series] = []
    used: set[int] = set()
    for rule, scores in rules:
        for row_index in np.argsort(scores, kind="stable"):
            candidate_index = int(row_index)
            if candidate_index not in used:
                row = work.iloc[candidate_index].copy()
                row["selection_rule"] = rule
                row["selection_score"] = float(scores[candidate_index])
                selected.append(row)
                used.add(candidate_index)
                break
        else:
            raise RuntimeError(f"Could not select a distinct candidate for {rule}")
    result = pd.DataFrame(selected)
    result.insert(0, "candidate_id", [f"FV{i}" for i in range(1, len(result) + 1)])
    return result


def main() -> None:
    pooled = load_candidates()
    selected = pick_distinct(pooled)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    selected.to_csv(OUTPUT / "final_validation_candidates.csv", index=False)
    selected.loc[:, DESIGN_COLUMNS].to_csv(OUTPUT / "final_validation_configs.csv", index=False)
    manifest = {
        "purpose": "Independent higher-fidelity validation of pooled engineering candidates; not a policy comparison.",
        "source": "Unique designs from the pooled final Pareto fronts of baseline and heuristic adaptive policies, seeds 44-49.",
        "coordinate_conversion": "pareto_front.csv stores normalized inputs; x values were unnormalized from [0,1] to [1,3] cm and material values converted from [0,1] to integer indices [0,5].",
        "selection_rules_in_order": [
            "balanced_compromise: minimum Euclidean distance to the pooled min-max-normalized utopia point",
            "minimum_radial_dose: minimum pooled min-max-normalized radial dose",
            "minimum_axial_dose: minimum pooled min-max-normalized axial dose",
            "minimum_mass_volume: minimum Euclidean norm of pooled min-max-normalized mass and volume",
        ],
        "validation_settings": VALIDATION_SETTINGS,
        "candidate_count": len(selected),
    }
    (OUTPUT / "selection_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("PASS: final-validation candidates selected")
    print(selected.loc[:, ["candidate_id", "selection_rule", "source_strategy", "source_seed", *OBJECTIVE_COLUMNS]].to_string(index=False))
    print(f"Configs: {OUTPUT / 'final_validation_configs.csv'}")


if __name__ == "__main__":
    main()
