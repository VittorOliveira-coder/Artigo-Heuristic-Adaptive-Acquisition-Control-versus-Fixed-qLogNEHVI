#!/usr/bin/env python3
"""Reavalia os 50 projetos do DOE inicial na configuração de transporte da v1.6.

Lê os projetos de 02_dados/resultados_mobo/openmc_results_ready.csv (só as
colunas x1..x6, mat1..mat6) e grava o arquivo apontado por initial_results_csv
no config da v1.6, com as doses já em mSv/s (simulador com 1e9), os desvios
dos tallies e a seed do OpenMC de cada linha. Retoma de onde parou: linhas já
gravadas não são recalculadas.

    AL_OPENMC_CONFIG=01_codigo/mobo/config_v1_6.json \
        python 01_codigo/mobo/reevaluate_doe_v1_6.py --openmc-threads 68
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "01_codigo" / "openmc"))
import simulate_reutilizavel as sim  # noqa: E402

DESIGN = [f"x{i}" for i in range(1, 7)] + [f"mat{i}" for i in range(1, 7)]
DOE_SEED_OFFSET = 900000  # separa as seeds do DOE das da campanha (base + 1000*seed + it)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=os.environ.get("AL_OPENMC_CONFIG", str(ROOT / "01_codigo/mobo/config_v1_6.json")))
    p.add_argument("--doe", default=str(ROOT / "02_dados/resultados_mobo/openmc_results_ready.csv"))
    p.add_argument("--openmc-threads", type=int, default=sim.THREADS)
    p.add_argument("--limit", type=int, default=None, help="avalia só as primeiras N linhas (teste)")
    args = p.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    tr = cfg.get("transport", {})
    if tr.get("inactive") is None:
        sys.exit("transport.inactive = null: fixe os inativos com o diagnóstico antes de reavaliar o DOE.")
    if getattr(sim, "PSV_PER_MSV", None) != 1e9:
        sys.exit("simulate_reutilizavel.py antigo (1e12): atualize antes de reavaliar o DOE.")
    out_csv = ROOT / cfg["initial_results_csv"]
    seed_base = tr.get("openmc_seed_base")

    designs = pd.read_csv(args.doe)[DESIGN]
    if args.limit:
        designs = designs.head(args.limit)
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    work = ROOT / "02_dados" / "resultados_mobo" / "doe_v1_6_runs"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    for i, row in designs.iterrows():
        if len(done) and (done["doe_index"] == i).any():
            continue
        th = row[DESIGN[:6]].to_numpy(float).tolist()
        mats = row[DESIGN[6:]].round().astype(int).tolist()
        seed = None if seed_base is None else int(seed_base) + DOE_SEED_OFFSET + int(i)
        run_dir = work / f"doe_{i:03d}"
        d_r, d_a, s_r, s_a, _ = sim.run_simulation(
            th, mats, str(run_dir), batches=int(tr.get("batches", 100)),
            particles=int(tr.get("particles", 1_000_000)), inactive=int(tr["inactive"]),
            threads=args.openmc_threads, random_seed=seed, source_mode=tr.get("source_mode", "default"))
        if not np.isfinite(d_r):
            print(f"[DOE {i}] falhou; rode de novo para tentar outra vez", flush=True)
            continue
        peso, vol = sim.compute_weight_volume(th, mats)
        rec = {"doe_index": i, **row.to_dict(),
               "dose_radial_mSv_s": d_r, "dose_radial_std_mSv_s": s_r,
               "dose_axial_mSv_s": d_a, "dose_axial_std_mSv_s": s_a,
               "peso_kg": peso, "volume_m3": vol, "openmc_seed": seed,
               "inactive": int(tr["inactive"]), "source_mode": tr.get("source_mode", "default")}
        done = pd.concat([done, pd.DataFrame([rec])], ignore_index=True)
        done.to_csv(out_csv, index=False)
        shutil.rmtree(run_dir, ignore_errors=True)
        print(f"[DOE {i}] D_rad={d_r:.3e}±{s_r:.1e}  D_ax={d_a:.3e}±{s_a:.1e}", flush=True)
    print(f"{len(done)} linhas em {out_csv}")


if __name__ == "__main__":
    main()
