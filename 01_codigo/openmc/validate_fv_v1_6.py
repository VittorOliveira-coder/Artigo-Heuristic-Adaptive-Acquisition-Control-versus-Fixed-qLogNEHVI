#!/usr/bin/env python3
"""Independent recalculation of the v1.6 recommended designs FV1-FV4 (Article 1,
review points 1 and 2).

Each run uses the production model and source (build_model of
simulate_reutilizavel.py, uniform initial fission source, 100 inactive
batches, 10^6 particles per batch) with a NEW OpenMC seed, and extends the
run to 300 batches with a Shannon-entropy mesh over the core and a statepoint
every 10 batches. From each run:
  * the batch-180 statepoint is the production-equivalent estimate (80 active
    batches, same fidelity as the campaign), the batch-300 statepoint the
    higher-precision one (200 active batches);
  * entropy and k per batch give the source-convergence check for these
    designs;
  * the 10-batch block sums of the neutron and photon tallies give their
    correlation, i.e. the error of the quadrature combination used in
    production.

Sub-commands (project root, environment with OpenMC 0.15.x and ENDF/B-VII.1):
  python 01_codigo/openmc/validate_fv_v1_6.py run --fv FV1 --rep 1 --threads 32
  python 01_codigo/openmc/validate_fv_v1_6.py extract --out validacao_fv/FV1_rep1
  python 01_codigo/openmc/validate_fv_v1_6.py analyze
  python 01_codigo/openmc/validate_fv_v1_6.py check --threads 4     (1-2 min smoke test)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

# v1.6 FV1-FV4 (fv_v1_6.csv): thicknesses (cm), material indices and the
# production values (180 batches, 100 inactive, uniform source).
DESIGNS = {
    "FV1": dict(src=("agent", 51, 7),
                t=[1.0, 1.3841401644154536, 1.0, 1.0, 1.0, 1.4636437980782326], m=[2, 2, 0, 0, 0, 3]),
    "FV2": dict(src=("baseline", 44, 9),
                t=[1.488844067247237, 3.0, 2.207603321226891, 1.2864954718259485, 2.8688643277379637,
                   1.7837235810908978], m=[2, 2, 1, 1, 0, 0]),
    "FV3": dict(src=("baseline", 51, 9),
                t=[2.0739310840032767, 2.265954879872884, 1.953874115492908, 1.8617966083054291,
                   2.158537327803972, 3.0], m=[2, 2, 2, 0, 4, 1]),
    "FV4": dict(src=("baseline", 48, 1), t=[1.0] * 6, m=[4, 0, 5, 3, 3, 3]),
}
SEED_BASE = 7_100_000            # production used 1.6e6-1.66e6 (campaign) and 2.5e6 (DOE)
BATCHES, INACTIVE, PARTICLES, EVERY, PROD_BATCH = 300, 100, 1_000_000, 10, 180
CORE_LL, CORE_UR = (0.0, -80.0, -80.0), (390.0, 80.0, 80.0)
TALLIES = {"radial": ("dose_lateral_n", "dose_lateral_p"),
           "axial": ("dose_extremidade_n", "dose_extremidade_p")}
OUT_BASE = ROOT / "validacao_fv"


def new_seed(fv: str, rep: int) -> int:
    return SEED_BASE + 1000 * int(fv[-1]) + rep


def run_dir(fv: str, rep: int) -> Path:
    return OUT_BASE / f"{fv}_rep{rep}"


def build(fv, rep, threads, batches=BATCHES, particles=PARTICLES, inactive=INACTIVE):
    import openmc
    from simulate_reutilizavel import build_model, MATERIAL_FIX
    if MATERIAL_FIX != "none":
        raise SystemExit("ARTICLE1_MATERIAL_FIX deve ser 'none' para reproduzir o modelo da v1.6")
    d = DESIGNS[fv]
    model = build_model(np.array(d["t"]), np.array(d["m"]), batches=batches, particles=particles,
                        inactive=inactive, threads=threads, random_seed=new_seed(fv, rep),
                        source_mode="uniform")
    mesh = openmc.RegularMesh()
    mesh.lower_left, mesh.upper_right, mesh.dimension = CORE_LL, CORE_UR, [39, 8, 8]
    model.settings.entropy_mesh = mesh
    model.settings.statepoint = {"batches": list(range(inactive + EVERY, batches + 1, EVERY))}
    return model


def cmd_run(a):
    import openmc
    out = run_dir(a.fv, a.rep).resolve()
    if (out / "extraido.json").exists():
        print(f"{out.name}: já concluído, pulando"); return
    out.mkdir(parents=True, exist_ok=True)
    model = build(a.fv, a.rep, a.threads)
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    meta = {"fv": a.fv, "rep": a.rep, "seed": new_seed(a.fv, a.rep), "batches": BATCHES, "inactive": INACTIVE,
            "particles": PARTICLES, "source": "uniform", "threads": a.threads, "openmc_version": openmc.__version__,
            "cross_sections": os.environ.get("OPENMC_CROSS_SECTIONS"), **DESIGNS[a.fv]}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    model.run(cwd=str(out), threads=a.threads)
    extract(out, keep_all=a.keep_all)


def _tally_arrays(sp, name):
    t = sp.get_tally(name=name)
    try:
        s, s2 = float(np.ravel(t.sum)[0]), float(np.ravel(t.sum_sq)[0])
    except Exception:  # fall back to the raw results array of the statepoint
        import h5py
        with h5py.File(sp._f.filename, "r") as f:
            res = f[f"tallies/tally {t.id}/results"][()]
        s, s2 = float(res.ravel()[0]), float(res.ravel()[1])
    return float(np.ravel(t.mean)[0]), float(np.ravel(t.std_dev)[0]), s, s2


def extract(out: Path, keep_all=False):
    """Statepoints -> CSV (everything the analysis needs). Then delete the
    statepoints except batches 180 and 300 (each is ~0.1 GB)."""
    import openmc
    import pandas as pd
    files = sorted(glob.glob(str(out / "statepoint.*.h5")), key=lambda f: int(f.split(".")[-2]))
    if not files:
        raise FileNotFoundError(f"nenhum statepoint em {out}")
    rows = []
    for f in files:
        with openmc.StatePoint(f) as sp:
            r = {"batch": sp.current_batch, "active": sp.current_batch - sp.n_inactive,
                 "k": sp.keff.nominal_value, "k_std": sp.keff.std_dev}
            for w, names in TALLIES.items():
                for part, nm in zip(("n", "p"), names):
                    m, sd, s, s2 = _tally_arrays(sp, nm)
                    r.update({f"{w}_{part}_mean": m, f"{w}_{part}_std": sd, f"{w}_{part}_sum": s, f"{w}_{part}_sumsq": s2})
            rows.append(r)
    pd.DataFrame(rows).to_csv(out / "tallies_por_statepoint.csv", index=False)
    with openmc.StatePoint(files[-1]) as sp:
        h = np.asarray(sp.entropy, float)
        kg = np.asarray(sp.k_generation, float)
    pd.DataFrame({"batch": np.arange(1, len(h) + 1), "entropia": h,
                  "k_lote": np.r_[kg, [np.nan] * (len(h) - len(kg))]}).to_csv(out / "entropia_k_por_lote.csv", index=False)
    if not keep_all:
        for f in files:
            if int(f.split(".")[-2]) not in (PROD_BATCH, BATCHES):
                os.remove(f)
    (out / "extraido.json").write_text(json.dumps({"n_statepoints": len(files)}))
    print(f"{out.name}: extraído ({len(files)} statepoints)")


def cmd_extract(a):
    extract(Path(a.out).resolve(), keep_all=a.keep_all)


# ----------------------------------------------------------------- analysis
def entropy_converged_batch(h, window=10):
    tail = h[len(h) // 2:]
    centre, band = tail.mean(), 2 * tail.std(ddof=1)
    smooth = np.convolve(h, np.ones(window) / window, mode="valid")
    outside = np.where(np.abs(smooth - centre) > band)[0]
    return int(outside[-1] + window + 1) if len(outside) else window


def nd_mask(v):
    dom = (v[:, None, :] <= v[None, :, :]).all(2) & (v[:, None, :] < v[None, :, :]).any(2)
    return ~dom.any(0)


def load_pool():
    import pandas as pd
    D = ROOT / "02_dados" / "resultados_mobo"
    doe = pd.read_csv(D / "openmc_results_v1_6.csv").rename(columns={
        "dose_radial_mSv_s": "dose_radial", "dose_axial_mSv_s": "dose_axial",
        "dose_radial_std_mSv_s": "dose_radial_std", "dose_axial_std_mSv_s": "dose_axial_std"})
    doe = doe.assign(strategy="DOE", seed=-1, iteration=doe.doe_index)
    ev = [pd.read_csv(D / "al_results_v1_6" / st / f"seed_{s}" / "all_evaluations.csv")
          for st in ("baseline", "agent") for s in range(44, 52)]
    cols = ["strategy", "seed", "iteration"] + [f"x{i}" for i in range(1, 7)] + [f"mat{i}" for i in range(1, 7)] + \
           ["dose_radial", "dose_radial_std", "dose_axial", "dose_axial_std", "peso_kg", "volume_m3"]
    A = pd.concat([doe[cols]] + [e[cols] for e in ev], ignore_index=True)
    return A.drop_duplicates(subset=cols[3:15]).reset_index(drop=True)


def cmd_analyze(a):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from simulate_reutilizavel import FISS_PER_SEC, PSV_PER_MSV
    C = FISS_PER_SEC / PSV_PER_MSV
    pool = load_pool()
    rows, curves = [], {}
    for d in sorted(OUT_BASE.glob("FV*_rep*")):
        if not (d / "tallies_por_statepoint.csv").exists():
            continue
        meta = json.loads((d / "run_meta.json").read_text())
        T = pd.read_csv(d / "tallies_por_statepoint.csv").sort_values("batch")
        H = pd.read_csv(d / "entropia_k_por_lote.csv")
        curves[d.name] = (T, H)
        fv = meta["fv"]; st, s, it = DESIGNS[fv]["src"]
        p = pool[(pool.strategy == st) & (pool.seed == s) & (pool.iteration == it)].iloc[0]
        r = {"fv": fv, "rep": meta["rep"], "seed_openmc": meta["seed"],
             "entropia_converge_lote": entropy_converged_batch(H.entropia.to_numpy()),
             "k_300": float(T.k.iloc[-1]), "k_300_std": float(T.k_std.iloc[-1])}
        for w in TALLIES:
            for b in (PROD_BATCH, BATCHES):
                x = T[T.batch == b].iloc[0]
                m = (x[f"{w}_n_mean"] + x[f"{w}_p_mean"]) * C
                sq = np.hypot(x[f"{w}_n_std"], x[f"{w}_p_std"]) * C
                r[f"D_{w}_{b}"], r[f"R_{w}_{b}_pct"] = m, 100 * sq / m
                r[f"z_{w}_{b}_vs_producao"] = (m - p[f"dose_{w}"]) / np.hypot(sq, p[f"dose_{w}_std"])
                r[f"razao_{w}_{b}_vs_producao"] = m / p[f"dose_{w}"]
            r[f"fracao_foton_{w}"] = float(T[f"{w}_p_mean"].iloc[-1] / (T[f"{w}_n_mean"].iloc[-1] + T[f"{w}_p_mean"].iloc[-1]))
            # 10-batch blocks from the cumulative sums (active batches only)
            n_act = T.active.to_numpy(float)
            blk = {}
            for part in ("n", "p"):
                S = T[f"{w}_{part}_sum"].to_numpy(float)
                blk[part] = np.diff(np.r_[0.0, S]) / np.diff(np.r_[0.0, n_act])
            rho = float(np.corrcoef(blk["n"], blk["p"])[0, 1]) if len(blk["n"]) > 2 else np.nan
            nb = len(blk["n"])
            sd_blocks = np.std(blk["n"] + blk["p"], ddof=1) / np.sqrt(nb)
            sd_quad = np.hypot(np.std(blk["n"], ddof=1), np.std(blk["p"], ddof=1)) / np.sqrt(nb)
            r[f"rho_n_gama_{w}"] = rho
            r[f"sigma_blocos_sobre_quadratura_{w}"] = float(sd_blocks / sd_quad)
            Rq = T[f"R_{w}"] = 100 * np.hypot(T[f"{w}_n_std"], T[f"{w}_p_std"]) / (T[f"{w}_n_mean"] + T[f"{w}_p_mean"])
            r[f"deriva_RsqrtN_{w}_pct"] = float(100 * ((Rq * np.sqrt(n_act)).iloc[-1] / (Rq * np.sqrt(n_act)).iloc[0] - 1))
        r["producao_D_radial"], r["producao_D_axial"] = p.dose_radial, p.dose_axial
        rows.append(r)
    if not rows:
        raise SystemExit("nenhuma corrida extraída em validacao_fv/")
    R = pd.DataFrame(rows).sort_values(["fv", "rep"])
    R.to_csv(OUT_BASE / "resultado_por_corrida.csv", index=False)

    # pooled front: replace each FV's production doses by the mean of its reruns (batch 300)
    V = pool[["dose_radial", "dose_axial", "peso_kg", "volume_m3"]].to_numpy(float)
    nd0 = nd_mask(V)
    G = R.groupby("fv")[["D_radial_300", "D_axial_300"]].mean()
    dom = {}
    for fv, g in G.iterrows():
        st, s, it = DESIGNS[fv]["src"]
        i = pool.index[(pool.strategy == st) & (pool.seed == s) & (pool.iteration == it)][0]
        W = V.copy(); W[i, 0], W[i, 1] = g.D_radial_300, g.D_axial_300
        vi = W[i]; dominated_by = np.where((W <= vi).all(1) & (W < vi).any(1))[0]
        dom[fv] = dict(nao_dominado_producao=bool(nd0[i]), nao_dominado_com_recalculo=bool(len(dominated_by) == 0),
                       dominado_por=[f"{pool.strategy[j]} {pool.seed[j]} it{pool.iteration[j]}" for j in dominated_by])
    json.dump(dom, open(OUT_BASE / "dominancia.json", "w"), indent=2, ensure_ascii=False)

    # figure: entropy and k per batch, and R per statepoint
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for name, (T, H) in curves.items():
        ax[0].plot(H.batch, H.entropia, lw=0.8, label=name)
        ax[1].plot(H.batch, H.k_lote, lw=0.6)
        ax[2].plot(T.active, T.R_axial, "o-", ms=3)
    for a_ in ax[:2]:
        a_.axvline(INACTIVE, color="k", ls="--", lw=0.8)
    ax[0].set(xlabel="lote", ylabel="entropia de Shannon", title="Entropia da fonte")
    ax[0].legend(frameon=False, fontsize=7, ncol=2)
    ax[1].set(xlabel="lote", ylabel="k", title="k por lote")
    ax[2].set(xscale="log", yscale="log", xlabel="lotes ativos", ylabel="R axial (%)", title="Precisão (axial)")
    fig.tight_layout(); fig.savefig(OUT_BASE / "convergencia_fv_v1_6.png", dpi=150)

    lines = ["# Recálculo independente de FV1–FV4 (v1.6)", "",
             f"Corridas: {len(R)} | {BATCHES} lotes, {INACTIVE} inativos, {PARTICLES:.0e} partículas, fonte uniforme, sementes novas.", "",
             "| FV | rep | entropia converge | z rad (180) | z ax (180) | razão rad (300) | razão ax (300) | R ax 180 | ρ n–γ rad | ρ n–γ ax | σ blocos/quad ax | k 300 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in R.iterrows():
        lines.append(f"| {r.fv} | {r.rep} | {r.entropia_converge_lote} | {r.z_radial_180_vs_producao:+.2f} | {r.z_axial_180_vs_producao:+.2f} | "
                     f"{r.razao_radial_300_vs_producao:.3f} | {r.razao_axial_300_vs_producao:.3f} | {r.R_axial_180_pct:.1f}% | "
                     f"{r.rho_n_gama_radial:+.2f} | {r.rho_n_gama_axial:+.2f} | {r.sigma_blocos_sobre_quadratura_axial:.2f} | {r.k_300:.5f} |")
    lines += ["", "Não dominância (doses do FV trocadas pela média dos recálculos com 300 lotes, contra os 354 projetos únicos):", ""]
    lines += [f"- {k}: produção {'ND' if v['nao_dominado_producao'] else 'dominado'} → recálculo "
              f"{'ND' if v['nao_dominado_com_recalculo'] else 'dominado por ' + ', '.join(v['dominado_por'])}" for k, v in dom.items()]
    lines += ["", "Critérios: |z| ≤ 2 indica concordância com a produção. A entropia deve convergir antes do lote 100 (fim dos inativos). "
              "k esperado ≈ 1,1059 (média das 370 avaliações de produção); um k muito diferente indica outra biblioteca de dados ou outro modelo."]
    (OUT_BASE / "relatorio_validacao_fv_v1_6.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def cmd_check(a):
    """Smoke test: same model, 10 batches of 1e4 particles, prints k."""
    import openmc
    xs = os.environ.get("OPENMC_CROSS_SECTIONS")
    print("OpenMC", openmc.__version__, "| OPENMC_CROSS_SECTIONS =", xs)
    if not xs or not Path(xs).exists():
        raise SystemExit("OPENMC_CROSS_SECTIONS não definido ou arquivo inexistente")
    out = (OUT_BASE / "teste_rapido").resolve(); out.mkdir(parents=True, exist_ok=True)
    model = build("FV1", 0, a.threads, batches=10, particles=10_000, inactive=5)
    model.settings.statepoint = {"batches": [10]}
    model.run(cwd=str(out), threads=a.threads)
    with openmc.StatePoint(str(out / "statepoint.10.h5")) as sp:
        k = sp.keff
        print(f"k = {k.nominal_value:.4f} +/- {k.std_dev:.4f} (esperado ~1,10; com tão poucas partículas varia ±0,02)")
        for w, names in TALLIES.items():
            print(w, [_tally_arrays(sp, nm)[0] for nm in names])
    print("TESTE OK")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--fv", choices=sorted(DESIGNS), required=True)
    r.add_argument("--rep", type=int, required=True); r.add_argument("--threads", type=int, default=os.cpu_count())
    r.add_argument("--keep-all", action="store_true", help="manter todos os statepoints (~0,1 GB cada)")
    e = sub.add_parser("extract"); e.add_argument("--out", required=True); e.add_argument("--keep-all", action="store_true")
    sub.add_parser("analyze")
    c = sub.add_parser("check"); c.add_argument("--threads", type=int, default=os.cpu_count())
    a = p.parse_args()
    {"run": cmd_run, "extract": cmd_extract, "analyze": cmd_analyze, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
