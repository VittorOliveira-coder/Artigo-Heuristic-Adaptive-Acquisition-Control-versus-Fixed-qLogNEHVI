#!/usr/bin/env python3
"""Source-convergence, tally-precision and DOE-compatibility diagnostics (Article 1).

Runs ONE OpenMC eigenvalue calculation of one design with the production model
(build_model of simulate_reutilizavel.py) plus diagnostics that the production
runs do not record:
  * Shannon entropy of the fission source per batch on a mesh over the core;
  * k per generation;
  * dose scores and relative errors written every --every batches, to see
    whether R falls as N^-1/2 and whether the running mean drifts;
  * optional uniform fission source over the core (--source uniform), to compare
    with the OpenMC default (no source is defined in build_model, so OpenMC
    starts every run from its default point source at the origin, which lies
    on the -x end face of the 390 cm core, far from the axial detector at
    x = 701.5 cm);
  * optional comparison with a row of the 50-design DOE (--doe-index), which
    checks the pSv->mSv chain: the corrected simulator should give the DOE
    value x 1000 (bit-for-bit if the DOE was run with the same OpenMC version,
    fidelity and default seed).

Examples (project root, environment openmc-q1):
  # 1) DOE compatibility at production settings (~33 min)
  python 01_codigo/openmc/diagnose_article1_convergence.py --doe-index 0 \
         --batches 100 --inactive 20 --out diag/doe0
  # 2) Source convergence of the axial-minimum design, default source (~100 min)
  python 01_codigo/openmc/diagnose_article1_convergence.py --design FV3 \
         --batches 300 --inactive 20 --out diag/fv3_default
  # 3) Same design, uniform fission source (~100 min)
  python 01_codigo/openmc/diagnose_article1_convergence.py --design FV3 \
         --batches 300 --inactive 20 --source uniform --out diag/fv3_uniform
  # 4) Compare runs 2 and 3 (seconds)
  python 01_codigo/openmc/diagnose_article1_convergence.py \
         --compare diag/fv3_default diag/fv3_uniform
Re-analysis of an existing run without simulating: --analyze-only --out DIR.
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

# FV1--FV4 (archived campaign), thickness in cm and material indices
DESIGNS = {
    "FV1": ([1.3295366950333118, 2.952251557260752, 2.718652790412307, 1.6627233400940895,
             1.0111144874244928, 1.1023322120308876], [3, 5, 2, 3, 0, 0]),
    "FV2": ([3.0, 3.0, 3.0, 2.995643115552808, 3.0, 2.710163797956528], [2, 0, 0, 0, 2, 1]),
    "FV3": ([2.4141472969204187, 1.4937546774744983, 2.339379481971264, 2.6466425992548466,
             2.6614522598683834, 2.18853004090488], [1, 5, 0, 5, 2, 2]),
    "FV4": ([1.0, 1.0, 1.0, 1.2551284213047875, 1.218910023128337, 1.0019691355727254], [4, 5, 5, 5, 5, 5]),
}
CORE_LL, CORE_UR = (0.0, -80.0, -80.0), (390.0, 80.0, 80.0)
TALLIES = {"radial": ("dose_lateral_n", "dose_lateral_p"),
           "axial": ("dose_extremidade_n", "dose_extremidade_p")}


def pick_design(args):
    if args.doe_index is not None:
        import pandas as pd
        doe = pd.read_csv(ROOT / "02_dados" / "resultados_mobo" / "openmc_results_ready.csv")
        row = doe.iloc[args.doe_index]
        th = [float(row[f"x{i}"]) for i in range(1, 7)]
        mats = [int(round(row[f"mat{i}"])) for i in range(1, 7)]
        ref = {"radial": (row.dose_radial_mSv_s * 1000, row.dose_radial_std_mSv_s * 1000),
               "axial": (row.dose_axial_mSv_s * 1000, row.dose_axial_std_mSv_s * 1000),
               "k_eff": (row.k_eff, row.k_eff_std)}
        return f"DOE{args.doe_index}", th, mats, ref
    th, mats = DESIGNS[args.design]
    return args.design, th, mats, None


def run(args) -> None:
    import openmc
    from simulate_reutilizavel import build_model
    name, th, mats, ref = pick_design(args)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    model = build_model(np.array(th), np.array(mats), batches=args.batches, particles=args.particles,
                        inactive=args.inactive, threads=args.threads,
                        random_seed=args.seed)
    s = model.settings
    mesh = openmc.RegularMesh()
    mesh.lower_left, mesh.upper_right, mesh.dimension = CORE_LL, CORE_UR, [39, 8, 8]
    s.entropy_mesh = mesh
    if args.source == "uniform":
        box = openmc.stats.Box(CORE_LL, CORE_UR)
        try:
            s.source = openmc.IndependentSource(space=box, constraints={"fissionable": True})
        except TypeError:  # older API
            s.source = openmc.IndependentSource(space=openmc.stats.Box(CORE_LL, CORE_UR, only_fissionable=True))
    first = args.inactive + args.every
    s.statepoint = {"batches": list(range(first, args.batches, args.every)) + [args.batches]}
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    meta = {"design": name, "thicknesses": th, "materials": mats, "batches": args.batches,
            "inactive": args.inactive, "particles": args.particles, "source": args.source,
            "seed": args.seed, "openmc_version": openmc.__version__, "reference": ref}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    model.run(cwd=str(out), threads=args.threads)
    analyze(out)


def dose_from(sp, which: str):
    from simulate_reutilizavel import FISS_PER_SEC, PSV_PER_MSV
    n, p = (sp.get_tally(name=t) for t in TALLIES[which])
    mean = (n.mean.ravel()[0] + p.mean.ravel()[0]) * FISS_PER_SEC / PSV_PER_MSV
    std = np.hypot(n.std_dev.ravel()[0], p.std_dev.ravel()[0]) * FISS_PER_SEC / PSV_PER_MSV
    return float(mean), float(std)


def entropy_converged_batch(h: np.ndarray, window: int = 10) -> int:
    """First batch after which the 10-batch moving mean of the entropy stays
    within +/- 2 sd (single-batch sd of the last half) of the last-half mean."""
    tail = h[len(h) // 2:]
    centre, band = tail.mean(), 2 * tail.std(ddof=1)
    smooth = np.convolve(h, np.ones(window) / window, mode="valid")
    outside = np.where(np.abs(smooth - centre) > band)[0]
    return int(outside[-1] + window + 1) if len(outside) else window


def analyze(out: Path) -> dict:
    import openmc
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    meta = json.loads((out / "run_meta.json").read_text())
    files = sorted(glob.glob(str(out / "statepoint.*.h5")), key=lambda f: int(f.split(".")[-2]))
    if not files:
        raise FileNotFoundError(f"no statepoint in {out}")
    rows = []
    for f in files:
        with openmc.StatePoint(f) as sp:
            nact = sp.current_batch - sp.n_inactive
            rec = {"batch": sp.current_batch, "active": nact}
            for w in TALLIES:
                m, sd = dose_from(sp, w)
                rec[f"D_{w}"], rec[f"R_{w}_pct"] = m, 100 * sd / m if m > 0 else np.nan
            rec["k"] = sp.keff.nominal_value
            rows.append(rec)
    with openmc.StatePoint(files[-1]) as sp:
        h = np.asarray(sp.entropy)
        kgen = np.asarray(sp.k_generation)
    b_conv = entropy_converged_batch(h)
    import pandas as pd
    traj = pd.DataFrame(rows)
    for w in TALLIES:  # R*sqrt(N) is constant in the asymptotic regime
        traj[f"R_{w}_x_sqrtN"] = traj[f"R_{w}_pct"] * np.sqrt(traj.active)
    traj.to_csv(out / "tally_trajectory.csv", index=False)
    last = traj.iloc[-1]
    summary = {
        "design": meta["design"], "source": meta["source"],
        "batches": meta["batches"], "inactive": meta["inactive"], "particles": meta["particles"],
        "entropy_converged_at_batch": b_conv,
        "inactive_sufficient": bool(b_conv <= meta["inactive"]),
        "final": {k: float(last[k]) for k in ("D_radial", "R_radial_pct", "D_axial", "R_axial_pct", "k")},
        "R_x_sqrtN_drift_pct": {w: float(100 * (traj[f"R_{w}_x_sqrtN"].iloc[-1] / traj[f"R_{w}_x_sqrtN"].iloc[0] - 1))
                                for w in TALLIES},
        "running_mean_change_last_half_pct": {
            w: float(100 * (traj[f"D_{w}"].iloc[-1] / traj[f"D_{w}"].iloc[len(traj) // 2] - 1)) for w in TALLIES},
    }
    if meta.get("reference"):
        ref = meta["reference"]
        comp = {}
        for w in TALLIES:
            m, sd = summary["final"][f"D_{w}"], summary["final"][f"R_{w}_pct"] * summary["final"][f"D_{w}"] / 100
            rm, rsd = ref[w]
            comp[w] = {"rerun": m, "doe_x1000": rm, "ratio": m / rm,
                       "z": (m - rm) / np.hypot(sd, rsd) if np.hypot(sd, rsd) > 0 else None}
        comp["k_eff"] = {"rerun": summary["final"]["k"], "doe": ref["k_eff"][0]}
        summary["doe_compatibility"] = comp
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    b = np.arange(1, len(h) + 1)
    ax[0].plot(b, h, lw=1)
    ax[0].axvline(meta["inactive"], color="k", ls="--", label="inactive")
    ax[0].axvline(b_conv, color="r", ls=":", label=f"converged ~{b_conv}")
    ax[0].set(xlabel="batch", ylabel="Shannon entropy", title="Fission-source entropy")
    ax[0].legend(frameon=False)
    ax[1].plot(np.arange(1, len(kgen) + 1), kgen, lw=0.8)
    ax[1].axvline(meta["inactive"], color="k", ls="--")
    ax[1].set(xlabel="generation", ylabel="k", title="k per generation")
    for w, c in (("radial", "#3566a8"), ("axial", "#b8412c")):
        ax[2].plot(traj.active, traj[f"R_{w}_pct"], "o-", color=c, label=f"R {w}")
    nn = traj.active.to_numpy(float)
    ax[2].plot(nn, traj.R_axial_pct.iloc[0] * np.sqrt(nn[0] / nn), "k:", label=r"$\propto N^{-1/2}$")
    ax[2].set(xscale="log", yscale="log", xlabel="active batches", ylabel="relative error (%)", title="Tally precision")
    ax[2].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "diagnostics.png", dpi=150)
    print(json.dumps(summary, indent=2))
    return summary


def compare(a: Path, b: Path) -> None:
    sa, sb = (json.loads((p / "summary.json").read_text()) for p in (a, b))
    print(f"{'':12s}{sa['source']:>14s}{sb['source']:>14s}{'ratio b/a':>12s}")
    for k in ("D_radial", "D_axial", "k"):
        va, vb = sa["final"][k], sb["final"][k]
        print(f"{k:12s}{va:14.4g}{vb:14.4g}{vb / va:12.3f}")
    for w in ("radial", "axial"):
        ma, mb = sa["final"][f"D_{w}"], sb["final"][f"D_{w}"]
        sda = ma * sa["final"][f"R_{w}_pct"] / 100
        sdb = mb * sb["final"][f"R_{w}_pct"] / 100
        print(f"z({w}) = {(mb - ma) / np.hypot(sda, sdb):.2f}  (|z| > 3: the initial source biases the tally)")
    print(f"entropy converged at batch: {sa['entropy_converged_at_batch']} vs {sb['entropy_converged_at_batch']}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--design", choices=sorted(DESIGNS), default="FV3")
    g.add_argument("--doe-index", type=int)
    p.add_argument("--batches", type=int, default=300)
    p.add_argument("--inactive", type=int, default=20)
    p.add_argument("--particles", type=int, default=1_000_000)
    p.add_argument("--threads", type=int, default=68)
    p.add_argument("--seed", type=int, default=None, help="OpenMC seed (default: OpenMC default, as production)")
    p.add_argument("--source", choices=("default", "uniform"), default="default")
    p.add_argument("--every", type=int, default=10, help="write a statepoint every N batches")
    p.add_argument("--out", default="diag/run")
    p.add_argument("--analyze-only", action="store_true")
    p.add_argument("--compare", nargs=2, metavar=("DIR_A", "DIR_B"))
    args = p.parse_args()
    if args.compare:
        compare(Path(args.compare[0]), Path(args.compare[1]))
    elif args.analyze_only:
        analyze(Path(args.out))
    else:
        run(args)


if __name__ == "__main__":
    main()
