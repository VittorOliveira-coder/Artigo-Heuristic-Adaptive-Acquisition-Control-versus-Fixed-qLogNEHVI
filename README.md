# Heuristic adaptive acquisition control vs fixed qLogNEHVI: reproducibility package

Code and data for the article "Heuristic Adaptive Acquisition Control versus Fixed qLogNEHVI: A Paired Evaluation in Monte Carlo Microreactor Shielding Optimization" (V. G. R. de Oliveira, J. V. Mendes da Silva, W. Vallory Nunes, P. C. R. Silveira), manuscript version v1.12, prepared for submission to Annals of Nuclear Energy.

DOI of this archived version: https://doi.org/10.5281/zenodo.25819568

Repository: https://github.com/VittorOliveira-coder/Artigo-Heuristic-Adaptive-Acquisition-Control-versus-Fixed-qLogNEHVI

## Contents

| Path | Content |
|---|---|
| `01_codigo/openmc/simulate_reutilizavel.py` | OpenMC model (conceptual shield based on public HOLOS-Quad data) and the dose scores |
| `01_codigo/mobo/al_openmc.py`, `config_v1_6.json` | MOBO campaign (qLogNEHVI, fixed and adaptive reference point), protocol v1.6 |
| `01_codigo/mobo/reevaluate_doe_v1_6.py`, `run_article1_v1_6.sh` | Re-evaluation of the 50 initial designs and the full campaign (resumable) |
| `01_codigo/openmc/diagnose_article1_convergence.py`, `run_article1_diagnostics.sh` | Source-entropy and tally-stability diagnostic that fixed the eigenvalue settings |
| `01_codigo/openmc/validate_fv_v1_6.py`, `run_fv_v1_6_validation.sh` | Independent recalculation of FV1–FV4 with new random-number seeds (300 batches) |
| `01_codigo/utils/` | Analysis and figure scripts (Appendix A of the article) |
| `02_dados/resultados_mobo/openmc_results_ready.csv` | Initial designs (Sobol DOE) as generated, used as input to the re-evaluation |
| `02_dados/resultados_mobo/openmc_results_v1_6.csv` | The 50 re-evaluated initial designs (protocol v1.6) |
| `02_dados/resultados_mobo/al_results_v1_6/` | 8 seeds (44–51) × 2 policies × 20 evaluations: evaluations with tally standard deviations, controller actions, hypervolume histories, completion manifests |
| `02_dados/resultados_mobo/v1_6_execution.log` | Execution log of the v1.6 campaign |
| `02_dados/resultados_mobo/analysis/` | Outputs of the analysis scripts (v1.6, v1.10, v1.11) |
| `02_dados/validacao_fv_v1_6/` | Recalculation of FV1–FV4: per-run tallies, entropy by batch, model.xml, summary table |
| `02_dados/archive_v1_4/` | Archived campaign (protocol v1.4), kept unchanged as audit evidence (Supplementary Section S2) |
| `environment/conda_openmc-q1.yml` | Conda environment used in production |
| `LICENSE`, `LICENSE-DATA` | MIT (code) and CC BY 4.0 (data) |

## Software versions

| Package | Version |
|---|---|
| Python | 3.12 |
| OpenMC | 0.15.3 (conda-forge) |
| Nuclear data | ENDF/B-VII.1 HDF5 library from openmc.org (not redistributed here) |
| BoTorch / GPyTorch | 0.18.1 / 1.15.2 |
| PyTorch | 2.14 |
| pymoo | 0.6.2 |
| NumPy / SciPy / pandas | 2.5 / 1.18 / 3.0 |

```bash
conda env create -f environment/conda_openmc-q1.yml
conda activate openmc-q1
export OPENMC_CROSS_SECTIONS=/path/to/endfb-vii.1-hdf5/cross_sections.xml
```

## Reproducing the results

The analysis scripts need only the archived data (no OpenMC). Run from the package root:

```bash
D=02_dados/resultados_mobo
A=$D/analysis/article_01_v1_6; A10=$D/analysis/article_01_v1_10; A11=$D/analysis/article_01_v1_11
python 01_codigo/utils/article1_v1_6_primary.py $D $A          # primary endpoint, sign-flip test (p = 0.898)
python 01_codigo/utils/article1_v1_6_stats2.py $D $A           # Table S1, hypervolume gains
python 01_codigo/utils/article1_v1_6_diag.py $D $A             # front membership, controller activity
python 01_codigo/utils/article1_v1_6_fv.py $D $A               # selection of FV1–FV4
python 01_codigo/utils/article1_v1_10_review_analyses.py $D $A10
python 01_codigo/utils/article1_v1_11_analyses.py $D 02_dados/validacao_fv_v1_6 $A11
```

The full mapping of results to scripts is in Appendix A of the article. Re-running the transport (about 55 min per evaluation at 64 threads) uses:

```bash
THREADS=64 bash 01_codigo/mobo/run_article1_v1_6.sh
```

Each transport calculation has its own OpenMC seed, so the thread count changes the estimates only in their last bits. That residual non-reproducibility of multi-threaded tally summation can change the sequence of selected designs (Section 4 of the article).

## Notes

- Comments and log messages in the code are partly in Portuguese.
- Absolute paths of the execution machine were replaced by `<RUN_ROOT>` and `<HOME>` in the text logs. No numerical value was changed.
- The dose score has the dimension mSv cm³ s⁻¹ (see Section 3 of the article).

## License

- Code (`01_codigo/`, `environment/` and the scripts under `02_dados/archive_v1_4/01_codigo/`): MIT License, see `LICENSE`.
- Data, logs and figures (everything else under `02_dados/`): Creative Commons Attribution 4.0 International (CC BY 4.0), see `LICENSE-DATA`. Reuse is permitted with citation of the article and of this archived version.

The ENDF/B-VII.1 nuclear data library is not part of this package and keeps its own terms.

## Citation

See `CITATION.cff`.
