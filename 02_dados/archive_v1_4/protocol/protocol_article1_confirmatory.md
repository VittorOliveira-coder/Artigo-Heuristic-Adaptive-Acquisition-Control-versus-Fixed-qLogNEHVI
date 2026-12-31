# Article 1 confirmatory protocol (version 1.4)

Status: frozen design; campaign in execution. Pilot seeds 42--43 remain descriptive development evidence and are excluded from confirmatory hypothesis testing.

## Research question and estimand

Under a fixed high-fidelity OpenMC budget, does the deterministic stagnation-triggered reference-point policy change the fixed-reference AUC-HV relative to Fixed qLogNEHVI?

The primary estimand is the paired mean difference
\[
\Delta\mathrm{AUC-HV}_s=\mathrm{AUC-HV}_{\mathrm{adaptive},s}-\mathrm{AUC-HV}_{\mathrm{fixed},s},
\]
where all HV values use the same frozen physical reference point. This study does not test an AI agent.

## Confirmatory campaign

- Seeds: **44--49**, inclusive (6 new matched pairs). Historical outputs for seeds 42--44 remain descriptive archive and are not reused.
- Initial data: a single frozen 50-point DOE previously evaluated at the production OpenMC fidelity (100/20/1,000,000) and shared by every pair.
- Per-policy budget: 20 sequential iterations × batch size 1 = 20 new OpenMC evaluations; total 70 evaluated designs including $D_0$.
- Per-pair cost: 40 new evaluations; campaign cost: 240 new policy evaluations plus four final validations (244 total planned OpenMC evaluations).
- Only policy differs: Fixed qLogNEHVI versus Heuristic Adaptive qLogNEHVI. Bounds, materials, objective transformations, GP family, acquisition optimizer, batch size, simulator particles, inactive batches, threads and hardware allocation must match within each pair.
- All controllers run to the full budget; no early stopping is permitted in the confirmatory analysis.

## Fixed-reference analysis

The primary outcome uses the pre-specified physical minimisation reference
point $r^\star=[10^6,10^6,300000,35]$ for every run. It is worse than the
predefined feasible operating envelope and is frozen before seed 44 starts.
No independently simulated reference front is included in this seven-day
campaign; therefore, IGD, $P_{\mathrm{ref}}$ convergence and time-to-reference
threshold are not confirmatory outcomes. This avoids spending more than the
entire compute budget on an auxiliary reference set.

### Fidelity and uncertainty policy

The policy campaign uses **100 total
batches, 20 inactive batches, and 1,000,000 particles per batch**. The
calibration on reference design 1 produced relative tally uncertainties of
4.47% for radial dose and 14.41% for axial dose at this setting. Accordingly,
the operational acceptance targets are radial dose uncertainty <=10% and axial
dose uncertainty <=15%. These are precision targets, not filters that silently
remove difficult designs: every exceedance must be retained, flagged, and
summarized.

All designs used to substantiate a final engineering recommendation, including
the reported best designs from each policy, must be independently rerun at a
predeclared higher fidelity targeting <=10% relative uncertainty for both dose
objectives. The broad reference rows remain excluded from policy training data.

### Final engineering-validation selection

After the primary paired analysis, four *distinct* candidates are selected from
the pooled final Pareto designs of both policies and all six seeds. Pooling is
required because the policy comparison is a separate inferential question; the
reruns validate engineering candidates and are not used to re-test policy
superiority. `select_article1_final_validations.py` applies these rules in the
following fixed order, using min--max normalization over the pooled Pareto set:
(1) balanced compromise (minimum distance to the utopia point), (2) minimum
radial dose, (3) minimum axial dose, and (4) minimum mass--volume distance.
If a rule selects an already selected design, the next best distinct candidate
under that rule is used. Each candidate is rerun independently at 1,000 batches,
200 inactive batches, 1,000,000 particles per batch and 68 threads. The target
is <=10% relative uncertainty for each dose; any candidate missing the target
is retained and reported, and a further precision rerun is considered before
making an engineering recommendation.

### Compute-throughput and recovery plan

The production environment is the 72-logical-CPU Linux institutional machine.
The measured 20-batch probe was 296.8 seconds with one 68-thread OpenMC process,
whereas two simultaneous 34-thread processes took 641.5--652.5 seconds each.
Production therefore uses **one OpenMC process with 68 threads**, never nested
concurrency. The observed production-fidelity duration is approximately 33
minutes per evaluation; this observed duration, command line and machine
information are retained in the run log.

The orchestrator checkpoints each incomplete policy/seed and writes a
`completion_manifest.json` only after a complete result is present. After an
interruption, rerun the identical command: completed policy/seeds are skipped,
and only the interrupted policy/seed resumes. A completed individual OpenMC
evaluation is retained in `all_evaluations.csv`; at worst, the in-flight
evaluation is repeated.

### Seven-day budget rule

The 244 planned evaluations are a hard upper bound for this campaign. The
observed 68-thread benchmark was 296.8 s for a 20-batch run; using a
conservative 30 minutes per 100-batch run yields 122 hours, leaving 46 hours
inside a seven-day allocation for restarts, output processing and four
independent final-design reruns. The six paired seeds retain an exact paired
sign-flip test with $2^6=64$ assignments; effect sizes and paired confidence
intervals are reported alongside the exact p-value.

## Outcomes and analysis

1. Primary: fixed-reference AUC-HV from the cumulative physical objective set across the pre-registered 20-iteration budget.
2. Secondary: fixed-reference final HV, simulation saving, wall-clock time and acquisition/controller overhead.
3. Tertiary/exploratory: spread, action frequency, action timing and post-action recovery.

Use the exact two-sided paired sign-flip permutation test for the primary endpoint ($2^6=64$ sign assignments). Report paired mean and median differences, relative difference, 95% paired bootstrap interval and all seed-level results. Apply Holm correction across confirmatory secondary outcomes.

## Execution and integrity gates

1. Run `validate_article1_preflight.py`; it must pass before execution.
2. Freeze the existing 50-point $D_0$ manifest before seed 44 starts; record its CSV checksum, 100/20/1,000,000 settings, library version and calibration provenance.
3. Run one reduced `--test` pair only to verify outputs; delete neither failed nor partial run directories.
4. Generate `hv_fixed_reference_history.csv` for every completed run; never compare `hv_history.csv` across policies.
5. Record image digest, OpenMC version, cross-section path/checksum, Python package versions, git revision (if applicable), hardware, environment variables and timestamps.
6. Select final designs for an independent OpenMC validation that was not used during optimization or reference-front construction.

## Deviation rule

Version 1.4 replaces the costly independent-reference campaign with a frozen
physical HV reference point, uses the existing high-fidelity shared $D_0$, and fixes
the seven-day budget at six paired seeds, 20 sequential q=1 iterations and
four final validation reruns. It also records the deterministic, pooled-candidate
selection and higher-fidelity validation rule after the primary analysis, without
changing its primary endpoint or policy comparison. Any subsequent change to the seed list,
simulator settings, evaluation budget, reference point, primary outcome,
failure handling or statistical analysis creates protocol version 1.5 and
requires a written rationale before the altered run begins.
