# Article 1 confirmatory analysis

The only inferential result is the paired, fixed-reference AUC-HV analysis below.
The orchestrator's legacy Mann-Whitney diagnostic is not used.

```json
{
  "primary_endpoint": "fixed-reference AUC-HV over 20 q=1 iterations",
  "seeds": [
    44,
    45,
    46,
    47,
    48,
    49
  ],
  "reference_point": [
    1000000.0,
    1000000.0,
    300000.0,
    35.0
  ],
  "mean_paired_difference": -2.594442081272518e+17,
  "median_paired_difference": 2.458251007095603e+16,
  "relative_mean_difference_pct": -0.23492208928213215,
  "paired_bootstrap_95_ci": [
    -1.1603295360534392e+18,
    3.2124205826046906e+17
  ],
  "exact_two_sided_sign_flip_p": 0.96875,
  "sign_assignments": 64,
  "n_pairs": 6
}
```