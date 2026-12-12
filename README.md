# PROEL: smoothed profile empirical likelihood for survival quantile differences

Code, data and result summaries for

> Ayeni, T. M. and Zhao, Y. *Smoothed Profile Empirical Likelihood Confidence Intervals and Bands for
> Survival Quantile Differences under Stratified Cox Models.* Manuscript, Department of Mathematics and
> Statistics, Georgia State University.

The method gives likelihood-ratio confidence intervals and simultaneous confidence bands for the
difference of two survival quantiles, Δ(p) = Q₁(p) − Q₂(p), at a reference covariate value under a
stratified Cox model (group-specific baseline hazards, common regression coefficient). The quantile
constraints are smoothed on the log-time scale, the regression coefficient is re-estimated jointly with
the constraint multipliers, and the nuisance quantile is profiled out. Bands use a Gaussian critical value
computed from the estimated covariance; the observed data are never resampled.

## Repository layout

| path | content |
|---|---|
| `proel.py` | the method: stratified Cox fit, PROEL / PLEL / PROEL-U statistics, interval inversion, normal-approximation standard error, scale factor `rho_hat`, band critical value |
| `dgp.py` | simulation designs A and B (`C` in the code) and the true Δ(p) |
| `scenarios.py` | scenario list and the SLURM array-task mapping (`python scenarios.py` prints it) |
| `run_sim.py` | one array task: 500 replications of one scenario; resumes after interruption |
| `check_progress.py`, `repair_errors.py` | monitor a simulation run; recompute errored replications with the same seeds |
| `merge_results.py` | merges raw replications into `summary.json`, CSV files and LaTeX tables |
| `make_plots.py` | simulation figures (Figures 1–3 and the supplementary figures) |
| `run_realdata.py`, `fig_realdata.py` | NCCTG lung, VA lung and GBSG2 analyses (Tables 7–9) and Figure 4 |
| `self_test.py` | quick installation check (about 10 s) |
| `validate_endpoints.py` | checks the interval-endpoint search against a dense profile scan on simulated data |
| `slurm/` | SLURM scripts for the full study and `setup_env_hpc.sh` for a cluster environment |
| `data/` | `lung.csv` (NCCTG), `veteran.arff` (VA), `gbsg2.csv` (GBSG2) |
| `checks/` | model diagnostics (`check_common_beta.py`, `check_ph.py`), the real-data endpoint check and the Newton-fallback count (Supplementary Sections S1.2–S1.3) |
| `paper/build_revision_tables.py` | builds the Design B, calibrated plug-in, boundedness and data-grid tables from the summaries |
| `results/` | summaries of the runs reported in the paper (κ = 0.7 main analysis, κ = 1 sensitivity, real data) |

## Installation

Python 3.11 was used for all reported results (NumPy 2.3, SciPy 1.17, Numba 0.68, pandas 2.x).

```bash
git clone https://github.com/ayeni-T/proel-survival-quantiles.git
cd proel-survival-quantiles
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt
python self_test.py                                     # ends with "self-test passed"
```

The first run compiles the Numba kernels, which takes a minute; later runs reuse the cache.

## Using PROEL on your own data

Center the covariates at the reference value of interest before fitting, because Δ(p) is defined at
Z = 0. Use `kappa=0.7`, the value used in the paper (the class default is 1.0).

```python
import numpy as np
from scipy.stats import chi2
from proel import Fit, el_ci, na_se, band_critical_values

# T: times, d: event indicators (1 = event), Z: n x k covariates centered at the reference value,
# g1: boolean, True for group 1
F = Fit(T[g1], d[g1], Z[g1], T[~g1], d[~g1], Z[~g1], mode=2, kappa=0.7)

p = 0.5; c = -np.log(1 - p)
if F.estimable(c):
    se = na_se(F, c)                                        # used only to scale the search
    lo, hi = el_ci(F, c, [chi2.ppf(0.95, 1)], True, se)[0]  # 95% PROEL interval
    print(F.dhat(c), lo, hi)

grid = [0.20, 0.25, 0.30, 0.35, 0.40]                       # prespecified grid
C95 = band_critical_values(F, grid, (0.95,))[0]
band = [el_ci(F, -np.log(1 - q), [C95], True, na_se(F, -np.log(1 - q)))[0] for q in grid]
```

A limit that is infinite, or lies outside the identifiable range [−max T₂, max T₁], is not determined
within follow-up and should be reported as such. Passing `False` as the fourth argument of `el_ci` fixes
the coefficient at its estimate (plug-in PLEL); `mode=0` gives the unsmoothed PROEL-U.

## Reproducing the results

### Real data (a few minutes on a laptop)

```bash
python run_realdata.py --out-dir results_realdata                     # main analysis, kappa = 0.7
python run_realdata.py --out-dir results_realdata --eps-rule sym      # symmetric slope quotient
python run_realdata.py --out-dir results_realdata --kappa 1.0         # bandwidth sensitivity
python fig_realdata.py results_realdata/realdata_results.json
python checks/check_common_beta.py                                    # common-coefficient tests
python checks/check_ph.py                                             # within-group PH tests
```

The reported outputs are in `results/realdata/`.

### Tables from the included summaries (seconds)

```bash
python paper/build_revision_tables.py results/k07/summary.json results/k1/summary.json tables_out
```

The remaining simulation tables (coverage, lengths, mean statistic, fixed-grid bands, bandwidth study)
were written by `merge_results.py` and are in `results/k07/tables/` and `results/k1/tables/`. The
manuscript versions show the same numbers; they omit the superscript counts of non-bounded intervals,
which are reported separately in the supplementary boundedness tables.

### Full simulation study (cluster)

About 400 CPU-hours per bandwidth. Edit the `YOUR_ACCOUNT`, `YOUR_PARTITION` and `YOUR_EMAIL` placeholders
in `slurm/*.sh`, then, from the repository root:

```bash
bash slurm/setup_env_hpc.sh                        # one-time: creates ~/proel_env and runs the self-test
sbatch slurm/submit_realdata.sh
K07=$(sbatch --parsable slurm/submit_sim_k07.sh)   # main analysis, kappa = 0.7 (610 tasks)
K1=$(sbatch --parsable slurm/submit_sim_k1.sh)     # kappa = 1 sensitivity (480 tasks)
sbatch --dependency=afterany:${K07}:${K1} slurm/submit_merge.sh
python check_progress.py --run k07                 # prints the sbatch line for any missing tasks
```

Interrupted tasks resume where they stopped. If `check_progress.py` reports errored replications,
recompute them with `repair_errors.py --raw results_k07/raw --kappa 0.7` (or the κ = 1 folder) and rerun
the merge.

### Numerical checks

```bash
python validate_endpoints.py --reps 100                           # endpoint search vs dense scan, simulated data
python checks/validate_endpoints_realdata.py results/realdata/realdata_results.json
python checks/newton_fallback_check/check.py                      # Newton fallback count, real data
```

## Reproducibility notes

- Replication r of chunk k of scenario s uses `numpy.random.SeedSequence([20261008, s, k, r])`, so results
  do not depend on how tasks are split, resumed or scheduled. New scenarios must be appended at the end of
  `scenarios.build()`.
- The band critical value uses 20,000 Gaussian draws with the fixed seed 20251008, so it is a deterministic
  function of the data.
- Bandwidth: hᵢ = κ · sd(log event times in group i) · Dᵢ^(−1/3), with κ = 0.7 in the main analysis.
- The slope 1/λᵢ₀{Qᵢ(p)} is estimated by a difference quotient of the smoothed Breslow quantile function with
  half-span 0.5 · c_p · Dᵢ^(−1/5); the upper point is capped at 0.999 · Λ̂ᵢ₀(∞).
- A level p is estimable when Λ̂ᵢ₀(∞) > c_p = −log(1 − p) in both groups.

## Data

- NCCTG lung cancer: R package `survival` (`lung`); 227 patients after excluding one with a missing ECOG
  score (Loprinzi et al., 1994).
- VA lung cancer trial: StatLib (`veteran`) (Kalbfleisch and Prentice, 2002).
- GBSG2: R package `TH.data` (Schumacher et al., 1994).

## License

MIT; see `LICENSE`.
