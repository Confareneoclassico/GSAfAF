# Optimal-Transport Global Sensitivity Analysis for Algorithmic Risk Auditing

Optimal-transport global sensitivity analysis (OT-GSA) applied to two algorithmic
decision systems: the **COMPAS recidivism risk score** and the **CMS Hospital
Readmissions Reduction Program (HRRP)** penalty algorithm. This repository contains
the complete, reproducible pipeline behind the manuscript *"Beyond Outcome
Disparities: Optimal-Transport Global Sensitivity Analysis for Algorithmic Risk
Auditing"*: data preparation, the OT-GSA estimator, both case-study analyses, the
full statistical-validation suites (bootstrap confidence intervals, permutation
tests, group-size matching, SHAP/Sobol' benchmarking, synthetic ground-truth
recovery, sample-size and partition profiling), and every table and figure in the
paper.

---

## Repository structure

```
.
├── data/
│   ├── compas/
│   │   ├── compas_recidivism_data.csv    # ProPublica COMPAS dataset
│   │   ├── data_dictionary.md
│   │   └── README.md
│   └── cms/
│       ├── Readmission Reduction.csv     # FY2016 vintage … FY_2025_… vintage
│       ├── 2018_HGI.csv … 2025_HGI.csv   # Hospital General Information
│       ├── data_dictionary.md
│       └── README.md                     # download instructions
│
├── src/                                  # six modules, one per pipeline role
│   ├── ot_fairness_audit.py              # core OT-GSA estimator (library)
│   ├── compas_analysis.py                # COMPAS baseline audit + taxonomy
│   ├── compas_robustness.py              # COMPAS validation suite (12 checks)
│   ├── cms_prepare.py                    # CMS data preparation (stages A–C)
│   ├── cms_analysis.py                   # CMS temporal OT-GSA + manuscript figures
│   └── cms_robustness.py                 # CMS validation suite (10 checks)
│
├── results/
│   ├── compas/                           # COMPAS outputs
│   ├── robustness/                       # COMPAS validation outputs
│   └── cms/                              # CMS outputs (+ cms/robustness/)
│
├── docs/methodology.md
├── validation/                           # cross-validation vs the R gsaot package
├── requirements.txt
└── LICENSE
```

`ot_fairness_audit.py` is a pure estimation library (no I/O, no
dataset-specific code) imported by every other script. The remaining five
scripts are the pipeline.

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

(`shap`, `SALib`, and `scikit-learn` are only needed for the `benchmark` and
`calibration` checks; everything else runs on NumPy/pandas/SciPy/Matplotlib.)

### 2. COMPAS (self-contained — runs immediately)

```bash
python src/compas_analysis.py                                # baseline audit
python src/compas_robustness.py                              # all 12 checks
python src/compas_robustness.py --check expanded_robustness  # or one at a time
```

### 3. CMS HRRP

```bash
python src/cms_prepare.py        # stages A–C → results/cms/cms_hrrp_final_prepared.csv
python src/cms_analysis.py       # temporal OT-GSA + statistics + figures
python src/cms_robustness.py     # all 10 checks (each loads the prepared CSV)
python src/cms_analysis.py --figures-only   # rebuild the confidence quadrant
                                            # once permutation results exist
```

`cms_analysis.py` triggers `cms_prepare` automatically if the prepared dataset
is absent. The confidence-quadrant figure colours features by permutation
significance tier, so it requires `cms_robustness.py --check permutation` to
have run once; the script skips it (with instructions) otherwise.

---

## Script ↔ manuscript mapping

| Manuscript artifact | Producing command | Output file(s) |
|---|---|---|
| Table 4 (synthetic recovery) | `compas_robustness.py --check synthetic` | `results/robustness/synthetic_validation.csv` |
| Table 5 (SHAP/Sobol' benchmark) | `{compas,cms}_robustness.py --check benchmark` | `benchmark_rank_correlation.csv` (both suites) |
| Table 6 (COMPAS indices + patterns) | `compas_robustness.py --check expanded_features expanded_robustness` + `compas_analysis.py` | `expanded_features.csv`, `permutation_test{,_expanded}.csv`, `taxonomy_classification.csv` |
| Table 7 (COMPAS bootstrap CIs) | `compas_robustness.py --check bootstrap expanded_robustness` | `bootstrap_ci{,_expanded}.csv` |
| Table 8 (CMS per-stratum indices) | `cms_analysis.py` + `cms_robustness.py --check permutation bootstrap` | `ot_indices_temporal.csv`, `permutation_test.csv`, `bootstrap_threshold_stability.csv` |
| Table 9 (CMS bootstrap CIs) | `cms_robustness.py --check bootstrap` | `cms/robustness/bootstrap_ci.csv` |
| Figure 2 (confidence quadrant) | `cms_analysis.py` (after permutation) | `cms_temporal_confidence_quadrant.png` |
| Figure 3 (temporal shift by category) | `cms_analysis.py` | `cms_temporal_shift.pdf` |
| §3.1 partition / sample-size / runtime | `--check m_p_sensitivity sample_size runtime sparse_bins` (both suites) | corresponding CSVs |
| §3.2 matching and age analyses | `compas_robustness.py --check asymmetry_imbalance age_interpretation` | corresponding CSVs |
| §3.3 stratified and calibration checks | `cms_robustness.py --check region_ownership_shock calibration` | corresponding CSVs |
| §3.3 counterfactual scenario tables | `cms_robustness.py --check counterfactual` | `results/cms/cms_counterfactual_{results,impact,feature_impact}.csv` |

---

## Data availability

**COMPAS** — ProPublica's `compas-scores-two-years.csv`
(<https://github.com/propublica/compas-analysis>), included as
`data/compas/compas_recidivism_data.csv`. The analysis applies ProPublica's
published filters (felony/misdemeanor charges, "Risk of Recidivism"
assessments within 30 days of arrest, African-American or Caucasian
defendants, non-missing decile scores), yielding n = 5,278.

**CMS HRRP** — eight public HRRP vintages (FY2016–FY2025 downloads) plus the
yearly Hospital General Information files; see `data/cms/README.md` for
download instructions. `cms_prepare.py` harmonises the vintages, resolves the
overlapping 3-year rolling windows, merges HGI structural features, and writes
the analysis dataset (27,086 hospital-year observations).

## Reproducibility

All stochastic procedures are seeded: bootstrap resampling uses
`default_rng(42)` per stratum, permutation tests `default_rng(42 + k)` per
(stratum, feature) with `k` the feature's column position — so the
canonical-six COMPAS results and the nine-feature extension are mutually
bit-reproducible, and every CSV in `results/` regenerates exactly from the
commands above. Developed on Python 3.11 (NumPy/pandas/SciPy/Matplotlib;
scikit-learn + shap + SALib for the benchmark checks). The OT-GSA estimator is
validated against the R package `gsaot` (Chiani et al., 2025) in
`validation/`.

---

## Key findings

### COMPAS
- Three features dominate the error-rate audit: `priors_count` (S = 0.34,
  African-American FNR), `age` (S = 0.40, Caucasian FPR), and pretrial jail
  length (S = 0.20–0.25 in every stratum) — 30 of 36 feature–stratum indices
  are permutation-significant.
- `age` carries the largest cross-group asymmetry; its FPR asymmetry is fully
  robust to exact group-size matching while the FNR asymmetry attenuates.
- `priors_count` and `jail_length_days` classify as structural amplification:
  both are documented proxies (differential policing; bail decisions and
  ability to pay).

### CMS HRRP
- Errors vary only within High-Penalty hospitals (ceiling effect), enabling a
  within-group temporal audit across the 21st Century Cures Act transition.
- A robust core of four features (`Prior_ERR`, `Discharges_Suppressed`,
  `Quality_Rating`, `Volume_Log`) shows statistically confirmed sensitivity
  increases; the socioeconomic proxies' raised point estimates mostly fail
  permutation tests.
- The pattern is *stable core, drifting periphery*: the most important feature
  (`Prior_ERR`) is also the most temporally stable, while confirmed drift
  concentrates in mid-tier features.

### Method
- Low-cardinality features are partitioned exactly on their observed values
  (one bin per value), preventing the silent collapse of binary features under
  interpolated quantile cuts.
- Each feature's index is computed from its own partition alone: removing or
  modifying one feature changes no other feature's index, so aggregate
  summaries over changing feature sets shift by composition only — the
  counterfactual scenario tables document this behaviour.

---

## Citation

If you use this code, please cite:

> [Paper citation — to be added upon acceptance]

Archived release: [![DOI](https://zenodo.org/badge/1189606696.svg)](https://doi.org/10.5281/zenodo.22229567)

https://zenodo.org/badge/1189606696.svg

## License

MIT
