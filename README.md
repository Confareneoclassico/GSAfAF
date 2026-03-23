# OT-GSA Fairness Audit

Optimal Transport Global Sensitivity Analysis (OT-GSA) applied to two algorithmic decision systems: the **COMPAS recidivism risk score** and the **CMS Hospital Readmissions Reduction Program (HRRP)** penalty algorithm.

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
│       ├── Readmission Reduction.csv     # FY2016 / Download 2018
│       ├── HOSPITAL_QUARTERLY_...csv     # FY2017 / Download 2019
│       ├── 9n3s-kdb3.csv                 # FY2018 / Download 2020
│       ├── FY_2021_...csv  …  FY_2025_...csv
│       ├── data_dictionary.md
│       └── README.md                     # download instructions for HGI files
│
├── src/
│   ├── ot_fairness_audit.py              # Core OT-GSA algorithm
│   ├── compas_analysis.py                # COMPAS audit  ← ready to run
│   │
│   │   ── CMS pipeline (run in order) ──
│   ├── cms_loader.py                     # Step 1 – harmonise raw CMS CSVs
│   ├── cms_workflow.py                   # Step 2 – merge, feature engineering, OT-GSA
│   ├── cms_analysis.py                   # Step 3 – temporal visualisations
│   └── cms_single_group_analysis.py      # Step 4 – single-group temporal trends
│
├── results/
│   ├── compas/                           # COMPAS outputs
│   └── cms/                             # CMS outputs
│
├── docs/
│   └── methodology.md
├── notebooks/                            # (optional Jupyter notebooks)
├── validation/                           # Validation scripts vs R gsaot package
└── requirements.txt
```

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. COMPAS analysis (self-contained — runs immediately)

```bash
python src/compas_analysis.py
```

Outputs saved to `results/compas/`.

### 3. CMS analysis (requires data preparation first)

The CMS pipeline processes raw CMS HRRP CSVs that are already in `data/cms/`.
An optional merge with Hospital General Information (HGI) files enables
structural features (hospital type, ownership, quality rating). See
`data/cms/README.md` for HGI download instructions.

Run the pipeline in order:

```bash
# Step 1 – Harmonise 8 raw CMS vintages into one prepared CSV
python src/cms_loader.py

# Step 2 – Merge with HGI (optional), engineer features, run OT-GSA
python src/cms_workflow.py

# Step 3 – Temporal visualisations (post-Cures shock, fragility quadrant)
python src/cms_analysis.py

# Step 4 – Single-group temporal analysis (High-Penalty hospitals only)
python src/cms_single_group_analysis.py
```

`cms_analysis.py` will automatically trigger `cms_workflow.py` if the
prepared dataset does not yet exist, so steps 2–3 can also be run together:

```bash
python src/cms_analysis.py   # triggers cms_workflow if needed
```

---

## CMS data pipeline overview

The four CMS scripts correspond to the preparation stages that were required
before the main analysis could run:

| Script | Role | Input | Output |
|--------|------|-------|--------|
| `cms_loader.py` | Load & harmonise 8 raw CMS vintages (inconsistent filenames, column names, rolling windows) | `data/cms/*.csv` | `data/cms/cms_hrrp_prepared.csv` |
| `cms_workflow.py` | Merge with HGI, engineer features (Volume_Log, Prior_ERR, etc.), run OT-GSA | `cms_hrrp_prepared.csv` | `results/cms/ot_indices_temporal.csv` + `cms_hrrp_final_prepared.csv` |
| `cms_analysis.py` | Temporal OT-GSA visualisations | `cms_hrrp_final_prepared.csv` | `results/cms/*.png` + summary CSVs |
| `cms_single_group_analysis.py` | Single-group temporal trends within High-Penalty hospitals | `ot_indices_temporal.csv` | `results/cms/cms_single_group_*.{csv,png}` |

---

## Key findings

### COMPAS
- Proxy features (race-correlated demographics) show high OT indices for both FPR and FNR, consistent with documented disparate impact.
- Infrastructure features are stable and low-sensitivity across counterfactual comparisons.

### CMS HRRP
- Low-Penalty hospitals show zero variance in prediction errors — only the High-Penalty group is informative for OT-GSA.
- Socioeconomic proxy features (poverty-state, Medicaid expansion, region) increase in sensitivity during COVID-Recovery, suggesting growing disparate impact post-pandemic.
- The 21st Century Cures Act transition (FY2018) introduces a measurable shock in feature sensitivities for volatile and proxy features.

---

## Citation

If you use this code, please cite:

> [Paper citation — to be added upon acceptance]

OT-GSA algorithm validated against the R package `gsaot` (Chiani et al., 2025).

---

## License

MIT
