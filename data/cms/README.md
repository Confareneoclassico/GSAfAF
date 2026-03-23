# CMS Hospital Readmissions Reduction Program Dataset

Source: Centers for Medicare & Medicaid Services  
Period: Fiscal Years 2016–2023 (download years 2018–2025)  
Observations: ~27,000 hospital-year records  
Hospitals: ~3,200 unique facilities  

See `data_dictionary.md` for variable descriptions.

---

## Files included in this repository

These raw CMS HRRP CSVs are processed by `src/cms_loader.py`:

| Download year | Filename | Fiscal year | Era |
|---|---|---|---|
| 2018 | `Readmission Reduction.csv` | FY2016 | Pre-Cures |
| 2019 | `HOSPITAL_QUARTERLY_QUALITYMEASURE_RRP_HOSPITAL.csv` | FY2017 | Pre-Cures |
| 2020 | `9n3s-kdb3.csv` | FY2018 | Post-Cures |
| 2021 | `FY_2021_Hospital_Readmissions_Reduction_Program_Hospital.csv` | FY2019 | Post-Cures |
| 2022 | `FY_2022_Hospital_Readmissions_Reduction_Program_Hospital.csv` | FY2020 | COVID-Transition |
| 2023 | `FY_2023_Hospital_Readmissions_Reduction_Program_Hospital.csv` | FY2021 | COVID-Recovery |
| 2024 | `FY_2024_Hospital_Readmissions_Reduction_Program_Hospital.csv` | FY2022 | COVID-Recovery |
| 2025 | `FY_2025_Hospital_Readmissions_Reduction_Program_Hospital.csv` | FY2023 | COVID-Recovery |

Note: Each file uses a rolling 3-year measurement window. `cms_loader.py` resolves
overlapping windows by retaining the most recent fiscal-year record per
hospital–condition pair.

---

## Policy eras

| Era | Fiscal years | Description |
|---|---|---|
| Pre-Cures | FY2016–FY2017 | Baseline penalty regime |
| Post-Cures | FY2018–FY2019 | After 21st Century Cures Act (SES-stratified peer groups) |
| COVID-Transition | FY2020 | Pandemic disruption |
| COVID-Recovery | FY2021–FY2023 | Post-pandemic recovery period |

---

## Optional: Hospital General Information (HGI) files

`src/cms_workflow.py` can optionally merge structural hospital features
(type, ownership, quality rating, EHR adoption) from CMS Hospital General
Information files. These are **not included** in this repository due to file
size, but can be downloaded from CMS:

1. Go to https://data.cms.gov/provider-data/topics/hospitals
2. Download "Hospital General Information" for each year 2018–2025
3. Place the files in this directory (`data/cms/`)
4. Add `merge_hgi_files.py` to `src/` (see `src/cms_workflow.py` for the
   expected interface)

If HGI files are absent, the pipeline continues with HRRP-only features:
`Prior_ERR`, `Volume_Log`, `Hospital_Group`, and era/condition metadata.

---

## Generated files (not version-controlled)

After running the pipeline:

- `data/cms/cms_hrrp_prepared.csv`  — output of `src/cms_loader.py`
- `results/cms/cms_hrrp_final_prepared.csv`  — output of `src/cms_workflow.py`
- `results/cms/ot_indices_temporal.csv`, `temporal_summary.csv`, plots, etc.

---

## Citation

Centers for Medicare & Medicaid Services. Hospital Readmissions Reduction Program.
https://data.cms.gov/provider-data/topics/hospitals
