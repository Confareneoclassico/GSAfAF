# CMS Hospital Readmissions Reduction Program Dataset

Source: Centers for Medicare & Medicaid Services (public domain)
Period: fiscal years 2016–2023 (download years 2018–2025)
Analysis records: about 26,800 hospital–condition–era snapshots from roughly
3,200 hospitals (see `data_dictionary.md`)

## Files included

Raw HRRP vintages, processed by `src/cms_prepare.py` (Stage B):

| Download year | Filename | Fiscal year | Era |
|---|---|---|---|
| 2018 | `Readmission Reduction.csv` | FY2016 | Pre-Cures |
| 2019 | `HOSPITAL_QUARTERLY_QUALITYMEASURE_RRP_HOSPITAL.csv` | FY2017 | Pre-Cures |
| 2020 | `9n3s-kdb3.csv` | FY2018 | Post-Cures |
| 2021 | `FY_2021_Hospital_Readmissions_Reduction_Program_Hospital.csv` | FY2019 | Post-Cures |
| 2022 | `FY_2022_Hospital_Readmissions_Reduction_Program_Hospital.csv` | FY2020 | Post-Cures |
| 2023 | `FY_2023_Hospital_Readmissions_Reduction_Program_Hospital.csv` | FY2021 | Post-Cures |
| 2024 | `FY_2024_Hospital_Readmissions_Reduction_Program_Hospital.csv` | FY2022 | Post-Cures |
| 2025 | `FY_2025_Hospital_Readmissions_Reduction_Program_Hospital.csv` | FY2023 | Post-Cures |

Hospital General Information (HGI) files `2018_HGI.csv` … `2025_HGI.csv`
(downloaded from https://data.cms.gov/provider-data/topics/hospitals) are
included and processed by `src/cms_prepare.py` (Stage A); they are required
for the structural, quality, and proxy features used in the paper.

## Policy eras

Two eras are used. The Cures Act adoption (FY2018) is the substantive
milestone; the pandemic window is folded into Post-Cures, since the narrow
post-adoption vintages alone are too small for stable estimates.

| Era | Fiscal years | Description |
|---|---|---|
| Pre-Cures | FY2016–FY2017 | Baseline penalty regime |
| Post-Cures | FY2018–FY2023 | After the 21st Century Cures Act (SES-stratified peer groups), including the COVID-19 window |

## Preparation notes

- Measure names are harmonised across vintages (hyphen and underscore
  variants of the same six conditions) before any deduplication.
- Each vintage reports a rolling 3-year window; overlapping windows are
  resolved by keeping the most recent fiscal-year record per
  hospital–condition *within each era*, i.e. one Pre-Cures and one
  Post-Cures snapshot per hospital–condition (the two-snapshot design).
- HGI facility identifiers are normalised (zero-padded CCN) before the
  most-recent-record deduplication, and the merge asserts one HGI record
  per hospital and an unchanged row count (fan-out guards).
- `Prior_ERR` is the same hospital–condition's excess readmission ratio in
  the previous distinct fiscal year; Pre-Cures rows have no prior by
  construction and are median-filled.
- `Uses_EHR` is not reported in recent HGI vintages and is near-constant
  under the most-recent-record rule.

## Generated files

- `data/cms/Hospital_General_Information_Combined.csv` — Stage A output
- `data/cms/cms_hrrp_prepared.csv` — Stage B output (pre-merge; used by the
  calibration check)
- `results/cms/cms_hrrp_final_prepared.csv` — Stage C output; the dataset
  every downstream CMS script consumes

These are shipped for convenience and regenerate exactly from
`python src/cms_prepare.py`.

## Citation

Centers for Medicare & Medicaid Services. Hospital Readmissions Reduction
Program and Hospital General Information.
https://data.cms.gov/provider-data/topics/hospitals
