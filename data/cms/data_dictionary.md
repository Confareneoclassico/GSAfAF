# Data Dictionary — CMS HRRP (`results/cms/cms_hrrp_final_prepared.csv`)

### Overview
- **Source**: Centers for Medicare & Medicaid Services — Hospital Readmissions
  Reduction Program (HRRP) vintages and Hospital General Information (HGI)
- **Scope**: U.S. acute-care hospitals, fiscal years 2016–2023 (download years 2018–2025)
- **Unit of analysis**: one record per hospital, condition, and policy era
  (about 26,800 records; roughly 3,200 hospitals)
- **Purpose**: longitudinal audit of the penalty algorithm's error-generating
  process across the 21st Century Cures Act transition
- **License**: public domain (U.S. government data)
- **Citation**: CMS, https://data.cms.gov/provider-data/topics/hospitals

### Policy eras

| Era | Fiscal years | High-Penalty FPR stratum | High-Penalty FNR stratum |
|---|---|---|---|
| Pre-Cures | 2016–2017 | 3,106 | 4,011 |
| Post-Cures | 2018–2023 (incl. COVID-19 window) | 3,216 | 3,071 |

Only the High-Penalty group carries error variance; Low-Penalty records are
retained in the file but are not audited (ceiling effect, paper Section 3.3).

### Identifiers and outcomes

| Variable | Type | Values | Description |
|---|---|---|---|
| `Facility ID` | string | zero-padded CCN | CMS Certification Number (normalised before merging) |
| `Measure Name` | categorical | 6 conditions | Harmonised across vintages (underscore form) |
| `Fiscal_Year` | int | 2016–2023 | Federal fiscal year of the vintage |
| `Era` | categorical | Pre-Cures, Post-Cures | Policy era |
| `ERR` | continuous | | Excess readmission ratio |
| `Hospital_Group` | categorical | High-Penalty, Low-Penalty | Penalty status |
| `True_High_Risk` | binary | 0, 1 | Elevated readmission risk (ground truth) |
| `Is_FP`, `Is_FN` | binary | 0, 1 | False positive / false negative indicators |

### Features (column order used throughout the code)

| Variable | Category | Type | Description | Missing handling |
|---|---|---|---|---|
| `Hospital_Type_Numeric` | Stable | categorical | Facility type | constant within High-Penalty group (zero-variance feature) |
| `Ownership_Numeric` | Stable | categorical | Ownership type | from most recent HGI record |
| `Has_Emergency` | Stable | binary | Emergency department present | from most recent HGI record |
| `Quality_Rating` | Moderate | ordinal 1–5 | CMS overall star rating | from most recent HGI record |
| `Uses_EHR` | Moderate | binary | EHR meaningful use | not reported in recent HGI vintages; near-constant (≈3% positive) |
| `Volume_Log` | Moderate | continuous | log(1 + discharges) | suppressed counts median-filled (flagged by `Discharges_Suppressed`) |
| `Discharges_Suppressed` | Moderate | binary | Discharge count suppressed by CMS | — |
| `Prior_ERR` | Volatile | continuous | Same hospital–condition ERR in the previous distinct fiscal year | no prior exists for Pre-Cures rows (median-filled, hence constant there by construction) |
| `High_Poverty_State` | Proxy | binary | State poverty rate > 15% (ACS 2018–2022) | — |
| `Medicaid_Expansion_State` | Proxy | binary | ACA Medicaid expansion state | — |
| `Region` | Proxy | categorical 1–3 | 1 = Northeast, 2 = Mixed, 3 = South/Rural | — |

Records whose HGI match failed (about 0.2%) are excluded.

### Preparation pipeline (`src/cms_prepare.py`)
Stage A: HGI vintages combined, facility identifiers normalised, most recent
record per hospital retained and asserted unique. Stage B: HRRP vintages
harmonised, measure names unified, most recent fiscal year kept per
hospital–condition within each era (two-snapshot design), penalty groups and
error indicators derived. Stage C: left merge on the normalised identifier
with fan-out guards, feature engineering, save.

### Correction record (August 2026)
An earlier pipeline version left facility identifiers unnormalised before
the HGI deduplication, so two conflicting HGI records per hospital survived
to the merge and duplicated most units; `Prior_ERR`, computed by a row shift
on that frame, inherited each unit's own ERR for half the sample. The current
pipeline corrects both; the diagnostic and corrected sensitivity analysis are
in `src/cms_duplication_diagnostic.py`.

### Usage in the paper
Tables 8–9 and Figures 2–3 use all eleven features above.
