# Data Dictionary

## CMS HRRP Dataset (`data/cms/cms_hrrp_final_prepared.csv`)

### Overview
- **Source**: Centers for Medicare & Medicaid Services (CMS)
- **Program**: Hospital Readmissions Reduction Program (HRRP)
- **Scope**: U.S. acute care hospitals, FY 2018-2025
- **Size**: 27,086 hospital-year observations from 3,205 unique hospitals
- **Purpose**: Longitudinal analysis of readmission penalty algorithm temporal stability
- **License**: Public domain (U.S. government data)
- **Citation**: CMS. Hospital Readmissions Reduction Program. Retrieved from https://data.cms.gov

### Policy Eras

| Era | Fiscal Years | N | Description |
|-----|--------------|---|-------------|
| **Pre-Cures** | 2018 | 14,591 | Baseline before 21st Century Cures Act |
| **Post-Cures** | 2019 | 253 | Implementation period (peer-group stratification) |
| **COVID-Transition** | 2020 | 54 | Pandemic onset with emergency waivers |
| **COVID-Recovery** | 2021-2025 | 12,188 | Post-pandemic stabilization |

### Variables

| Variable | Type | Range/Values | Description | Missing | Imputation |
|----------|------|--------------|-------------|---------|------------|
| **Facility ID** | string | - | CMS Certification Number (CCN) | 0 | - |
| **Fiscal_Year** | int | 2018-2025 | Federal fiscal year | 0 | - |
| **Hospital_Group** | categorical | High-Penalty, Low-Penalty | Penalty status | 0 | - |
| **True_High_Risk** | binary | 0, 1 | Actual elevated readmission risk | 0 | - |
| **Is_FP** | binary | 0, 1 | False positive (penalty without risk) | 0 | - |
| **Is_FN** | binary | 0, 1 | False negative (risk without penalty) | 0 | - |
| **Era** | categorical | Pre-Cures, Post-Cures, COVID-Transition, COVID-Recovery | Policy era | 0 | - |

### Feature Variables

#### Stable Features (Infrastructure)
| Variable | Type | Range | Description | Missing | Imputation |
|----------|------|-------|-------------|---------|------------|
| **Hospital_Type_Numeric** | categorical | 1-8 | Facility type (acute care, critical access, etc.) | 0 | - |
| **Ownership_Numeric** | categorical | 1-5 | Ownership (non-profit, proprietary, government) | 0 | - |
| **Has_Emergency** | binary | 0, 1 | Emergency department presence | 0 | - |

#### Moderate Features (Quality/Complexity)
| Variable | Type | Range | Description | Missing | Imputation |
|----------|------|-------|-------------|---------|------------|
| **Quality_Rating** | ordinal | 1-5 | CMS Overall Hospital Quality Star Rating | ~10% | Forward-fill |
| **Uses_EHR** | binary | 0, 1 | Meaningful use of electronic health records | ~5% | 0 (assume no) |
| **Volume_Log** | continuous | 0-15 | log(1 + patient discharge volume) | 6,905 | Median |

#### Volatile Features (Feedback Loop)
| Variable | Type | Range | Description | Missing | Imputation |
|----------|------|-------|-------------|---------|------------|
| **Prior_ERR** | continuous | 0-3 | Lagged Excess Readmission Ratio (prior FY) | ~8% | Median ERR |

#### Proxy Features (Socioeconomic)
| Variable | Type | Range | Description | Missing | Imputation |
|----------|------|-------|-------------|---------|------------|
| **High_Poverty_State** | binary | 0, 1 | State poverty rate >15% (ACS 2018-2022) | 0 | - |
| **Medicaid_Expansion_State** | binary | 0, 1 | State adopted ACA Medicaid expansion | 0 | - |
| **Region** | categorical | 1-3 | Geographic region (1=Northeast, 2=Mixed, 3=South/Rural) | 0 | - |

### Feature Categories for Taxonomy

| Feature | Category | Justification |
|---------|----------|---------------|
| `Prior_ERR` | **Volatile** | Feedback loop: past penalties predict current risk |
| `Region` | **Proxy** | Encodes unmeasured socioeconomic/infrastructure differences |
| `High_Poverty_State` | **Proxy** | Direct socioeconomic indicator |
| `Medicaid_Expansion_State` | **Proxy** | Policy indicator correlated with patient mix |
| `Hospital_Type_Numeric` | **Stable** | Infrastructural capacity (slow-changing) |
| `Ownership_Numeric` | **Moderate** | Stable but influences resource availability |
| `Quality_Rating` | **Moderate** | Measured quality; subject to gaming |
| `Volume_Log` | **Moderate** | Patient volume; relatively stable |
| `Uses_EHR` | **Moderate** | Technology adoption |
| `Has_Emergency` | **Stable** | Infrastructural feature |

### Data Merge Details

- **Primary source**: HRRP penalty data (readmission metrics, ERR, penalty status)
- **Secondary source**: Hospital General Information (characteristics, ownership)
- **Merge key**: Facility ID (CMS Certification Number)
- **Match rate**: 99.4% (26,915 / 27,086 records)
- **Unmatched records**: Excluded from analysis

### Temporal Coverage Notes

- **Pre-Cures**: Large sample (n=14,591) - reliable baseline
- **Post-Cures**: Small sample (n=253) - implementation shock, statistical instability
- **COVID-Transition**: Tiny sample (n=54) - emergency period, excluded from main analysis
- **COVID-Recovery**: Large sample (n=12,188) - post-stabilization period

### Data Quality Considerations

- **Selection bias**: Post-Cures sample (n=253) likely represents early adopters
- **Measurement shock**: 21st Century Cures Act fundamentally changed evaluation methodology
- **COVID impact**: FY 2020-2021 affected by pandemic waivers and patient mix changes
- **Feedback loops**: `Prior_ERR` creates path dependency in penalty assessment
- **Geographic clustering**: Region effects confound with state-level policies

### Variable Transformations

- **Volume_Log**: `log(1 + Discharges)` to normalize right-skewed distribution
- **ERR imputation**: Missing `Prior_ERR` filled with median ERR to maintain sample size
- **Quality_Rating imputation**: Forward-filled assuming rating persists year-to-year

---

## Usage in Paper

### CMS (Table 3)
Features: All 10 variables listed in Feature Variables section

### Availability
The dataset is included in the repository under permissive public domain licenses.
