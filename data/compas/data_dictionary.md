# Data Dictionaries

## COMPAS Dataset (`data/compas/compas_recidivism_data.csv`)

### Overview
- **Source**: ProPublica "Machine Bias" Investigation (2016)
- **Scope**: Broward County, Florida, 2013-2014
- **Size**: 7,214 raw records → 6,172 after filtering
- **Purpose**: Recidivism risk assessment algorithm audit
- **License**: Public domain
- **Citation**: Angwin, J., Larson, J., Mattu, S., & Kirchner, L. (2016). Machine Bias. ProPublica.

### Filtering Criteria (ProPublica Methodology)
Records included if:
1. Charge degree: Felony (F) or Misdemeanor (M)
2. Assessment type: "Risk of Recidivism"
3. Days between screening and arrest: -30 to +30
4. Race: African-American or Caucasian
5. COMPAS decile score: Not missing

### Variables Used in Analysis

| Variable | Type | Range/Values | Description | Missing |
|----------|------|--------------|-------------|---------|
| **id** | int | 1-11757 | Unique defendant identifier | 0 |
| **age** | int | 18-96 | Defendant age at COMPAS assessment | 0 |
| **race** | categorical | African-American, Caucasian | Self-reported race | 0 |
| **sex** | categorical | Male, Female | Defendant sex | 0 |
| **priors_count** | int | 0-38 | Number of prior offenses | 0 |
| **juv_fel_count** | int | 0-5 | Juvenile felony count | 0 |
| **juv_misd_count** | int | 0-3 | Juvenile misdemeanor count | 0 |
| **juv_other_count** | int | 0-5 | Juvenile other offense count | 0 |
| **c_days_from_compas** | int | -30 to +30 | Days from COMPAS to charge (filtered) | 0 |
| **decile_score** | int | 1-10 | COMPAS risk decile (1=low, 10=high) | 0* |
| **two_year_recid** | binary | 0, 1 | Actual recidivism within 2 years (ground truth) | 0 |
| **c_charge_degree** | categorical | F, M | Charge degree (Felony/Misdemeanor) | 0* |
| **type_of_assessment** | categorical | Risk of Recidivism, Risk of Violence | Assessment type | 0* |

\* After filtering

### Derived Variables (Created in Analysis)

| Variable | Type | Formula | Description |
|----------|------|---------|-------------|
| **is_high_risk** | binary | `decile_score >= 5` | COMPAS prediction (1=high risk) |
| **is_fp** | binary | `(is_high_risk==1) & (two_year_recid==0)` | False positive indicator |
| **is_fn** | binary | `(is_high_risk==0) & (two_year_recid==1)` | False negative indicator |

### Feature Categories for Taxonomy

| Feature | Category | Justification |
|---------|----------|---------------|
| `priors_count` | **Proxy** | Encodes differential policing patterns (Goel et al., 2016) |
| `juv_fel_count` | **Proxy** | Encodes early-life policing exposure |
| `juv_misd_count` | **Proxy** | Encodes early-life policing exposure |
| `c_days_from_compas` | **Volatile** | Procedurally determined (court scheduling) |
| `age` | **Legitimate** | Stable demographic with established causal relationship |
| `juv_other_count` | **Moderate** | Unclear causal mechanism |

### Data Quality Notes

- **Temporal coverage**: 2013-2014 (historical, pre-algorithmic reform)
- **Geographic limitation**: Single county (Broward, FL) - may not generalize
- **Racial categories**: Limited to binary comparison (African-American vs Caucasian)
- **Ground truth**: 2-year recidivism based on arrest records (not convictions)
- **Missing mechanism**: `decile_score` missing for assessments not matching "Risk of Recidivism"

---

## Usage in Paper

### COMPAS (Table 1)
Features: `age`, `priors_count`, `juv_fel_count`, `juv_misd_count`, `juv_other_count`, `c_days_from_compas`

### Availability
The dataset is included in the repository under permissive public domain licenses.
