# Data Dictionary — COMPAS (`data/compas/compas_recidivism_data.csv`)

### Overview
- **Source**: ProPublica "Machine Bias" investigation (2016), `compas-scores-two-years.csv`
- **Scope**: Broward County, Florida, 2013–2014
- **Size**: 7,214 raw records → 5,278 after the five ProPublica filters (race
  restricted to African-American and Caucasian; 6,172 before that restriction)
- **Purpose**: audit of the error-generating process of a recidivism risk score
- **Terms**: redistributed for research reproducibility under ProPublica's terms
- **Citation**: Angwin, J., Larson, J., Mattu, S., & Kirchner, L. (2016). Machine Bias. ProPublica.

### Filtering criteria
1. Charge degree Felony (F) or Misdemeanor (M); 2. assessment type "Risk of
Recidivism"; 3. days between screening and arrest in [−30, +30]; 4. race
African-American or Caucasian; 5. COMPAS decile score not missing.

### Raw variables used

| Variable | Type | Values | Description |
|---|---|---|---|
| `age` | int | 18–96 | Age at COMPAS assessment |
| `race` | categorical | African-American, Caucasian | Self-reported race (stratification variable) |
| `sex` | categorical | Male, Female | Defendant sex |
| `priors_count` | int | 0–38 | Prior offenses |
| `juv_fel_count` | int | 0–5 | Juvenile felony count |
| `juv_misd_count` | int | 0–3 | Juvenile misdemeanor count |
| `juv_other_count` | int | 0–5 | Juvenile other-offense count |
| `c_days_from_compas` | int | | Days from COMPAS assessment to charge |
| `c_charge_degree` | categorical | F, M | Charge degree |
| `c_jail_in`, `c_jail_out` | datetime | | Jail admission and release timestamps |
| `decile_score` | int | 1–10 | COMPAS risk decile |
| `two_year_recid` | binary | 0, 1 | Recidivism within two years (ground truth) |

No missing values remain in the filtered sample for any feature used.

### Derived variables

| Variable | Formula | Description |
|---|---|---|
| `is_high_risk` | `decile_score >= 5` | COMPAS prediction |
| `is_fp` | `is_high_risk == 1 & two_year_recid == 0` | False positive |
| `is_fn` | `is_high_risk == 0 & two_year_recid == 1` | False negative |
| `sex_binary` | `sex == 'Male'` | Extension feature |
| `charge_felony` | `c_charge_degree == 'F'` | Extension feature |
| `jail_length_days` | `(c_jail_out − c_jail_in)` in days, clipped at 0 | Extension feature |

All features are min–max scaled before partitioning; OT indices are invariant
to monotone rescaling.

### Analysis strata (n)
African-American FPR 1,514; African-American FNR 1,661; Caucasian FPR 1,281;
Caucasian FNR 822 (FPR strata = non-recidivists, FNR strata = recidivists).

### Taxonomy sets (practitioner-specified, see paper Section 2.3)

| Set | Features | Basis |
|---|---|---|
| Documented proxies `P` | `priors_count`, `juv_fel_count`, `juv_misd_count`, `jail_length_days` | Differential policing (Goel et al., 2016); pretrial detention driven by bail decisions and ability to pay (Dobbie et al., 2018) |
| Volatile `V` | `c_days_from_compas` | Procedurally determined (court scheduling) |
| Neither | `age`, `juv_other_count`, `sex_binary`, `charge_felony` | Pattern assigned by the decision tree from the indices alone |

Resulting pattern classifications are reported in the paper (Table 6), not
fixed here.

### Data quality notes
- Single county, 2013–2014; binary racial comparison only.
- Ground truth is re-arrest within two years, not conviction.
- Canonical six features reproduce prior published audits; the expanded
  nine-feature set is used for all headline results.
