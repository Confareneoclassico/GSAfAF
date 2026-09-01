# COMPAS Dataset

Source: ProPublica "Machine Bias" investigation (2016); file
`compas-scores-two-years.csv` from https://github.com/propublica/compas-analysis
Location: Broward County, Florida (2013–2014)
Records: 7,214 raw → 5,278 after filtering (African-American and Caucasian
defendants; 6,172 before the race restriction)

See `data_dictionary.md` for variable descriptions.

## Filtering criteria (ProPublica methodology)
- Charge degree: Felony or Misdemeanor
- Assessment type: Risk of Recidivism
- Days between screening and arrest: −30 to +30
- Race: African-American or Caucasian
- COMPAS decile score: not missing

## Feature sets used in the paper
- Canonical six: `age`, `priors_count`, `juv_fel_count`, `juv_misd_count`,
  `juv_other_count`, `c_days_from_compas` (`compas_analysis.py`)
- Expanded nine: the six plus `sex_binary`, `charge_felony`,
  `jail_length_days` (`compas_robustness.py --check expanded_features`)

## Citation
Angwin, J., Larson, J., Mattu, S., & Kirchner, L. (2016). Machine Bias. ProPublica.
