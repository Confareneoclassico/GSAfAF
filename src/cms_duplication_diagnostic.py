"""
CMS pipeline diagnostic: HGI merge duplication and Prior_ERR self-leakage
==========================================================================

It computes the corrected per-stratum OT indices. Runs from the prepared CSV alone; an
optional final section probes the root cause on the raw HGI files when
they are present.

A related structural fact: 'Measure Name' is not harmonised across
vintages (hyphen vs underscore variants of the same six conditions,
12 distinct strings). The loader's "most recent fiscal year per
(hospital, condition)" deduplication therefore keeps one record per
naming variant — in effect one Pre-Cures (FY2017-era, hyphen) and one
Post-Cures (FY2023-era, underscore) snapshot per hospital-condition,
which is what makes the two-era design possible at all. After
harmonisation, 12,376 hospital-conditions are observed in both eras.

Corrected sensitivity (Section 5 below): deduplicate to one row per
(Facility, harmonised Measure, Fiscal_Year), recompute Prior_ERR as the
same hospital-condition's ERR in the previous *distinct* fiscal year
(median-filled where no prior exists), and recompute all OT indices under
both choices of surviving HGI record. Headline outcome:

Usage:
    python src/cms_duplication_diagnostic.py
Outputs:
    results/cms/diagnostics/duplication_summary.txt
    results/cms/diagnostics/cms_dedup_sensitivity.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).parent.parent
RESULTS_DIR = PROJECT_ROOT / 'results' / 'cms'
DIAG_DIR = RESULTS_DIR / 'diagnostics'
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from ot_fairness_audit import MinMaxScaler, ot_indices_1d_python

FEATS = ['Hospital_Type_Numeric', 'Ownership_Numeric', 'Has_Emergency',
         'Quality_Rating', 'Uses_EHR', 'Volume_Log', 'Discharges_Suppressed',
         'Prior_ERR', 'High_Poverty_State', 'Medicaid_Expansion_State', 'Region']

PUBLISHED = {  # Table 8 values (Pre-FPR, Pre-FNR, Post-FPR, Post-FNR)
    'Prior_ERR': [.58, .55, .58, .57], 'Volume_Log': [.19, .26, .27, .34],
    'Discharges_Suppressed': [.11, .09, .19, .18], 'Quality_Rating': [.09, .10, .15, .20],
    'Ownership_Numeric': [.05, .10, .04, .12], 'Region': [.02, .06, .11, .04],
    'High_Poverty_State': [.02, .01, .10, .01], 'Medicaid_Expansion_State': [.00, .04, .04, .04],
    'Has_Emergency': [.02, .00, .03, .00], 'Uses_EHR': [.01, .00, .00, .02],
    'Hospital_Type_Numeric': [0, 0, 0, 0],
}


def log(lines, msg=''):
    print(msg)
    lines.append(msg)


def main():
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    lines = []
    df = pd.read_csv(RESULTS_DIR / 'cms_hrrp_final_prepared.csv', low_memory=False)
    raw_key = ['Facility ID', 'Measure Name', 'Fiscal_Year']

    # ---- 1. duplication census -------------------------------------------
    log(lines, '=' * 76)
    log(lines, '1. DUPLICATION CENSUS')
    log(lines, '=' * 76)
    unit_size = df.groupby(raw_key)['ERR'].transform('size')
    census = df.groupby(raw_key).size().value_counts().sort_index().to_dict()
    log(lines, f'rows: {len(df):,} | hospitals: {df["Facility ID"].nunique():,} '
               f'| distinct (facility, measure, FY) units: {df.groupby(raw_key).ngroups:,}')
    log(lines, f'rows per unit: {census}')
    log(lines, f"'Measure Name' distinct strings: {df['Measure Name'].nunique()} "
               f"(hyphen/underscore variants of 6 conditions)")

    # ---- 2. within-pair conflicts ----------------------------------------
    log(lines, '\n' + '=' * 76)
    log(lines, '2. WITHIN-PAIR FIELD CONFLICTS')
    log(lines, '=' * 76)
    pairs = df[unit_size == 2].sort_values(raw_key)
    first = pairs.groupby(raw_key).nth(0).reset_index(drop=True)
    second = pairs.groupby(raw_key).nth(1).reset_index(drop=True)
    for c in ['ERR', 'Predicted_Rate', 'Discharges', 'Era', 'Hospital_Group',
              'True_High_Risk', 'Is_FP', 'Is_FN', 'Volume_Log', 'Discharges_Suppressed',
              'Hospital_Type_Numeric', 'Ownership_Numeric', 'Has_Emergency',
              'Quality_Rating', 'Uses_EHR', 'High_Poverty_State',
              'Medicaid_Expansion_State', 'Region']:
        a, b = first[c], second[c]
        if pd.api.types.is_numeric_dtype(a):
            dis = (~np.isclose(a.astype(float), b.astype(float), equal_nan=True)).mean()
        else:
            dis = (a.astype(str) != b.astype(str)).mean()
        log(lines, f'  {c:<26} {dis * 100:5.1f}% disagree')

    # ---- 3. Prior_ERR leakage --------------------------------------------
    log(lines, '\n' + '=' * 76)
    log(lines, '3. PRIOR_ERR SELF-LEAKAGE')
    log(lines, '=' * 76)
    eq = np.isclose(df['Prior_ERR'], df['ERR'], atol=1e-12)
    log(lines, f'Prior_ERR == ERR exactly: {eq.sum():,} rows ({eq.mean() * 100:.1f}% of all; '
               f'{eq[unit_size == 2].mean() * 100:.1f}% of doubled rows, '
               f'{eq[unit_size == 1].mean() * 100:.1f}% of singletons)')

    # ---- 4. stratum sizes: rows vs units ---------------------------------
    log(lines, '\n' + '=' * 76)
    log(lines, '4. STRATUM SIZES (published rows vs distinct units)')
    log(lines, '=' * 76)
    for era in ['Pre-Cures', 'Post-Cures']:
        for et, tv in [('FPR', 0), ('FNR', 1)]:
            m = ((df['Era'] == era) & (df['Hospital_Group'] == 'High-Penalty')
                 & (df['True_High_Risk'] == tv))
            log(lines, f'  {era} {et}: rows={int(m.sum()):,}  '
                       f'distinct units={df[m].groupby(raw_key).ngroups:,}')

    # ---- 5. corrected sensitivity ----------------------------------------
    log(lines, '\n' + '=' * 76)
    log(lines, '5. CORRECTED SENSITIVITY (dedup + proper Prior_ERR)')
    log(lines, '=' * 76)
    df['Measure_Key'] = df['Measure Name'].str.replace('-', '_', regex=False)
    key = ['Facility ID', 'Measure_Key', 'Fiscal_Year']
    err_fy = df.groupby(key, as_index=False)['ERR'].first().sort_values(key)
    err_fy['Prior_ERR_fixed'] = err_fy.groupby(['Facility ID', 'Measure_Key'])['ERR'].shift(1)
    fy_counts = err_fy.groupby(['Facility ID', 'Measure_Key']).size().value_counts().sort_index()
    log(lines, f'per (facility, harmonised measure) fiscal-year counts: {fy_counts.to_dict()}')

    results, records = {}, []
    for variant, picker in [('A', 0), ('B', -1)]:
        d = df.sort_values(key).groupby(key, as_index=False).nth(picker).reset_index(drop=True)
        d = d.merge(err_fy[key + ['Prior_ERR_fixed']], on=key, how='left')
        if variant == 'A':
            for era in ['Pre-Cures', 'Post-Cures']:
                sub = d[d['Era'] == era]
                cov = sub['Prior_ERR_fixed'].notna().mean()
                if cov > 0:
                    ok = sub.dropna(subset=['Prior_ERR_fixed'])
                    rho = spearmanr(ok['Prior_ERR_fixed'], ok['ERR'])[0]
                    log(lines, f'  {era}: prior coverage {cov * 100:.1f}%, '
                               f'Spearman(prior, ERR) = {rho:.3f}')
        d['Prior_ERR'] = d['Prior_ERR_fixed'].fillna(err_fy['ERR'].median())
        rows = {}
        for era in ['Pre-Cures', 'Post-Cures']:
            era_df = d[d['Era'] == era]
            X = MinMaxScaler().fit_transform(era_df[FEATS].copy())
            for et, tv, ec in [('FPR', 0, 'Is_FP'), ('FNR', 1, 'Is_FN')]:
                m = ((era_df['Hospital_Group'] == 'High-Penalty')
                     & (era_df['True_High_Risk'] == tv))
                res = ot_indices_1d_python(X[m.values],
                                           era_df.loc[m, ec].values.reshape(-1, 1), M=25, p=2)
                rows[f'{era[:4]}-{et}'] = dict(zip(FEATS, res['indices'])) | {'n': int(m.sum())}
                for f in FEATS:
                    records.append({'Variant': variant, 'Stratum': f'{era[:4]}-{et}',
                                    'Feature': f, 'OT_Index': rows[f'{era[:4]}-{et}'][f],
                                    'N': int(m.sum())})
        results[variant] = rows

    strata = list(results['A'].keys())
    log(lines, f"\n{'feature':<26} {'published':<22} {'corrected A':<22} {'corrected B':<22}")
    for f in FEATS:
        p = ' '.join(f'{v:.2f}' for v in PUBLISHED[f])
        a = ' '.join(f"{results['A'][s][f]:.2f}" for s in strata)
        b = ' '.join(f"{results['B'][s][f]:.2f}" for s in strata)
        log(lines, f'{f:<26} {p:<22} {a:<22} {b:<22}')
    log(lines, f"\ncorrected stratum sizes: {{s: results['A'][s]['n'] for s in strata}}"
        .replace("{s: results['A'][s]['n'] for s in strata}",
                 str({s: results['A'][s]['n'] for s in strata})))

    pd.DataFrame(records).to_csv(DIAG_DIR / 'cms_dedup_sensitivity.csv', index=False)
    (DIAG_DIR / 'duplication_summary.txt').write_text('\n'.join(lines) + '\n')
    print(f"\nSaved: {DIAG_DIR / 'duplication_summary.txt'}")
    print(f"Saved: {DIAG_DIR / 'cms_dedup_sensitivity.csv'}")

    # ---- 6. optional root-cause probe on raw HGI files -------------------
    hgi_files = sorted((PROJECT_ROOT / 'data' / 'cms').glob('*_HGI.csv'))
    if hgi_files:
        print('\n' + '=' * 76)
        print('6. RAW HGI ROOT-CAUSE PROBE (ID formats per vintage)')
        print('=' * 76)
        for fp in hgi_files:
            head = pd.read_csv(fp, nrows=200, dtype=str)
            id_col = next((c for c in head.columns if c.strip().lower()
                           in ('facility id', 'provider id', 'facility_id', 'provider_id')), None)
            if id_col is None:
                print(f'  {fp.name}: no facility-id column recognised'); continue
            ids = head[id_col].dropna().astype(str)
            padded = ids.str.match(r'^0\d{5}$').mean()
            print(f'  {fp.name}: id column {id_col!r}, zero-padded share (first 200 rows): '
                  f'{padded * 100:.0f}%, example: {ids.iloc[0]!r}')
        print('\nIf the zero-padded share differs across vintages, the same hospital '
              'appears under two Facility_ID spellings, both of which survive the '
              '"most recent" HGI deduplication and then match after zfill in the '
              'Stage-C merge — producing the observed fan-out.')
    else:
        print('\n(raw HGI files not present — skipping root-cause probe)')


if __name__ == '__main__':
    main()
