"""
CMS HRRP Analysis Workflow
============================

Orchestrates the full data-preparation and OT-GSA pipeline for the
Hospital Readmissions Reduction Program fairness audit:

    Step 1  Load HRRP readmission data     (via cms_loader)
    Step 2  Load Hospital General Info     (merge_hgi_files — see note below)
    Step 3  Merge HRRP + HGI, diagnostics
    Step 4  Prepare feature matrix
    Step 5  Run temporal OT-GSA
    Step 6  Save results, handle single-group case

Note on Step 2 (HGI):
    Hospital General Information files are not included in this repository
    because they require a separate CMS download.  See data/cms/README.md
    for download instructions.  If HGI is unavailable, the workflow falls
    back to HRRP-only features (ERR-derived proxies only).

Outputs (results/cms/):
    - cms_hrrp_final_prepared.csv          full merged dataset
    - ot_indices_temporal.csv              raw OT indices per era/group/feature
    - cms_otsa_asymmetry.csv               group asymmetries (if two groups)
    - cms_temporal_stability.csv           temporal variance metrics
    - cms_otsa_summary_single_group.csv    summary when only one group exists

Usage:
    python src/cms_workflow.py
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR     = PROJECT_ROOT / 'data' / 'cms'
RESULTS_DIR  = PROJECT_ROOT / 'results' / 'cms'
sys.path.insert(0, str(PROJECT_ROOT / 'src'))


# ============================================================================
# STEP 1: LOAD AND PREPARE HRRP DATA
# ============================================================================

def step1_prepare_hrrp(data_dir: Path = None) -> pd.DataFrame:
    """Load and prepare HRRP readmission data via cms_loader."""
    if data_dir is None:
        data_dir = DATA_DIR

    print("=" * 80)
    print("STEP 1: PREPARING HRRP DATA")
    print("=" * 80)

    from cms_loader import main as load_hrrp

    df_hrrp = load_hrrp(
        data_dir=data_dir,
        years=list(range(2018, 2026)),
        deduplicate=True,
        save=False,   # workflow will save the merged final version
    )

    print(f"\n✓ HRRP data prepared: {len(df_hrrp):,} observations")

    # Diagnostic: confirm Hospital_Group was created by the loader
    group_cols = [c for c in df_hrrp.columns
                  if 'group' in c.lower() or 'penalty' in c.lower()]
    if group_cols:
        print(f"\n  Group columns found: {group_cols}")
        for col in group_cols:
            print(f"  {col}: {df_hrrp[col].unique()[:10]}")
    else:
        print("\n  ⚠️  No group/penalty columns found — check cms_loader.py")

    return df_hrrp


# ============================================================================
# STEP 2: LOAD HOSPITAL GENERAL INFORMATION
# ============================================================================

def step2_prepare_hgi(data_dir: Path = None) -> pd.DataFrame | None:
    """
    Load Hospital General Information (HGI) for structural features.

    Requires merge_hgi_files.py and the corresponding CMS downloads
    (see data/cms/README.md).  Returns None if HGI is unavailable so
    that the workflow can continue with HRRP-only features.
    """
    if data_dir is None:
        data_dir = DATA_DIR

    print("\n" + "=" * 80)
    print("STEP 2: PREPARING HOSPITAL CHARACTERISTICS (HGI)")
    print("=" * 80)

    try:
        from merge_hgi_files import main as load_hgi

        df_hgi = load_hgi(
            data_dir=str(data_dir),
            years=list(range(2018, 2026)),
            strategy='most_recent',
            extract_features_flag=True,
        )
        print(f"\n✓ HGI data prepared: {df_hgi['Facility_ID'].nunique():,} hospitals")
        return df_hgi

    except ImportError:
        print("\n  ⚠️  merge_hgi_files.py not found — skipping HGI merge.")
        print("      Download HGI files and add merge_hgi_files.py to src/")
        print("      to enable structural features (hospital type, ownership, etc.)")
        return None


# ============================================================================
# STEP 3: MERGE HRRP + HGI (WITH DIAGNOSTICS)
# ============================================================================

def step3_merge_datasets(
    df_hrrp: pd.DataFrame,
    df_hgi:  pd.DataFrame | None,
) -> pd.DataFrame:
    """Merge HRRP data with HGI hospital characteristics and run diagnostics."""

    print("\n" + "=" * 80)
    print("STEP 3: MERGING HRRP + HOSPITAL CHARACTERISTICS")
    print("=" * 80)

    if df_hgi is None:
        print("\n  HGI not available — continuing with HRRP-only features.")
        return df_hrrp

    print(f"\nBefore merge:")
    print(f"  HRRP: {len(df_hrrp):,} rows, "
          f"{df_hrrp['Facility ID'].nunique():,} unique hospitals")
    print(f"  HGI:  {len(df_hgi):,} rows, "
          f"{df_hgi['Facility_ID'].nunique():,} unique hospitals")

    df_merged = df_hrrp.merge(
        df_hgi,
        left_on='Facility ID',
        right_on='Facility_ID',
        how='left',
        suffixes=('', '_hgi'),
    )

    match_rate = df_merged['Facility_ID'].notna().mean() * 100
    print(f"\nAfter merge:")
    print(f"  Total rows:         {len(df_merged):,}")
    print(f"  Successful matches: {df_merged['Facility_ID'].notna().sum():,} "
          f"({match_rate:.1f}%)")

    # Feature availability check
    feature_cols = ['Hospital_Type_Numeric', 'Ownership_Numeric', 'Quality_Rating',
                    'High_Poverty_State', 'Medicaid_Expansion_State', 'Region']
    print("\n✓ Feature availability after merge:")
    for col in feature_cols:
        if col in df_merged.columns:
            n = df_merged[col].notna().sum()
            print(f"  {col}: {n:,} ({n/len(df_merged)*100:.1f}%)")

    # Hospital_Group diagnostics
    print("\n" + "=" * 80)
    print("DIAGNOSTIC: HOSPITAL GROUP DISTRIBUTION")
    print("=" * 80)

    if 'Hospital_Group' in df_merged.columns:
        print(f"\n  Overall:\n{df_merged['Hospital_Group'].value_counts().to_string()}")

        if 'Era' in df_merged.columns:
            dist = df_merged.groupby(['Era', 'Hospital_Group']).size().unstack(fill_value=0)
            print(f"\n  By era:\n{dist.to_string()}")

            print("\n  Sample size check (minimum = 30):")
            for era in df_merged['Era'].dropna().unique():
                era_df = df_merged[df_merged['Era'] == era]
                for grp in ['High-Penalty', 'Low-Penalty']:
                    n   = (era_df['Hospital_Group'] == grp).sum()
                    tag = "✓" if n >= 30 else "⚠️ "
                    print(f"    {tag} {era} — {grp}: n={n}")

        if 'Low-Penalty' not in df_merged['Hospital_Group'].unique():
            print("\n  ⚠️  WARNING: No Low-Penalty group — asymmetries cannot be computed.")
    else:
        print("\n  ❌ CRITICAL: Hospital_Group column missing after merge!")
        print("      Check cms_loader.py to confirm it creates Hospital_Group.")

    return df_merged


# ============================================================================
# STEP 4: PREPARE FEATURES FOR OT-GSA
# ============================================================================

def step4_prepare_features(df: pd.DataFrame) -> tuple:
    """Build the feature matrix and metadata dictionary."""

    print("\n" + "=" * 80)
    print("STEP 4: PREPARING FEATURES FOR OT-GSA")
    print("=" * 80)

    df = df.copy()
    stable_features   = []
    moderate_features = []
    volatile_features = []
    proxy_features    = []

    # Stable (infrastructure) — from HGI
    for col in ['Hospital_Type_Numeric', 'Ownership_Numeric', 'Has_Emergency']:
        if col in df.columns:
            stable_features.append(col)

    # Moderate (quality/volume)
    for col in ['Quality_Rating', 'Uses_EHR']:
        if col in df.columns:
            moderate_features.append(col)

    if 'Discharges' in df.columns:
        df['Volume_Log'] = np.log1p(df['Discharges'])
        moderate_features.append('Volume_Log')

    # Volatile (temporal)
    if 'ERR' in df.columns:
        df_sorted    = df.sort_values(['Facility ID', 'Fiscal_Year'])
        df['Prior_ERR'] = df_sorted.groupby('Facility ID')['ERR'].shift(1)
        df['Prior_ERR'] = df['Prior_ERR'].fillna(df['ERR'].median())
        volatile_features.append('Prior_ERR')

    # Proxy (socioeconomic geography)
    for col in ['High_Poverty_State', 'Medicaid_Expansion_State', 'Region']:
        if col in df.columns:
            proxy_features.append(col)

    all_feature_cols = (stable_features + moderate_features
                        + volatile_features + proxy_features)

    print(f"\n✓ Feature categories:")
    print(f"  STABLE   ({len(stable_features)}):   {stable_features}")
    print(f"  MODERATE ({len(moderate_features)}): {moderate_features}")
    print(f"  VOLATILE ({len(volatile_features)}): {volatile_features}")
    print(f"  PROXY    ({len(proxy_features)}):    {proxy_features}")
    print(f"\n  Total for OT-GSA: {len(all_feature_cols)}")

    # Fill missing values with column medians
    for col in all_feature_cols:
        n_missing = df[col].isna().sum()
        if n_missing > 0:
            df[col] = df[col].fillna(df[col].median())
            print(f"  Filled {n_missing:,} missing values in {col}")

    feature_metadata = {
        'stable':   stable_features,
        'moderate': moderate_features,
        'volatile': volatile_features,
        'proxy':    proxy_features,
    }
    return df, all_feature_cols, feature_metadata


# ============================================================================
# STEP 5: RUN OT-GSA TEMPORAL ANALYSIS
# ============================================================================

def step5_run_otsa(
    df:              pd.DataFrame,
    feature_cols:    list,
    min_sample_size: int = 30,
) -> dict:
    """
    Run OT-GSA for each (era, group, error-type) combination.

    Args:
        min_sample_size: Skip strata with fewer observations (default: 30).
    """
    print("\n" + "=" * 80)
    print("STEP 5: RUNNING TEMPORAL OT-GSA ANALYSIS")
    print("=" * 80)
    print(f"\nMinimum sample size: {min_sample_size}")

    from ot_fairness_audit import MinMaxScaler, ot_indices_1d_python

    scaler = MinMaxScaler()
    X      = scaler.fit_transform(df[feature_cols].copy())

    results = {}

    for era in df['Era'].dropna().unique():
        print(f"\n{'='*60}")
        print(f"Era: {era}")
        print(f"{'='*60}")

        era_mask = df['Era'] == era
        era_df   = df[era_mask]
        X_era    = X[era_mask.values]
        era_results = []

        print(f"  N = {len(era_df):,}")

        for group in ['High-Penalty', 'Low-Penalty']:
            for error_type, error_col, target_val in [
                ('FPR', 'Is_FP', 0),
                ('FNR', 'Is_FN', 1),
            ]:
                mask = (
                    (era_df['Hospital_Group'] == group) &
                    (era_df['True_High_Risk'] == target_val)
                )
                n = mask.sum()

                if n < min_sample_size:
                    print(f"  Skip {group} – {error_type}: n={n} < {min_sample_size}")
                    continue

                X_sub = X_era[mask.values]
                Y_sub = era_df.loc[mask, error_col].values.reshape(-1, 1)

                if Y_sub.var() == 0:
                    print(f"  Skip {group} – {error_type}: zero variance in outcome")
                    continue

                print(f"  Run  {group} – {error_type} (n={n})")
                res = ot_indices_1d_python(X_sub, Y_sub, M=25, p=2)

                era_results.append({
                    'Era':        era,
                    'Group':      group,
                    'Error_Type': error_type,
                    'Features':   feature_cols,
                    'OT_Indices': res['indices'],
                    'N':          n,
                })

        results[era] = era_results

    return results


# ============================================================================
# STEP 6: SAVE RESULTS AND HANDLE SINGLE-GROUP CASE
# ============================================================================

def step6_generate_results(
    results:          dict,
    feature_cols:     list,
    feature_metadata: dict,
) -> tuple:
    """
    Flatten OT-GSA results, compute group asymmetries (if both groups exist),
    and save CSV outputs to results/cms/.
    """
    print("\n" + "=" * 80)
    print("STEP 6: GENERATING RESULTS")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Flatten to long DataFrame
    all_rows = []
    for era, era_results in results.items():
        for res in era_results:
            for i, feature in enumerate(res['Features']):
                all_rows.append({
                    'Era':        res['Era'],
                    'Group':      res['Group'],
                    'Error_Type': res['Error_Type'],
                    'Feature':    feature,
                    'OT_Index':   res['OT_Indices'][i],
                    'N':          res['N'],
                })

    results_df = pd.DataFrame(all_rows)

    if results_df.empty:
        print("\n  ⚠️  No results generated — check Step 5 output.")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    print(f"\n✓ Generated {len(results_df):,} OT index measurements")

    # Save raw OT indices (always)
    raw_path = RESULTS_DIR / 'ot_indices_temporal.csv'
    results_df.to_csv(raw_path, index=False)
    print(f"✓ Saved: {raw_path}")

    # ------------------------------------------------------------------
    # Asymmetry table (requires both penalty groups)
    # ------------------------------------------------------------------
    asymmetry_rows = []
    single_group   = []

    type_map = {}
    for ftype, feats in feature_metadata.items():
        for f in feats:
            type_map[f] = ftype.upper()

    for era in results_df['Era'].unique():
        for error_type in results_df['Error_Type'].unique():
            for feature in results_df['Feature'].unique():
                sub = results_df[
                    (results_df['Era']        == era) &
                    (results_df['Error_Type'] == error_type) &
                    (results_df['Feature']    == feature)
                ]
                if len(sub) == 2:
                    high_row = sub[sub['Group'] == 'High-Penalty']
                    low_row  = sub[sub['Group'] == 'Low-Penalty']
                    if len(high_row) and len(low_row):
                        hi = high_row['OT_Index'].values[0]
                        lo = low_row['OT_Index'].values[0]
                        asymmetry_rows.append({
                            'Era':            era,
                            'Error_Type':     error_type,
                            'Feature':        feature,
                            'Feature_Type':   type_map.get(feature, 'MODERATE'),
                            'High_Penalty_OT': hi,
                            'Low_Penalty_OT':  lo,
                            'Asymmetry':       abs(hi - lo),
                        })
                elif len(sub) == 1:
                    single_group.append(
                        f"{era} – {error_type} – {feature} "
                        f"({sub['Group'].values[0]} only)"
                    )

    asymmetry_df = pd.DataFrame(asymmetry_rows)

    if asymmetry_df.empty:
        print(f"\n  ⚠️  No asymmetries computed — only one group present.")
        print(f"      Single-group cases: {len(single_group)}")
        # Save single-group summary
        summary = results_df.groupby(['Era', 'Feature']).agg(
            OT_Mean=('OT_Index', 'mean'),
            OT_Std= ('OT_Index', 'std'),
            N=      ('N', 'sum'),
        ).round(4)
        summary_path = RESULTS_DIR / 'cms_otsa_summary_single_group.csv'
        summary.to_csv(summary_path)
        print(f"  ✓ Saved single-group summary: {summary_path}")
        return results_df, pd.DataFrame(), pd.DataFrame()

    asym_path = RESULTS_DIR / 'cms_otsa_asymmetry.csv'
    asymmetry_df.to_csv(asym_path, index=False)
    print(f"✓ Saved asymmetry table: {asym_path}")
    print(f"  Mean asymmetry:  {asymmetry_df['Asymmetry'].mean():.4f}")
    print(f"  Features > 0.15: {(asymmetry_df['Asymmetry'] > 0.15).sum()}")

    # ------------------------------------------------------------------
    # Temporal stability metrics
    # ------------------------------------------------------------------
    stability_rows = []
    for feature in feature_cols:
        sub = results_df[results_df['Feature'] == feature]
        if len(sub) > 1:
            stability_rows.append({
                'Feature':           feature,
                'Avg_Magnitude':     sub['OT_Index'].mean(),
                'Temporal_Variance': sub['OT_Index'].var(),
                'Epistemic_Fragility': sub['OT_Index'].var() > 0.05,
                'N_Measurements':    len(sub),
            })

    stability_df = pd.DataFrame(stability_rows).sort_values(
        'Temporal_Variance', ascending=False
    )

    if not stability_df.empty:
        stab_path = RESULTS_DIR / 'cms_temporal_stability.csv'
        stability_df.to_csv(stab_path, index=False)
        print(f"✓ Saved temporal stability: {stab_path}")
        print("\n  Top 5 epistemically fragile features:")
        for _, row in stability_df.head(5).iterrows():
            print(f"    {row['Feature']}: σ² = {row['Temporal_Variance']:.4f}")

    return results_df, asymmetry_df, stability_df


# ============================================================================
# COMPLETE PIPELINE
# ============================================================================

def run_complete_analysis(
    data_dir:        Path = None,
    min_sample_size: int  = 30,
) -> tuple:
    """
    Run the full CMS HRRP fairness-audit pipeline.

    Args:
        data_dir:        Directory containing raw CMS CSVs (default: data/cms/).
        min_sample_size: Minimum observations per group for OT-GSA (default: 30).

    Returns:
        (df_final, results_df, asymmetry_df, stability_df)
    """
    if data_dir is None:
        data_dir = DATA_DIR

    print("=" * 80)
    print("COMPLETE CMS HRRP TEMPORAL ANALYSIS")
    print("=" * 80)

    # Step 1 – HRRP readmissions
    df_hrrp = step1_prepare_hrrp(data_dir)

    # Step 2 – Hospital General Info (optional)
    df_hgi = step2_prepare_hgi(data_dir)

    # Step 3 – Merge + diagnostics
    df_merged = step3_merge_datasets(df_hrrp, df_hgi)

    if 'Hospital_Group' not in df_merged.columns:
        print("\n❌ CANNOT PROCEED: Hospital_Group column missing after merge.")
        return None, None, None, None

    # Step 4 – Feature matrix
    df_final, feature_cols, feature_metadata = step4_prepare_features(df_merged)

    # Save merged, feature-ready dataset
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prepared_path = RESULTS_DIR / 'cms_hrrp_final_prepared.csv'
    df_final.to_csv(prepared_path, index=False)
    print(f"\n✓ Saved final prepared dataset: {prepared_path}")

    # Step 5 – OT-GSA
    results = step5_run_otsa(df_final, feature_cols, min_sample_size)

    # Step 6 – Outputs
    results_df, asymmetry_df, stability_df = step6_generate_results(
        results, feature_cols, feature_metadata
    )

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)

    return df_final, results_df, asymmetry_df, stability_df


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    df, results, asymmetry, stability = run_complete_analysis(min_sample_size=30)

    if df is not None:
        print("\n" + "=" * 80)
        print("NEXT STEPS")
        print("=" * 80)
        if asymmetry is not None and not asymmetry.empty:
            print("\n1. Review results in results/cms/")
            print("2. Run src/cms_analysis.py for temporal visualisations")
            print("3. Run src/cms_single_group_analysis.py if only one group")
        else:
            print("\n⚠️  Only one penalty group found.")
            print("   Run src/cms_single_group_analysis.py to analyse temporal")
            print("   trends within the High-Penalty group.")
