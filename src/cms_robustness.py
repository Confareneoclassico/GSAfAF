"""
CMS OT-GSA Robustness Suite
==============================
This is the CMS counterpart to compas_robustness.py; functions with the same
names in that file implement the same method, applied to CMS's
(Era, Hospital_Group, Error_Type) stratification instead of COMPAS's four
fixed groups.

Each check answers one specific reviewer question:
  bootstrap        Confidence intervals / bootstrap uncertainty
  m_p_sensitivity  Joint (M,p) sensitivity via ANOVA decomposition, not OAT
  benchmark        SHAP / Sobol' convergent-validity comparison
  permutation      Null-distribution significance test, complementing bootstrap CIs
  sparse_bins      How sparse/small partitions are treated --
                   most informative here, since this is where the categorical
                   partitioning branch (binary-collapse fix) actually activates
  runtime          Real-world timing for the full CMS pipeline
  calibration      Does CMS's own Predicted_Rate track the true empirical
                   readmission rate (Readmissions/Discharges), by era --
                   supports the "measurement system shock" defense against
                   "the underlying model just got worse" as a confound
  sample_size      Empirical derivation of the n>=1000 sample-size guidance
  region_ownership_shock  Is the Post-Cures shock uniform across regions/
                   ownership types, or concentrated (policy-implementation-
                   bias alternative explanation)?
  counterfactual   Scenario tables: remove Region / all proxies / Prior_ERR,
                   and replace Prior_ERR with a 3-year rolling average. Backs the
                   manuscript's "full scenario tables in the repository"

(No CMS-specific synthetic-validation check: ground-truth recovery is a
property of the algorithm, not the dataset, so compas_robustness.py's
`synthetic` check already covers it -- rerunning it here would test
nothing new.)

Usage:
    python src/cms_robustness.py                       # run every check
    python src/cms_robustness.py --check bootstrap      # run one check
    python src/cms_robustness.py --check bootstrap benchmark  # several

Requires cms_prepare.py already run once so
results/cms/cms_hrrp_final_prepared.csv exists; every check loads that
file directly (or rebuilds it via cms_prepare if absent). Outputs land in
results/cms/robustness/, except the counterfactual scenario tables, which
go to results/cms/ alongside the main pipeline outputs.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data' / 'cms'
RESULTS_DIR = PROJECT_ROOT / 'results' / 'cms' / 'robustness'
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from ot_fairness_audit import MinMaxScaler, ot_indices_1d_python, build_partition_r_exact
from compas_robustness import (  # reuse the exact same routines COMPAS uses
    bootstrap_subset, anova_decomposition, normalize, compute_shap, compute_sobol,
    permutation_null, M_GRID, P_GRID, THRESHOLDS, SPARSE_THRESHOLD,
)

GROUPS = ['High-Penalty', 'Low-Penalty']
ERROR_TYPES = [('FPR', 'Is_FP', 0), ('FNR', 'Is_FN', 1)]


# ============================================================================
# Shared setup
# ============================================================================

# Canonical CMS feature taxonomy and column order (identical to
# cms_prepare.engineer_features and cms_analysis.ALL_FEATURES).
CMS_FEATURE_METADATA = {
    'stable':   ['Hospital_Type_Numeric', 'Ownership_Numeric', 'Has_Emergency'],
    'moderate': ['Quality_Rating', 'Uses_EHR', 'Volume_Log', 'Discharges_Suppressed'],
    'volatile': ['Prior_ERR'],
    'proxy':    ['High_Poverty_State', 'Medicaid_Expansion_State', 'Region'],
}
CMS_FEATURE_COLS = (CMS_FEATURE_METADATA['stable'] + CMS_FEATURE_METADATA['moderate']
                    + CMS_FEATURE_METADATA['volatile'] + CMS_FEATURE_METADATA['proxy'])


def load_cms_dataset():
    """Load results/cms/cms_hrrp_final_prepared.csv (written by
    cms_prepare.py), rebuilding it via cms_prepare.main() if absent.
    Returns (df_final, feature_cols, feature_metadata, X) where X is the
    MinMax-scaled feature matrix in the canonical column order."""
    prepared = PROJECT_ROOT / 'results' / 'cms' / 'cms_hrrp_final_prepared.csv'
    if prepared.exists():
        print(f"Loading prepared dataset: {prepared}")
        df_final = pd.read_csv(prepared)
        feature_cols = list(CMS_FEATURE_COLS)
        feature_metadata = {k: list(v) for k, v in CMS_FEATURE_METADATA.items()}
    else:
        print(f"{prepared} not found — running cms_prepare.main() to build it …")
        from cms_prepare import main as prepare_main
        df_final, feature_cols, feature_metadata = prepare_main()
    scaler = MinMaxScaler()
    X = np.asarray(scaler.fit_transform(df_final[feature_cols].copy()))
    return df_final, feature_cols, feature_metadata, X


def load_hrrp_prepared():
    """Load the stage-B HRRP dataset (data/cms/cms_hrrp_prepared.csv,
    written by cms_prepare.prepare_hrrp), rebuilding it from the raw
    vintages via cms_prepare if absent. This is the pre-merge, all-hospital
    dataset; the calibration check deliberately uses it rather than the
    merged analysis dataset (see the comment in run_calibration_analysis)."""
    prepared = DATA_DIR / 'cms_hrrp_prepared.csv'
    if prepared.exists():
        print(f"Loading prepared HRRP data: {prepared}")
        return pd.read_csv(prepared)
    print(f"{prepared} not found — running cms_prepare.prepare_hrrp() to build it …")
    from cms_prepare import prepare_hrrp
    return prepare_hrrp(DATA_DIR)


def iter_strata(df_final, min_sample_size=30):
    """Yield (era, group, error_type, mask) for every (Era, Hospital_Group,
    Error_Type) stratum with n >= min_sample_size and non-zero outcome
    variance. Low-Penalty strata are typically zero-variance and get
    skipped here exactly as in the main pipeline."""
    for era in df_final['Era'].dropna().unique():
        era_mask = df_final['Era'] == era
        for group in GROUPS:
            for error_type, error_col, target_val in ERROR_TYPES:
                mask = era_mask & (df_final['Hospital_Group'] == group) & (df_final['True_High_Risk'] == target_val)
                n = int(mask.sum())
                if n < min_sample_size:
                    continue
                y = df_final.loc[mask, error_col].values.astype(float)
                if np.nanvar(y) == 0:
                    continue
                yield era, group, error_type, mask


def iter_cms_strata_xy(df_final, X, min_sample_size=30):
    """Convenience wrapper: yield (era, group, error_type, X_subset, y_subset)."""
    for era, group, error_type, mask in iter_strata(df_final, min_sample_size):
        error_col = 'Is_FP' if error_type == 'FPR' else 'Is_FN'
        yield era, group, error_type, X[mask.values], df_final.loc[mask, error_col].values.astype(float)


# ============================================================================
# CHECK: bootstrap
# ============================================================================

def run_bootstrap(B=500, M=25, p=2, seed=42, min_sample_size=30):
    df_final, feature_cols, _, X = load_cms_dataset()

    records, stability_records = [], []
    n_strata = 0
    for era, group, error_type, X_subset, y_subset in iter_cms_strata_xy(df_final, X, min_sample_size):
        n_strata += 1
        n = len(y_subset)
        print(f"  [{n_strata}] {era} / {group} / {error_type}: n={n}")
        point = ot_indices_1d_python(X_subset, y_subset.reshape(-1, 1), M=M, p=p)['indices']
        boot = bootstrap_subset(X_subset, y_subset, B=B, M=M, p=p, seed=seed)

        for k, feature in enumerate(feature_cols):
            vals = boot[:, k]
            vals = vals[~np.isnan(vals)]
            if len(vals) == 0:
                continue
            lo, hi = np.percentile(vals, [2.5, 97.5])
            records.append({
                'Era': era, 'Group': group, 'Error_Type': error_type, 'Feature': feature,
                'N': n, 'Point_Estimate': point[k],
                'Bootstrap_Mean': np.mean(vals), 'Bootstrap_SE': np.std(vals, ddof=1),
                'CI_2.5%': lo, 'CI_97.5%': hi, 'CI_width': hi - lo,
            })
            for thr in THRESHOLDS:
                p_exceed = np.mean(vals > thr)
                stability_records.append({
                    'Era': era, 'Group': group, 'Error_Type': error_type, 'Feature': feature,
                    'N': n, 'Point_Estimate': point[k], 'Threshold': thr,
                    'Point_Exceeds': point[k] > thr, 'P(bootstrap > threshold)': p_exceed,
                    'Threshold_Stable': (p_exceed > 0.95) or (p_exceed < 0.05),
                })

    ci_df, stab_df = pd.DataFrame(records), pd.DataFrame(stability_records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ci_df.to_csv(RESULTS_DIR / 'bootstrap_ci.csv', index=False)
    stab_df.to_csv(RESULTS_DIR / 'bootstrap_threshold_stability.csv', index=False)
    if len(stab_df):
        print(f"\n{(~stab_df['Threshold_Stable']).sum()} / {len(stab_df)} not threshold-stable.")
    return ci_df, stab_df


# ============================================================================
# CHECK: m_p_sensitivity
# ============================================================================

def run_m_p_sensitivity(min_sample_size=30):
    df_final, feature_cols, _, X = load_cms_dataset()

    grid_records = []
    n_strata = 0
    for era, group, error_type, X_subset, y_subset in iter_cms_strata_xy(df_final, X, min_sample_size):
        n_strata += 1
        print(f"  [{n_strata}] {era} / {group} / {error_type}: running {len(M_GRID)}x{len(P_GRID)} grid")
        for M in M_GRID:
            for p in P_GRID:
                res = ot_indices_1d_python(X_subset, y_subset.reshape(-1, 1), M=M, p=p)
                for k, feature in enumerate(feature_cols):
                    grid_records.append({'Era': era, 'Group': group, 'Error_Type': error_type,
                                          'Feature': feature, 'N': X_subset.shape[0],
                                          'M': M, 'p': p, 'OT_Index': res['indices'][k]})

    grid_df = pd.DataFrame(grid_records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    grid_df.to_csv(RESULTS_DIR / 'M_p_sensitivity_grid.csv', index=False)

    decomp_records = []
    for (era, group, error_type, feature), sub in grid_df.groupby(['Era', 'Group', 'Error_Type', 'Feature']):
        pivot = sub.pivot(index='M', columns='p', values='OT_Index').reindex(index=M_GRID, columns=P_GRID)
        decomp = anova_decomposition(pivot.values)
        decomp_records.append({'Era': era, 'Group': group, 'Error_Type': error_type, 'Feature': feature,
                                'Mean_OT_Index': np.nanmean(pivot.values), **decomp})

    decomp_df = pd.DataFrame(decomp_records)
    decomp_df.to_csv(RESULTS_DIR / 'M_p_sensitivity_decomposition.csv', index=False)
    return grid_df, decomp_df


# ============================================================================
# CHECK: benchmark
# ============================================================================

def run_benchmark(M=25, p=2, seed=42, min_sample_size=100, n_base=256):
    df_final, feature_cols, _, X = load_cms_dataset()

    comparison_records, corr_records = [], []
    n_strata = 0
    for era, group, error_type, X_subset, y_subset in iter_cms_strata_xy(df_final, X, min_sample_size):
        n_strata += 1
        n = len(y_subset)
        print(f"  [{n_strata}] {era} / {group} / {error_type} (n={n})")

        ot_idx = ot_indices_1d_python(X_subset, y_subset.reshape(-1, 1), M=M, p=p)['indices']
        shap_idx, clf = compute_shap(X_subset, y_subset, feature_cols, seed=seed)
        sobol_idx = compute_sobol(clf, X_subset, feature_cols, n_base=n_base, seed=seed)
        ot_n, shap_n, sobol_n = normalize(ot_idx), normalize(shap_idx), normalize(sobol_idx)

        for k, feature in enumerate(feature_cols):
            comparison_records.append({
                'Era': era, 'Group': group, 'Error_Type': error_type, 'Feature': feature, 'N': n,
                'OT_Index': ot_idx[k], 'OT_Index_norm': ot_n[k],
                'SHAP_mean_abs': shap_idx[k], 'SHAP_norm': shap_n[k],
                'Sobol_ST': sobol_idx[k], 'Sobol_ST_norm': sobol_n[k],
            })

        rho_os, _ = spearmanr(ot_idx, shap_idx)
        rho_ok, _ = spearmanr(ot_idx, sobol_idx)
        rho_sk, _ = spearmanr(shap_idx, sobol_idx)
        top_ot, top_shap, top_sobol = (feature_cols[int(np.argmax(v))] for v in (ot_idx, shap_idx, sobol_idx))
        corr_records.append({
            'Era': era, 'Group': group, 'Error_Type': error_type, 'N': n,
            'Spearman_OT_vs_SHAP': rho_os, 'Spearman_OT_vs_Sobol': rho_ok, 'Spearman_SHAP_vs_Sobol': rho_sk,
            'Top_feature_OT': top_ot, 'Top_feature_SHAP': top_shap, 'Top_feature_Sobol': top_sobol,
            'All_three_agree_on_top': len({top_ot, top_shap, top_sobol}) == 1,
        })

    comp_df, corr_df = pd.DataFrame(comparison_records), pd.DataFrame(corr_records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(RESULTS_DIR / 'benchmark_comparison.csv', index=False)
    corr_df.to_csv(RESULTS_DIR / 'benchmark_rank_correlation.csv', index=False)
    return comp_df, corr_df


# ============================================================================
# CHECK: permutation
# ============================================================================

def run_permutation_test(n_perm=500, M=25, p=2, seed=42, min_sample_size=30):
    df_final, feature_cols, _, X = load_cms_dataset()

    records = []
    n_strata = 0
    for era, group, error_type, X_subset, y_subset in iter_cms_strata_xy(df_final, X, min_sample_size):
        n_strata += 1
        n = len(y_subset)
        print(f"  [{n_strata}] {era} / {group} / {error_type} (n={n})")
        point = ot_indices_1d_python(X_subset, y_subset.reshape(-1, 1), M=M, p=p)['indices']
        for k, feature in enumerate(feature_cols):
            null_vals = permutation_null(X_subset[:, k], y_subset, n_perm=n_perm, M=M, p=p, seed=seed + k)
            observed = point[k]
            p_value = (np.sum(null_vals >= observed) + 1) / (n_perm + 1)
            records.append({
                'Era': era, 'Group': group, 'Error_Type': error_type, 'Feature': feature, 'N': n,
                'Observed_OT_Index': observed, 'Null_mean': null_vals.mean(), 'Null_SD': null_vals.std(),
                'Null_95th_pct': np.percentile(null_vals, 95), 'p_value': p_value,
                'Significant_at_0.05': p_value < 0.05,
            })

    results_df = pd.DataFrame(records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_DIR / 'permutation_test.csv', index=False)
    return results_df


# ============================================================================
# CHECK: sparse_bins
# ============================================================================

def run_sparse_bin_diagnostic(M=25, min_sample_size=30):
    df_final, feature_cols, _, X = load_cms_dataset()

    records = []
    n_strata = 0
    for era, group, error_type, X_subset, y_subset in iter_cms_strata_xy(df_final, X, min_sample_size):
        n_strata += 1
        n = X_subset.shape[0]
        partitions = build_partition_r_exact(X_subset, M)
        for k, feature in enumerate(feature_cols):
            _, bin_counts = np.unique(partitions[:, k], return_counts=True)
            n_sparse = int(np.sum(bin_counts < SPARSE_THRESHOLD))
            records.append({
                'Era': era, 'Group': group, 'Error_Type': error_type, 'Feature': feature,
                'N': n, 'M_requested': M, 'n_bins_realized': len(bin_counts),
                'min_bin_size': int(bin_counts.min()), 'max_bin_size': int(bin_counts.max()),
                'median_bin_size': float(np.median(bin_counts)), 'n_bins_below_5': n_sparse,
                'pct_obs_in_sparse_bins': float(bin_counts[bin_counts < SPARSE_THRESHOLD].sum() / n),
            })

    results_df = pd.DataFrame(records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_DIR / 'sparse_bin_diagnostic.csv', index=False)
    return results_df


# ============================================================================
# CHECK: runtime
# ============================================================================

def run_runtime_complexity(M=25, p=2, min_sample_size=30):
    t0_load = time.perf_counter()
    df_final, feature_cols, _, X = load_cms_dataset()
    load_time = time.perf_counter() - t0_load
    print(f"Data loading + feature prep: {load_time:.3f}s ({len(df_final):,} rows, {len(feature_cols)} features)")

    t0_compute = time.perf_counter()
    n_strata = 0
    for era, group, error_type, X_subset, y_subset in iter_cms_strata_xy(df_final, X, min_sample_size):
        n_strata += 1
        ot_indices_1d_python(X_subset, y_subset.reshape(-1, 1), M=M, p=p)
    compute_time = time.perf_counter() - t0_compute
    print(f"OT-GSA computation across {n_strata} strata: {compute_time:.3f}s")

    results_df = pd.DataFrame([{
        'n_rows': len(df_final), 'n_features': len(feature_cols), 'n_strata': n_strata, 'M': M,
        'load_seconds': load_time, 'compute_seconds': compute_time,
        'total_seconds': load_time + compute_time,
        'ms_per_stratum': compute_time / n_strata * 1000 if n_strata else None,
    }])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_DIR / 'runtime_real_world.csv', index=False)
    return results_df


# ============================================================================
# CHECK: calibration
# ============================================================================

def run_calibration_analysis(n_bins=10, min_sample_size=30):
    # Uses raw HRRP data (step1 only), deliberately NOT the True_High_Risk /
    # Predicted_High_Risk labels used for the main OT-GSA analysis -- those
    # are both derived from ERR/Expected_Rate at different quantile cutoffs,
    # which would make a calibration check circular. Readmissions/Discharges
    # is a genuine, independent empirical outcome.
    df = load_hrrp_prepared()
    required = ['Era', 'Predicted_Rate', 'Discharges', 'Readmissions']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing required columns for calibration check: {missing}")

    df = df.dropna(subset=['Predicted_Rate', 'Discharges', 'Readmissions'])
    df = df[df['Discharges'] > 0]
    df['Empirical_Rate'] = df['Readmissions'] / df['Discharges']
    df['Predicted_Rate_norm'] = df['Predicted_Rate'] / 100.0 if df['Predicted_Rate'].median() > 1.5 else df['Predicted_Rate']

    records, curve_records = [], []
    for era in list(df['Era'].dropna().unique()) + ['ALL']:
        sub = df if era == 'ALL' else df[df['Era'] == era]
        if len(sub) < min_sample_size:
            print(f"  Skipping {era}: n={len(sub)} < {min_sample_size}")
            continue
        pred, emp = sub['Predicted_Rate_norm'].values, sub['Empirical_Rate'].values
        pearson_r, _ = pearsonr(pred, emp)
        spearman_r, _ = spearmanr(pred, emp)
        mae = float(np.mean(np.abs(pred - emp)))
        bias = float(np.mean(pred - emp))
        records.append({'Era': era, 'N': len(sub), 'Pearson_r': pearson_r, 'Spearman_r': spearman_r,
                         'MAE': mae, 'Mean_bias_pred_minus_empirical': bias,
                         'Mean_predicted_rate': pred.mean(), 'Mean_empirical_rate': emp.mean()})
        print(f"{era:20s} (n={len(sub):6d}): Pearson r={pearson_r:.3f}  MAE={mae:.4f}  bias={bias:+.4f}")

        bin_edges = np.unique(np.quantile(pred, np.linspace(0, 1, n_bins + 1)))
        bin_ids = np.digitize(pred, bin_edges[1:-1])
        for b in range(len(bin_edges) - 1):
            mask = bin_ids == b
            if mask.sum() == 0:
                continue
            curve_records.append({'Era': era, 'bin': b, 'n': int(mask.sum()),
                                   'mean_predicted': float(pred[mask].mean()),
                                   'mean_empirical': float(emp[mask].mean())})

    results_df, curve_df = pd.DataFrame(records), pd.DataFrame(curve_records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_DIR / 'calibration_analysis.csv', index=False)
    curve_df.to_csv(RESULTS_DIR / 'calibration_curve_data.csv', index=False)
    return results_df, curve_df


# ============================================================================
# CHECK: sample_size — empirical derivation of the n>=1000 guidance (CMS)
# ============================================================================

def run_sample_size_derivation(N_grid=None, R=250, M=25, p=2, seed=42, min_sample_size=30):
    """
    CMS counterpart to compas_robustness.run_sample_size_derivation. Uses
    the largest available (Era, Group, Error_Type) stratum at runtime as
    the representative case, with Prior_ERR (established top driver,
    permutation-significant in every stratum) and Uses_EHR (never
    permutation-significant in any stratum) as the strong/weak feature
    pair, mirroring the COMPAS design.
    """
    if N_grid is None:
        N_grid = [100, 250, 500, 1000, 2000, 4000, 6000, 8000]

    df_final, feature_cols, _, X = load_cms_dataset()
    strata = list(iter_strata(df_final, min_sample_size=min_sample_size))
    if not strata:
        print("No qualifying strata found.")
        return pd.DataFrame()

    # Pick the largest stratum as the representative case
    sizes = [(era, group, error_type, int(mask.sum())) for era, group, error_type, mask in strata]
    era, group, error_type, n_full = max(sizes, key=lambda t: t[3])
    mask = next(m for e, g, et, m in strata if (e, g, et) == (era, group, error_type))
    error_col = 'Is_FP' if error_type == 'FPR' else 'Is_FN'
    X_full = X[mask.values]
    y_full = df_final.loc[mask, error_col].values.astype(float)
    print(f"Representative stratum: {era} / {group} / {error_type}, n={n_full}")

    rep_features = {}
    if 'Prior_ERR' in feature_cols:
        rep_features['Prior_ERR'] = feature_cols.index('Prior_ERR')
    if 'Uses_EHR' in feature_cols:
        rep_features['Uses_EHR'] = feature_cols.index('Uses_EHR')

    rng = np.random.default_rng(seed)
    records = []
    for feat_name, k in rep_features.items():
        for N in N_grid:
            N = min(N, n_full)
            vals = np.zeros(R)
            for r in range(R):
                idx = rng.integers(0, n_full, size=N)
                ys = y_full[idx]
                if np.nanvar(ys) == 0:
                    vals[r] = 0.0
                    continue
                res = ot_indices_1d_python(X_full[idx], ys.reshape(-1, 1), M=M, p=p)
                vals[r] = res['indices'][k]
            lo, hi = np.percentile(vals, [2.5, 97.5])
            cv = vals.std(ddof=1) / vals.mean() if vals.mean() > 1e-9 else np.nan
            records.append({'Feature': feat_name, 'N': N, 'R': R,
                             'mean': vals.mean(), 'SE': vals.std(ddof=1),
                             'CI_width': hi - lo, 'CV': cv})
            print(f"  {feat_name:20s} N={N:5d}: mean={vals.mean():.4f}  CI_width={hi-lo:.4f}  CV={cv:.3f}")

    results_df = pd.DataFrame(records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_DIR / 'sample_size_derivation.csv', index=False)
    print(f"\nSaved: {RESULTS_DIR / 'sample_size_derivation.csv'}")
    return results_df


# ============================================================================
# CHECK: region_ownership_shock — is the Post-Cures shock uniform, or
# concentrated in specific regions/ownership types? (policy-implementation-
# bias alternative explanation)
# ============================================================================

def run_region_ownership_shock(M=25, p=2, min_sample_size=100):
    """
    If the shift is a broad measurement-system effect, it should appear fairly 
    uniformly across regions and ownership types;
    if it's concentrated in specific ones, that's evidence consistent with
    implementation-bias as a contributing factor. This reruns the
    Pre-vs-Post-Cures mean-OT-index comparison separately for each Region
    and each Ownership_Numeric category (High-Penalty group only, both
    error types pooled), skipping categories below min_sample_size.
    """
    df_final, feature_cols, _, X = load_cms_dataset()
    records = []

    for stratify_col in ['Region', 'Ownership_Numeric']:
        if stratify_col not in feature_cols:
            print(f"  {stratify_col} not in feature set, skipping")
            continue
        col_idx = feature_cols.index(stratify_col)
        # Use the ORIGINAL (unscaled) column for grouping, not the
        # MinMax-scaled version used for the OT-GSA input matrix
        raw_col = df_final[stratify_col]

        for value in sorted(raw_col.dropna().unique()):
            for era in df_final['Era'].dropna().unique():
                mask = (
                    (df_final['Era'] == era)
                    & (df_final['Hospital_Group'] == 'High-Penalty')
                    & (raw_col == value)
                    & (df_final['True_High_Risk'].isin([0, 1]))
                )
                n = int(mask.sum())
                if n < min_sample_size:
                    continue
                for error_type, error_col in [('FPR', 'Is_FP'), ('FNR', 'Is_FN')]:
                    error_mask = mask & (df_final['True_High_Risk'] == (0 if error_type == 'FPR' else 1))
                    n_err = int(error_mask.sum())
                    if n_err < min_sample_size:
                        continue
                    X_subset = X[error_mask.values]
                    y_subset = df_final.loc[error_mask, error_col].values.astype(float)
                    if np.nanvar(y_subset) == 0:
                        continue
                    res = ot_indices_1d_python(X_subset, y_subset.reshape(-1, 1), M=M, p=p)
                    mean_ot = float(np.mean(res['indices']))
                    records.append({
                        'Stratify_by': stratify_col, 'Value': value, 'Era': era,
                        'Error_Type': error_type, 'N': n_err, 'Mean_OT_Index_all_features': mean_ot,
                    })
                    print(f"  {stratify_col}={value} / {era} / {error_type} (n={n_err}): "
                          f"mean OT index = {mean_ot:.4f}")

    results_df = pd.DataFrame(records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_DIR / 'region_ownership_shock.csv', index=False)
    print(f"\nSaved: {RESULTS_DIR / 'region_ownership_shock.csv'}")

    if len(results_df):
        pivot = results_df.pivot_table(index=['Stratify_by', 'Value'], columns='Era',
                                        values='Mean_OT_Index_all_features', aggfunc='mean')
        print("\nPre vs Post-Cures mean OT index by subgroup:")
        print(pivot)
    return results_df




# ============================================================================
# CHECK: counterfactual — scenario tables
# ============================================================================
# By construction each feature's OT index is computed from its own partition
# alone, so removing or modifying one feature changes no other feature's
# index; aggregate summaries over a changed feature set shift by composition
# only (manuscript Section 2.1). These tables document that behaviour and
# quantify the one substantive scenario (the 3-year rolling-average
# replacement of Prior_ERR).

RESULTS_CMS = PROJECT_ROOT / 'results' / 'cms'


def compute_rolling_err(df, window=3):
    """Compute 3-year rolling average of ERR to stabilize the volatile feature."""
    df_sorted = df.sort_values(['Facility ID', 'Measure Name', 'Fiscal_Year'])

    # Compute rolling mean within each hospital
    df_sorted['Prior_ERR_3yr'] = (
        df_sorted.groupby(['Facility ID', 'Measure Name'])['ERR']
        .transform(lambda x: x.rolling(window=window, min_periods=1).mean().shift(1))
    )

    # Fill missing with overall median
    df_sorted['Prior_ERR_3yr'] = df_sorted['Prior_ERR_3yr'].fillna(df_sorted['ERR'].median())

    return df_sorted


def run_counterfactual(M=25, p=2):
    df, _, feature_metadata, _ = load_cms_dataset()

    all_features = (feature_metadata['stable'] + feature_metadata['moderate'] +
                    feature_metadata['volatile'] + feature_metadata['proxy'])

    print("\n[STEP 1] Computing stabilized Prior_ERR (3-year rolling average)...")
    df = compute_rolling_err(df, window=3)

    scenarios = {
        'Baseline': {
            'description': 'Original features (all 11)',
            'features': all_features,
            'modifications': None
        },
        'Remove_Region': {
            'description': 'Remove Region (most temporally fragile proxy)',
            'features': [f for f in all_features if f != 'Region'],
            'modifications': 'remove_region'
        },
        'Remove_All_Proxies': {
            'description': 'Remove all socioeconomic proxies',
            'features': [f for f in all_features if f not in feature_metadata['proxy']],
            'modifications': 'remove_proxies'
        },
        'Remove_Volatile': {
            'description': 'Remove Prior_ERR (feedback loop)',
            'features': [f for f in all_features if f != 'Prior_ERR'],
            'modifications': 'remove_volatile'
        },
        'Stabilize_Prior_ERR': {
            'description': 'Replace Prior_ERR with 3-year rolling average',
            'features': [f if f != 'Prior_ERR' else 'Prior_ERR_3yr' for f in all_features],
            'modifications': 'stabilize_err'
        }
    }

    all_scenario_results = {}
    for scenario_name, scenario in scenarios.items():
        print(f"  Scenario: {scenario_name} ({len(scenario['features'])} features)")
        feature_cols = scenario['features']
        X_raw = df[feature_cols].copy()
        scaler = MinMaxScaler()
        X = scaler.fit_transform(X_raw)
        scenario_results = []
        for era in ['Pre-Cures', 'Post-Cures']:
            if era not in df['Era'].values:
                continue
            era_df = df[df['Era'] == era]
            for error_type, error_col, target_val in [('FPR', 'Is_FP', 0), ('FNR', 'Is_FN', 1)]:
                mask = (era_df['Hospital_Group'] == 'High-Penalty') & (era_df['True_High_Risk'] == target_val)
                if mask.sum() < 30:
                    continue
                X_subset = X[df['Era'] == era][mask.values]
                Y_subset = era_df.loc[mask, error_col].values.reshape(-1, 1)
                if Y_subset.var() > 0:
                    res = ot_indices_1d_python(X_subset, Y_subset, M=M, p=p)
                    scenario_results.append({
                        'Scenario': scenario_name,
                        'Era': era,
                        'Error_Type': error_type,
                        'Features': feature_cols,
                        'OT_Indices': res['indices'],
                        'N': mask.sum()
                    })
        all_scenario_results[scenario_name] = scenario_results

    all_data = []
    for scenario_name, results in all_scenario_results.items():
        for res in results:
            for i, feature in enumerate(res['Features']):
                all_data.append({
                    'Scenario': scenario_name,
                    'Era': res['Era'],
                    'Error_Type': res['Error_Type'],
                    'Feature': feature,
                    'OT_Index': res['OT_Indices'][i],
                    'N': res['N']
                })
    results_df = pd.DataFrame(all_data)
    RESULTS_CMS.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_CMS / 'cms_counterfactual_results.csv', index=False)

    # ------------------------------------------------------------------
    # Scenario-level impact (aggregate statistics; composition effects only)
    # ------------------------------------------------------------------
    impact_data = []
    baseline_data = results_df[results_df['Scenario'] == 'Baseline']
    for scenario_name in scenarios.keys():
        if scenario_name == 'Baseline':
            continue
        scenario_data = results_df[results_df['Scenario'] == scenario_name]
        baseline_var = baseline_data.groupby('Feature')['OT_Index'].var().mean()
        scenario_var = scenario_data.groupby('Feature')['OT_Index'].var().mean()
        var_reduction = (baseline_var - scenario_var) / baseline_var * 100
        baseline_mean = baseline_data['OT_Index'].mean()
        scenario_mean = scenario_data['OT_Index'].mean()
        mean_change = (scenario_mean - baseline_mean) / baseline_mean * 100
        baseline_max = baseline_data.groupby(['Era', 'Error_Type'])['OT_Index'].max().mean()
        scenario_max = scenario_data.groupby(['Era', 'Error_Type'])['OT_Index'].max().mean()
        max_change = (scenario_max - baseline_max) / baseline_max * 100
        impact_data.append({
            'Scenario': scenario_name,
            'Description': scenarios[scenario_name]['description'],
            'N_Features': len(scenarios[scenario_name]['features']),
            'Avg_Temporal_Var_Reduction_%': var_reduction,
            'Mean_OT_Change_%': mean_change,
            'Max_OT_Change_%': max_change
        })
    impact_df = pd.DataFrame(impact_data)
    impact_df.to_csv(RESULTS_CMS / 'cms_counterfactual_impact.csv', index=False)

    # ------------------------------------------------------------------
    # Feature-level changes across scenarios
    # ------------------------------------------------------------------
    feature_changes = []
    for feature in all_features:
        baseline_vals = baseline_data[baseline_data['Feature'] == feature]['OT_Index']
        if len(baseline_vals) == 0:
            continue
        baseline_mean = baseline_vals.mean()
        baseline_var = baseline_vals.var()
        for scenario_name in ['Remove_Region', 'Remove_All_Proxies', 'Stabilize_Prior_ERR']:
            scenario_data_feat = results_df[
                (results_df['Scenario'] == scenario_name) &
                (results_df['Feature'] == feature)
            ]
            if len(scenario_data_feat) > 0:
                scenario_mean = scenario_data_feat['OT_Index'].mean()
                scenario_var = scenario_data_feat['OT_Index'].var()
                feature_changes.append({
                    'Feature': feature,
                    'Scenario': scenario_name,
                    'Baseline_Mean_OT': baseline_mean,
                    'Scenario_Mean_OT': scenario_mean,
                    'Mean_Change_%': (scenario_mean - baseline_mean) / baseline_mean * 100 if baseline_mean > 0 else 0,
                    'Baseline_Variance': baseline_var,
                    'Scenario_Variance': scenario_var,
                    'Variance_Change_%': (scenario_var - baseline_var) / baseline_var * 100 if baseline_var > 0 else 0
                })
    feature_impact_df = pd.DataFrame(feature_changes)
    feature_impact_df.to_csv(RESULTS_CMS / 'cms_counterfactual_feature_impact.csv', index=False)

    print("\nScenario impact (aggregate statistics; see manuscript Section 2.1"
          "\nfor why these are composition effects, not redistribution):")
    print(impact_df.to_string(index=False))
    print(f"\n✓ Saved: {RESULTS_CMS / 'cms_counterfactual_results.csv'}")
    print(f"✓ Saved: {RESULTS_CMS / 'cms_counterfactual_impact.csv'}")
    print(f"✓ Saved: {RESULTS_CMS / 'cms_counterfactual_feature_impact.csv'}")
    return results_df, impact_df, feature_impact_df


# ============================================================================
# CLI
# ============================================================================

CHECKS = {
    'bootstrap': run_bootstrap,
    'm_p_sensitivity': run_m_p_sensitivity,
    'benchmark': run_benchmark,
    'permutation': run_permutation_test,
    'sparse_bins': run_sparse_bin_diagnostic,
    'runtime': run_runtime_complexity,
    'calibration': run_calibration_analysis,
    'sample_size': run_sample_size_derivation,
    'region_ownership_shock': run_region_ownership_shock,
    'counterfactual': run_counterfactual,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CMS OT-GSA robustness suite")
    parser.add_argument('--check', nargs='+', choices=list(CHECKS.keys()) + ['all'],
                         default=['all'], help="Which check(s) to run (default: all)")
    args = parser.parse_args()
    to_run = list(CHECKS.keys()) if 'all' in args.check else args.check

    for name in to_run:
        print("\n" + "=" * 80)
        print(f"RUNNING: {name}")
        print("=" * 80)
        CHECKS[name]()
