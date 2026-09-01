"""
COMPAS OT-GSA Robustness Suite
=================================
Each check answers one specific question:
  bootstrap        Confidence intervals / bootstrap uncertainty
  m_p_sensitivity  Joint (M,p) sensitivity via ANOVA decomposition, not OAT
  benchmark        SHAP / Sobol' convergent-validity comparison,
                   over the canonical six and, in the same run, all nine features
  synthetic        Ground-truth recovery on data with known sensitivity structure
  permutation      Null-distribution significance test, complementing bootstrap CIs
  sparse_bins      How sparse/small partitions are treated
  runtime          Empirical scaling + real-world timing (reproducibility)
  calibration      AUC / Brier / ECE of the underlying COMPAS risk score
  sample_size      Empirical derivation of the n>=1000 sample-size guidance
  asymmetry_imbalance  Does the asymmetry metric survive group-size matching?
  age_interpretation   Mean error rate by age decile, grounding the age discussion
  expanded_features    Adds sex/charge-severity/jail-length; addresses "limited features"
  expanded_robustness  Bootstrap CIs + permutation tests over all nine features,
                       reproducing the canonical-six results bit-for-bit (seed discipline)

Usage:
    python src/compas_robustness.py                    # run every check
    python src/compas_robustness.py --check bootstrap   # run one check
    python src/compas_robustness.py --check bootstrap benchmark  # run several

Outputs land in results/robustness/, matching each check's former filename.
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
DATA_DIR = PROJECT_ROOT / 'data'
RESULTS_DIR = PROJECT_ROOT / 'results' / 'robustness'
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from ot_fairness_audit import MinMaxScaler, ot_indices_1d_python, build_partition_r_exact

FEATURE_COLS = ['age', 'priors_count', 'juv_fel_count',
                'juv_misd_count', 'juv_other_count', 'c_days_from_compas']
THRESHOLDS = [0.15, 0.20, 0.25]
M_GRID = [10, 15, 20, 25, 30, 40, 50]
P_GRID = [1, 1.5, 2, 3]
SPARSE_THRESHOLD = 5


# ============================================================================
# Shared setup
# ============================================================================

def load_compas():
    df = pd.read_csv(DATA_DIR / 'compas' / 'compas_recidivism_data.csv')
    df = df[df['c_charge_degree'].isin(['F', 'M'])]
    df = df[df['type_of_assessment'] == 'Risk of Recidivism']
    df = df[df['days_b_screening_arrest'].between(-30, 30)]
    df = df[df['race'].isin(['African-American', 'Caucasian'])]
    df = df[~df['decile_score'].isna()]
    df['is_high_risk'] = (df['decile_score'] >= 5).astype(int)
    df['is_fp'] = ((df['is_high_risk'] == 1) & (df['two_year_recid'] == 0)).astype(int)
    df['is_fn'] = ((df['is_high_risk'] == 0) & (df['two_year_recid'] == 1)).astype(int)
    return df


def get_scaled_features(df):
    scaler = MinMaxScaler()
    return np.asarray(scaler.fit_transform(df[FEATURE_COLS].copy()))


def iter_compas_strata(df, X):
    """Yield (group, error_type, X_subset, y_subset) for the 4 COMPAS strata
    used throughout this suite (African-American/Caucasian x FPR/FNR)."""
    for group in ['African-American', 'Caucasian']:
        for error_type, error_col, cond_col, cond_val in [
            ('FPR', 'is_fp', 'two_year_recid', 0),
            ('FNR', 'is_fn', 'two_year_recid', 1),
        ]:
            mask = (df['race'] == group) & (df[cond_col] == cond_val)
            yield (group, error_type,
                   X[mask.values],
                   df.loc[mask, error_col].values.astype(float))


# ============================================================================
# CHECK: bootstrap — Confidence intervals / bootstrap uncertainty
# ============================================================================

def bootstrap_subset(X_subset, y_subset, B=500, M=25, p=2, seed=0):
    """Bootstrap-resampled OT indices, shape (B, K). Reused by the
    permutation-adjacent CMS module too."""
    rng = np.random.default_rng(seed)
    n = X_subset.shape[0]
    K = X_subset.shape[1]
    boot = np.full((B, K), np.nan)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        Xb, yb = X_subset[idx], y_subset[idx]
        if np.nanvar(yb) == 0:
            boot[b, :] = 0.0
            continue
        try:
            res = ot_indices_1d_python(Xb, yb.reshape(-1, 1), M=M, p=p)
            boot[b, :] = res['indices']
        except Exception:
            boot[b, :] = np.nan
    return boot


def run_bootstrap(B=500, M=25, p=2, seed=42):
    df = load_compas()
    X = get_scaled_features(df)

    records, stability_records = [], []
    for group, error_type, X_subset, y_subset in iter_compas_strata(df, X):
        n = len(y_subset)
        print(f"  {group} / {error_type}: n={n}")
        point = ot_indices_1d_python(X_subset, y_subset.reshape(-1, 1), M=M, p=p)['indices']
        boot = bootstrap_subset(X_subset, y_subset, B=B, M=M, p=p, seed=seed)

        for k, feature in enumerate(FEATURE_COLS):
            vals = boot[:, k]
            vals = vals[~np.isnan(vals)]
            lo, hi = np.percentile(vals, [2.5, 97.5])
            records.append({
                'Group': group, 'Error_Type': error_type, 'Feature': feature,
                'N': n, 'Point_Estimate': point[k],
                'Bootstrap_Mean': np.mean(vals), 'Bootstrap_SE': np.std(vals, ddof=1),
                'CI_2.5%': lo, 'CI_97.5%': hi, 'CI_width': hi - lo,
            })
            for thr in THRESHOLDS:
                p_exceed = np.mean(vals > thr)
                stability_records.append({
                    'Group': group, 'Error_Type': error_type, 'Feature': feature,
                    'N': n, 'Point_Estimate': point[k], 'Threshold': thr,
                    'Point_Exceeds': point[k] > thr,
                    'P(bootstrap > threshold)': p_exceed,
                    'Threshold_Stable': (p_exceed > 0.95) or (p_exceed < 0.05),
                })

    ci_df, stab_df = pd.DataFrame(records), pd.DataFrame(stability_records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ci_df.to_csv(RESULTS_DIR / 'bootstrap_ci.csv', index=False)
    stab_df.to_csv(RESULTS_DIR / 'bootstrap_threshold_stability.csv', index=False)
    n_unstable = (~stab_df['Threshold_Stable']).sum()
    print(f"\n{n_unstable} / {len(stab_df)} classifications are NOT threshold-stable.")
    return ci_df, stab_df


# ============================================================================
# CHECK: m_p_sensitivity — Joint (M, p) GSA design, not OAT
# ============================================================================

def anova_decomposition(grid):
    """Two-way ANOVA decomposition of an (M x p) OT-index grid into
    main_M, main_p, and interaction shares. Exact on a full factorial
    design -- the deterministic-grid equivalent of a Sobol' split."""
    grand_mean = grid.mean()
    row_means = grid.mean(axis=1)
    col_means = grid.mean(axis=0)
    ss_total = np.sum((grid - grand_mean) ** 2)
    ss_M = grid.shape[1] * np.sum((row_means - grand_mean) ** 2)
    ss_p = grid.shape[0] * np.sum((col_means - grand_mean) ** 2)
    ss_interaction = ss_total - ss_M - ss_p
    if ss_total <= 1e-12:
        return {'main_M_share': np.nan, 'main_p_share': np.nan,
                'interaction_share': np.nan, 'ss_total': ss_total}
    return {'main_M_share': ss_M / ss_total, 'main_p_share': ss_p / ss_total,
            'interaction_share': ss_interaction / ss_total, 'ss_total': ss_total}


def run_m_p_sensitivity():
    df = load_compas()
    X = get_scaled_features(df)

    grid_records = []
    for group, error_type, X_subset, y_subset in iter_compas_strata(df, X):
        n = X_subset.shape[0]
        print(f"  {group} / {error_type} (n={n}): running {len(M_GRID)}x{len(P_GRID)} grid")
        for M in M_GRID:
            for p in P_GRID:
                res = ot_indices_1d_python(X_subset, y_subset.reshape(-1, 1), M=M, p=p)
                for k, feature in enumerate(FEATURE_COLS):
                    grid_records.append({
                        'Group': group, 'Error_Type': error_type, 'Feature': feature,
                        'N': n, 'M': M, 'p': p, 'OT_Index': res['indices'][k],
                    })

    grid_df = pd.DataFrame(grid_records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    grid_df.to_csv(RESULTS_DIR / 'M_p_sensitivity_grid.csv', index=False)

    decomp_records = []
    for (group, error_type, feature), sub in grid_df.groupby(['Group', 'Error_Type', 'Feature']):
        pivot = sub.pivot(index='M', columns='p', values='OT_Index').reindex(index=M_GRID, columns=P_GRID)
        decomp = anova_decomposition(pivot.values)
        decomp_records.append({'Group': group, 'Error_Type': error_type, 'Feature': feature,
                                'Mean_OT_Index': np.nanmean(pivot.values), **decomp})

    decomp_df = pd.DataFrame(decomp_records)
    decomp_df.to_csv(RESULTS_DIR / 'M_p_sensitivity_decomposition.csv', index=False)
    print(f"\nMedian main_p_share: {decomp_df['main_p_share'].median():.4f} "
          f"(p-invariance for binary outcomes if ~0)")
    return grid_df, decomp_df


# ============================================================================
# CHECK: benchmark — SHAP / Sobol' convergent-validity comparison
# ============================================================================

def normalize(v):
    v = np.clip(np.asarray(v, dtype=float), 0, None)
    s = v.sum()
    return v / s if s > 0 else v


def compute_ot(X_subset, y_subset, M=25, p=2):
    return ot_indices_1d_python(X_subset, y_subset.reshape(-1, 1), M=M, p=p)['indices']


def compute_shap(X_subset, y_subset, feature_names, seed=0):
    from sklearn.ensemble import GradientBoostingClassifier
    import shap
    if y_subset.sum() == 0 or y_subset.sum() == len(y_subset):
        return np.zeros(len(feature_names)), None
    clf = GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=seed)
    clf.fit(X_subset, y_subset)
    sv = shap.TreeExplainer(clf).shap_values(X_subset)
    if isinstance(sv, list):
        sv = sv[-1]
    return np.mean(np.abs(sv), axis=0), clf


def compute_sobol(clf, X_subset, feature_names, n_base=256, seed=0):
    """
    Total-order Sobol' indices via a correlation-preserving base sample:
    A/B are bootstrap resamples of real observed rows (preserving the true
    joint distribution and each feature's empirical marginal, including
    skew/near-constancy), not independent-uniform draws over each
    feature's marginal range. The AB_i "recipe" matrices follow the exact
    block order SALib's sobol.analyze expects: for each of the N base
    draws, [A, AB_1, ..., AB_D, B]. See git history for the full
    derivation/rationale (this replaced saltelli.sample after it was
    found to inflate disagreement with OT-GSA on skewed low-cardinality
    features).
    """
    from SALib.analyze import sobol
    rng = np.random.default_rng(seed)
    n_obs, D = X_subset.shape
    A = X_subset[rng.integers(0, n_obs, size=n_base)]
    B = X_subset[rng.integers(0, n_obs, size=n_base)]

    bounds = [[float(np.min(X_subset[:, j])), float(np.max(X_subset[:, j]))] for j in range(D)]
    for b in bounds:
        if b[1] <= b[0]:
            b[1] = b[0] + 1e-6
    problem = {'num_vars': D, 'names': feature_names, 'bounds': bounds}

    step = D + 2
    param_values = np.zeros((n_base * step, D))
    for i in range(n_base):
        base = i * step
        param_values[base] = A[i]
        for j in range(D):
            row = A[i].copy()
            row[j] = B[i, j]
            param_values[base + 1 + j] = row
        param_values[base + step - 1] = B[i]

    Y = clf.predict_proba(param_values)[:, 1]
    Si = sobol.analyze(problem, Y, calc_second_order=False)
    return np.clip(Si['ST'], 0, None)


def run_benchmark(M=25, p=2, seed=42):
    df = load_compas()
    X = get_scaled_features(df)

    comparison_records, corr_records = [], []
    for group, error_type, X_subset, y_subset in iter_compas_strata(df, X):
        n = len(y_subset)
        print(f"  Benchmarking: {group} / {error_type} (n={n})")

        ot_idx = compute_ot(X_subset, y_subset, M=M, p=p)
        shap_idx, clf = compute_shap(X_subset, y_subset, FEATURE_COLS, seed=seed)
        sobol_idx = compute_sobol(clf, X_subset, FEATURE_COLS, n_base=256, seed=seed)
        ot_n, shap_n, sobol_n = normalize(ot_idx), normalize(shap_idx), normalize(sobol_idx)

        for k, feature in enumerate(FEATURE_COLS):
            comparison_records.append({
                'Group': group, 'Error_Type': error_type, 'Feature': feature, 'N': n,
                'OT_Index': ot_idx[k], 'OT_Index_norm': ot_n[k],
                'SHAP_mean_abs': shap_idx[k], 'SHAP_norm': shap_n[k],
                'Sobol_ST': sobol_idx[k], 'Sobol_ST_norm': sobol_n[k],
            })

        rho_ot_shap, _ = spearmanr(ot_idx, shap_idx)
        rho_ot_sobol, _ = spearmanr(ot_idx, sobol_idx)
        rho_shap_sobol, _ = spearmanr(shap_idx, sobol_idx)
        top_ot, top_shap, top_sobol = (FEATURE_COLS[int(np.argmax(v))] for v in (ot_idx, shap_idx, sobol_idx))
        corr_records.append({
            'Group': group, 'Error_Type': error_type, 'N': n,
            'Spearman_OT_vs_SHAP': rho_ot_shap, 'Spearman_OT_vs_Sobol': rho_ot_sobol,
            'Spearman_SHAP_vs_Sobol': rho_shap_sobol,
            'Top_feature_OT': top_ot, 'Top_feature_SHAP': top_shap, 'Top_feature_Sobol': top_sobol,
            'All_three_agree_on_top': len({top_ot, top_shap, top_sobol}) == 1,
        })

    comp_df, corr_df = pd.DataFrame(comparison_records), pd.DataFrame(corr_records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(RESULTS_DIR / 'benchmark_comparison.csv', index=False)
    corr_df.to_csv(RESULTS_DIR / 'benchmark_rank_correlation.csv', index=False)
    print(f"\nMedian rho OT-SHAP: {corr_df['Spearman_OT_vs_SHAP'].median():.3f}  "
          f"OT-Sobol: {corr_df['Spearman_OT_vs_Sobol'].median():.3f}")

    # ---- expanded nine-feature benchmark (same surrogate spec and seeds) ----
    df = _prepare_expanded_features(df)
    if df[EXPANDED_FEATURE_COLS].isna().any().any():
        df = df.dropna(subset=EXPANDED_FEATURE_COLS)
    scaler = MinMaxScaler()
    X9 = np.asarray(scaler.fit_transform(df[EXPANDED_FEATURE_COLS].copy()))

    comparison9, corr9 = [], []
    for group, error_type, X_subset, y_subset in _iter_expanded_strata(df, X9):
        n = len(y_subset)
        print(f"  Benchmarking (9 features): {group} / {error_type} (n={n})")

        ot_idx = compute_ot(X_subset, y_subset, M=M, p=p)
        shap_idx, clf = compute_shap(X_subset, y_subset, EXPANDED_FEATURE_COLS, seed=seed)
        sobol_idx = compute_sobol(clf, X_subset, EXPANDED_FEATURE_COLS, n_base=256, seed=seed)
        ot_n, shap_n, sobol_n = normalize(ot_idx), normalize(shap_idx), normalize(sobol_idx)

        for k, feature in enumerate(EXPANDED_FEATURE_COLS):
            comparison9.append({
                'Group': group, 'Error_Type': error_type, 'Feature': feature, 'N': n,
                'OT_Index': ot_idx[k], 'OT_Index_norm': ot_n[k],
                'SHAP_mean_abs': shap_idx[k], 'SHAP_norm': shap_n[k],
                'Sobol_ST': sobol_idx[k], 'Sobol_ST_norm': sobol_n[k],
            })

        rho_ot_shap, _ = spearmanr(ot_idx, shap_idx)
        rho_ot_sobol, _ = spearmanr(ot_idx, sobol_idx)
        rho_shap_sobol, _ = spearmanr(shap_idx, sobol_idx)
        top_ot, top_shap, top_sobol = (EXPANDED_FEATURE_COLS[int(np.argmax(v))]
                                       for v in (ot_idx, shap_idx, sobol_idx))
        corr9.append({
            'Group': group, 'Error_Type': error_type, 'N': n,
            'Spearman_OT_vs_SHAP': rho_ot_shap, 'Spearman_OT_vs_Sobol': rho_ot_sobol,
            'Spearman_SHAP_vs_Sobol': rho_shap_sobol,
            'Top_feature_OT': top_ot, 'Top_feature_SHAP': top_shap, 'Top_feature_Sobol': top_sobol,
            'All_three_agree_on_top': len({top_ot, top_shap, top_sobol}) == 1,
        })

    comp9_df, corr9_df = pd.DataFrame(comparison9), pd.DataFrame(corr9)
    comp9_df.to_csv(RESULTS_DIR / 'benchmark_comparison_expanded.csv', index=False)
    corr9_df.to_csv(RESULTS_DIR / 'benchmark_rank_correlation_expanded.csv', index=False)
    print(f"\nExpanded (9-feature) median rho OT-SHAP: {corr9_df['Spearman_OT_vs_SHAP'].median():.3f}  "
          f"OT-Sobol: {corr9_df['Spearman_OT_vs_Sobol'].median():.3f}  "
          f"| top-feature agreement: {corr9_df['All_three_agree_on_top'].sum()}/{len(corr9_df)}")
    return comp_df, corr_df, comp9_df, corr9_df


# ============================================================================
# CHECK: synthetic — ground-truth recovery on data with known structure
# ============================================================================

def _scenario_1(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, 5))
    logit = 4.0 * (X[:, 0] - 0.5) + 0.8 * (X[:, 1] - 0.5)
    y = rng.binomial(1, 1 / (1 + np.exp(-logit))).astype(float)
    return X, y, ['X1', 'X2', 'X3', 'X4', 'X5']


def _scenario_2(n=5000, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, 5))
    logit = (3.0 * (X[:, 0] - 0.5) + 2.0 * (X[:, 1] - 0.5)
             + 1.0 * (X[:, 2] - 0.5) + 0.5 * (X[:, 3] - 0.5))
    y = rng.binomial(1, 1 / (1 + np.exp(-logit))).astype(float)
    return X, y, ['X1', 'X2', 'X3', 'X4', 'X5']


def _scenario_3(n=5000, seed=2):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, 5))
    y = rng.binomial(1, 0.3, n).astype(float)  # independent of X
    return X, y, [f'X{i+1}' for i in range(5)]


def _scenario_4(n=6000, seed=3):
    results = {}
    for balance, label in [(0.004, '99.6/0.4'), (0.25, '75/25'), (0.49, '51/49')]:
        rng = np.random.default_rng(seed)
        binary_feat = rng.choice([1.0, 0.0], size=n, p=[1 - balance, balance])
        logit = np.where(binary_feat == 0, 2.5, -2.5)
        y = rng.binomial(1, 1 / (1 + np.exp(-logit))).astype(float)
        results[label] = (binary_feat.reshape(-1, 1), y)
    return results


def run_synthetic_validation(M=25, p=2):
    records = []
    scaler = MinMaxScaler()

    print("Scenario 1: single dominant feature (X1 strong, X2 weak, X3-X5 null)")
    X, y, features = _scenario_1()
    Xs = np.asarray(scaler.fit_transform(pd.DataFrame(X, columns=features)))
    res = ot_indices_1d_python(Xs, y.reshape(-1, 1), M=M, p=p)
    ranking = [features[i] for i in np.argsort(-res['indices'])]
    for feat, idx in zip(features, res['indices']):
        records.append({'Scenario': '1_dominant_feature', 'Feature': feat, 'OT_Index': idx})
    print(f"  Recovered ranking: {ranking} | Top-1=X1: {ranking[0]=='X1'}")

    print("\nScenario 2: graded effects (X1>X2>X3>X4>X5=noise)")
    X, y, features = _scenario_2()
    Xs = np.asarray(scaler.fit_transform(pd.DataFrame(X, columns=features)))
    res = ot_indices_1d_python(Xs, y.reshape(-1, 1), M=M, p=p)
    rho, _ = spearmanr(range(len(features)), [-v for v in res['indices']])
    for feat, idx in zip(features, res['indices']):
        records.append({'Scenario': '2_graded_effects', 'Feature': feat, 'OT_Index': idx})
    print(f"  Spearman rho vs true ranking (target=1.0): {rho:.3f}")

    print("\nScenario 3: null case (Y independent of all features)")
    X, y, features = _scenario_3()
    Xs = np.asarray(scaler.fit_transform(pd.DataFrame(X, columns=features)))
    res = ot_indices_1d_python(Xs, y.reshape(-1, 1), M=M, p=p)
    n_fp = int(np.sum(res['indices'] > 0.15))
    for feat, idx in zip(features, res['indices']):
        records.append({'Scenario': '3_null_case', 'Feature': feat, 'OT_Index': idx})
    print(f"  False positives (index > 0.15 threshold): {n_fp} / {len(features)}")

    print("\nScenario 4: binary feature at three class balances (re-validates partition fix)")
    for label, (Xb, yb) in _scenario_4().items():
        res = ot_indices_1d_python(Xb, yb.reshape(-1, 1), M=M, p=p)
        idx = res['indices'][0]
        records.append({'Scenario': '4_binary_balance', 'Feature': f'balance_{label}', 'OT_Index': idx})
        print(f"  Balance {label}: OT_Index = {idx:.4f} ({'DETECTED' if idx > 0 else 'MISSED'})")

    results_df = pd.DataFrame(records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_DIR / 'synthetic_validation.csv', index=False)
    return results_df


# ============================================================================
# CHECK: permutation — null-distribution significance test
# ============================================================================

def permutation_null(X_col, y, n_perm=500, M=25, p=2, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    X_col = X_col.reshape(-1, 1)
    null_vals = np.zeros(n_perm)
    for i in range(n_perm):
        Xp = X_col[rng.permutation(n)]
        null_vals[i] = ot_indices_1d_python(Xp, y.reshape(-1, 1), M=M, p=p)['indices'][0]
    return null_vals


def run_permutation_test(n_perm=500, M=25, p=2, seed=42):
    df = load_compas()
    X = get_scaled_features(df)

    records = []
    for group, error_type, X_subset, y_subset in iter_compas_strata(df, X):
        n = len(y_subset)
        print(f"  {group} / {error_type} (n={n})")
        point = ot_indices_1d_python(X_subset, y_subset.reshape(-1, 1), M=M, p=p)['indices']
        for k, feature in enumerate(FEATURE_COLS):
            null_vals = permutation_null(X_subset[:, k], y_subset, n_perm=n_perm, M=M, p=p, seed=seed + k)
            observed = point[k]
            p_value = (np.sum(null_vals >= observed) + 1) / (n_perm + 1)
            records.append({
                'Group': group, 'Error_Type': error_type, 'Feature': feature, 'N': n,
                'Observed_OT_Index': observed, 'Null_mean': null_vals.mean(),
                'Null_SD': null_vals.std(), 'Null_95th_pct': np.percentile(null_vals, 95),
                'p_value': p_value, 'Significant_at_0.05': p_value < 0.05,
            })

    results_df = pd.DataFrame(records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_DIR / 'permutation_test.csv', index=False)
    print(f"\nSignificant at p<0.05: {results_df['Significant_at_0.05'].sum()} / {len(results_df)}")
    return results_df


# ============================================================================
# CHECK: sparse_bins — how small/sparse partitions are treated
# ============================================================================

def run_sparse_bin_diagnostic(M=25):
    df = load_compas()
    X = get_scaled_features(df)

    records = []
    for group, error_type, X_subset, y_subset in iter_compas_strata(df, X):
        n = X_subset.shape[0]
        partitions = build_partition_r_exact(X_subset, M)
        for k, feature in enumerate(FEATURE_COLS):
            _, bin_counts = np.unique(partitions[:, k], return_counts=True)
            n_sparse = int(np.sum(bin_counts < SPARSE_THRESHOLD))
            records.append({
                'Group': group, 'Error_Type': error_type, 'Feature': feature,
                'N': n, 'M_requested': M, 'n_bins_realized': len(bin_counts),
                'min_bin_size': int(bin_counts.min()), 'max_bin_size': int(bin_counts.max()),
                'median_bin_size': float(np.median(bin_counts)), 'n_bins_below_5': n_sparse,
                'pct_obs_in_sparse_bins': float(bin_counts[bin_counts < SPARSE_THRESHOLD].sum() / n),
            })

    results_df = pd.DataFrame(records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_DIR / 'sparse_bin_diagnostic.csv', index=False)
    print(f"\nMedian bins realized (of M={M}): {results_df['n_bins_realized'].median():.0f}")
    print(f"Max % obs in sparse bins: {results_df['pct_obs_in_sparse_bins'].max():.2%}")
    return results_df


# ============================================================================
# CHECK: runtime — empirical scaling + real-world timing
# ============================================================================

def _time_single_run(N, M, K, seed=0, n_repeats=5):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (N, K))
    y = rng.binomial(1, 0.3, N).astype(float)
    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        ot_indices_1d_python(X, y.reshape(-1, 1), M=M, p=2)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def run_runtime_complexity():
    records = []
    print("Scaling with N (M=25, K=5)...")
    for N in [500, 1000, 2000, 5000, 10000, 20000]:
        t = _time_single_run(N, 25, 5)
        records.append({'Sweep': 'N', 'N': N, 'M': 25, 'K': 5, 'median_seconds': t})
        print(f"  N={N:>6}: {t:.4f}s")

    print("Scaling with M (N=5000, K=5)...")
    for M in [5, 10, 25, 50, 100]:
        t = _time_single_run(5000, M, 5)
        records.append({'Sweep': 'M', 'N': 5000, 'M': M, 'K': 5, 'median_seconds': t})
        print(f"  M={M:>6}: {t:.4f}s")

    print("Scaling with K (N=5000, M=25)...")
    for K in [1, 2, 5, 10, 20, 50]:
        t = _time_single_run(5000, 25, K)
        records.append({'Sweep': 'K', 'N': 5000, 'M': 25, 'K': K, 'median_seconds': t})
        print(f"  K={K:>6}: {t:.4f}s")

    print("Real-world timing: full COMPAS analysis (4 strata x 6 features, M=25)...")
    df = load_compas()
    X = get_scaled_features(df)
    t0 = time.perf_counter()
    for _, _, X_subset, y_subset in iter_compas_strata(df, X):
        ot_indices_1d_python(X_subset, y_subset.reshape(-1, 1), M=25, p=2)
    total_time = time.perf_counter() - t0
    print(f"  Total: {total_time:.4f}s")
    records.append({'Sweep': 'real_compas', 'N': len(df), 'M': 25, 'K': len(FEATURE_COLS),
                     'median_seconds': total_time})

    results_df = pd.DataFrame(records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_DIR / 'runtime_complexity.csv', index=False)
    n_sweep = results_df[results_df['Sweep'] == 'N']
    slope_N = np.polyfit(np.log(n_sweep['N']), np.log(n_sweep['median_seconds']), 1)[0]
    print(f"\nEmpirical scaling exponent vs N: ~N^{slope_N:.2f}")
    return results_df


# ============================================================================
# CHECK: calibration — AUC / Brier / ECE of the underlying risk score
# ============================================================================

def _expected_calibration_error(y_true, y_prob, n_bins=10):
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_ids = np.digitize(y_prob, bin_edges[1:-1])
    ece, curve_rows = 0.0, []
    for b in range(n_bins):
        mask = bin_ids == b
        if mask.sum() == 0:
            continue
        conf, acc = y_prob[mask].mean(), y_true[mask].mean()
        weight = mask.sum() / len(y_true)
        ece += weight * abs(conf - acc)
        curve_rows.append({'bin': b, 'n': int(mask.sum()), 'mean_predicted': conf, 'observed_rate': acc})
    return ece, curve_rows


def run_calibration_analysis():
    from sklearn.metrics import roc_auc_score, brier_score_loss
    df = load_compas()
    df['pred_prob'] = (df['decile_score'] - 1) / 9.0

    records, curve_records = [], []
    for group in ['African-American', 'Caucasian', 'ALL']:
        sub = df if group == 'ALL' else df[df['race'] == group]
        y_true = sub['two_year_recid'].values.astype(float)
        y_prob = sub['pred_prob'].values.astype(float)
        auc = roc_auc_score(y_true, y_prob)
        brier = brier_score_loss(y_true, y_prob)
        ece, curve_rows = _expected_calibration_error(y_true, y_prob, n_bins=10)
        records.append({'Group': group, 'N': len(sub), 'AUC': auc, 'Brier_score': brier,
                         'ECE': ece, 'Base_rate': y_true.mean()})
        for row in curve_rows:
            row['Group'] = group
            curve_records.append(row)
        print(f"{group:20s} (n={len(sub):5d}): AUC={auc:.3f}  Brier={brier:.3f}  ECE={ece:.3f}")

    results_df, curve_df = pd.DataFrame(records), pd.DataFrame(curve_records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_DIR / 'calibration_analysis.csv', index=False)
    curve_df.to_csv(RESULTS_DIR / 'calibration_curve_data.csv', index=False)
    return results_df, curve_df


# ============================================================================
# CHECK: sample_size — empirical derivation of the n>=1000 guidance
# ============================================================================

def run_sample_size_derivation(N_grid=None, R=250, M=25, p=2, seed=42):
    """
    R1's n>=1000 threshold is currently asserted, not derived. This derives
    it empirically: repeatedly subsample the largest COMPAS stratum
    (African-American / FNR, n=1661) at varying N, recompute the OT index
    at each N, and track how CI width / relative variability shrink as N
    grows -- for one strong feature (priors_count, an established
    top-ranked driver) and one weak one (c_days_from_compas, not
    permutation-significant in any stratum), so the derived N is not
    specific to a single effect size.
    """
    if N_grid is None:
        N_grid = [100, 250, 500, 750, 1000, 1250, 1500, 1650]

    df = load_compas()
    X = get_scaled_features(df)
    mask = (df['race'] == 'African-American') & (df['two_year_recid'] == 1)
    X_full, y_full = X[mask.values], df.loc[mask, 'is_fn'].values.astype(float)
    n_full = len(y_full)
    print(f"Representative stratum: African-American / FNR, n={n_full}")

    rep_features = {'priors_count': FEATURE_COLS.index('priors_count'),
                     'c_days_from_compas': FEATURE_COLS.index('c_days_from_compas')}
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
# CHECK: asymmetry_imbalance — does the asymmetry metric survive
# group-size matching, or does it just reflect unequal N?
# ============================================================================

def run_asymmetry_imbalance_test(R=300, M=25, p=2, seed=42):
    """
    This repeatedly subsamples BOTH groups down to the
    smaller group's size (without replacement, R repeats), recomputes the
    OT-index asymmetry at matched N each time, and compares the matched
    distribution against the original (unmatched, true-N) asymmetry. If
    the matched distribution still shows comparable asymmetry, the effect
    is not an artifact of unequal sample sizes.
    """
    df = load_compas()
    X = get_scaled_features(df)
    rng = np.random.default_rng(seed)
    records = []

    for error_type, error_col, cond_col, cond_val in [
        ('FPR', 'is_fp', 'two_year_recid', 0), ('FNR', 'is_fn', 'two_year_recid', 1),
    ]:
        mask_b = (df['race'] == 'African-American') & (df[cond_col] == cond_val)
        mask_w = (df['race'] == 'Caucasian') & (df[cond_col] == cond_val)
        X_b, y_b = X[mask_b.values], df.loc[mask_b, error_col].values.astype(float)
        X_w, y_w = X[mask_w.values], df.loc[mask_w, error_col].values.astype(float)
        n_b, n_w = len(y_b), len(y_w)
        n_min = min(n_b, n_w)
        print(f"  {error_type}: African-American n={n_b}, Caucasian n={n_w}, matched N={n_min}")

        idx_b_orig = ot_indices_1d_python(X_b, y_b.reshape(-1, 1), M=M, p=p)['indices']
        idx_w_orig = ot_indices_1d_python(X_w, y_w.reshape(-1, 1), M=M, p=p)['indices']
        asym_orig = np.abs(idx_b_orig - idx_w_orig)

        asym_matched = np.zeros((R, len(FEATURE_COLS)))
        for r in range(R):
            ib_idx = rng.choice(n_b, size=n_min, replace=False)
            iw_idx = rng.choice(n_w, size=n_min, replace=False)
            ib = ot_indices_1d_python(X_b[ib_idx], y_b[ib_idx].reshape(-1, 1), M=M, p=p)['indices']
            iw = ot_indices_1d_python(X_w[iw_idx], y_w[iw_idx].reshape(-1, 1), M=M, p=p)['indices']
            asym_matched[r, :] = np.abs(ib - iw)

        for k, feature in enumerate(FEATURE_COLS):
            matched_vals = asym_matched[:, k]
            records.append({
                'Error_Type': error_type, 'Feature': feature,
                'N_African_American': n_b, 'N_Caucasian': n_w, 'N_matched': n_min,
                'Asymmetry_unmatched': asym_orig[k],
                'Asymmetry_matched_mean': matched_vals.mean(),
                'Asymmetry_matched_SD': matched_vals.std(ddof=1),
                'Pct_matched_resamples_exceed_0.15': float(np.mean(matched_vals > 0.15)),
            })

    results_df = pd.DataFrame(records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_DIR / 'asymmetry_imbalance_test.csv', index=False)
    print(f"\nSaved: {RESULTS_DIR / 'asymmetry_imbalance_test.csv'}")
    return results_df


# ============================================================================
# CHECK: age_interpretation — mean error rate by age decile
# ============================================================================

def run_age_interpretation(n_bins=10):
    """
    This grounds the interpretation in something concrete: mean FPR/FNR by age decile, per
    race group, rather than asserting age's importance abstractly.
    """
    df = load_compas()
    records = []
    for group in ['African-American', 'Caucasian', 'ALL']:
        sub = df if group == 'ALL' else df[df['race'] == group]
        for error_type, error_col, cond_col, cond_val in [
            ('FPR', 'is_fp', 'two_year_recid', 0), ('FNR', 'is_fn', 'two_year_recid', 1),
        ]:
            cond_sub = sub[sub[cond_col] == cond_val]
            try:
                age_bins = pd.qcut(cond_sub['age'], n_bins, duplicates='drop')
            except ValueError:
                continue
            grouped = cond_sub.groupby(age_bins, observed=True)[error_col].agg(['mean', 'count'])
            for interval, row in grouped.iterrows():
                records.append({
                    'Group': group, 'Error_Type': error_type,
                    'age_bin_left': interval.left, 'age_bin_right': interval.right,
                    'mean_error_rate': row['mean'], 'n': int(row['count']),
                })

    results_df = pd.DataFrame(records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_DIR / 'age_interpretation.csv', index=False)
    print(f"Saved: {RESULTS_DIR / 'age_interpretation.csv'}")
    return results_df


# ============================================================================
# CHECK: expanded_features — address "only a limited set of features"
# ============================================================================

EXPANDED_FEATURE_COLS = FEATURE_COLS + ['sex_binary', 'charge_felony', 'jail_length_days']


def _prepare_expanded_features(df):
    """
    Adds three features not in the original six, all leakage-free (no
    model outputs like decile_score, no post-outcome fields like r_*/v_*):
      sex_binary       1=Male (widely discussed in COMPAS fairness
                        literature as interacting nontrivially with race)
      charge_felony     1=Felony charge degree (case severity)
      jail_length_days  c_jail_out - c_jail_in (standard criminological
                        recidivism covariate)
    """
    df = df.copy()
    df['sex_binary'] = (df['sex'] == 'Male').astype(float)
    df['charge_felony'] = (df['c_charge_degree'] == 'F').astype(float)
    jail_in = pd.to_datetime(df['c_jail_in'], errors='coerce')
    jail_out = pd.to_datetime(df['c_jail_out'], errors='coerce')
    df['jail_length_days'] = ((jail_out - jail_in).dt.total_seconds() / 86400).clip(lower=0)
    return df


def run_expanded_features(M=25, p=2):
    df = load_compas()
    df = _prepare_expanded_features(df)
    if df[EXPANDED_FEATURE_COLS].isna().any().any():
        n_before = len(df)
        df = df.dropna(subset=EXPANDED_FEATURE_COLS)
        print(f"Dropped {n_before - len(df)} rows with missing expanded-feature values")

    scaler = MinMaxScaler()
    X = np.asarray(scaler.fit_transform(df[EXPANDED_FEATURE_COLS].copy()))

    records = []
    for group in ['African-American', 'Caucasian']:
        for error_type, error_col, cond_col, cond_val in [
            ('FPR', 'is_fp', 'two_year_recid', 0), ('FNR', 'is_fn', 'two_year_recid', 1),
        ]:
            mask = (df['race'] == group) & (df[cond_col] == cond_val)
            X_subset, y_subset = X[mask.values], df.loc[mask, error_col].values.astype(float)
            res = ot_indices_1d_python(X_subset, y_subset.reshape(-1, 1), M=M, p=p)
            print(f"  {group} / {error_type} (n={len(y_subset)})")
            for k, feature in enumerate(EXPANDED_FEATURE_COLS):
                records.append({
                    'Group': group, 'Error_Type': error_type, 'Feature': feature,
                    'N': len(y_subset), 'OT_Index': res['indices'][k],
                    'Is_new_feature': feature in ('sex_binary', 'charge_felony', 'jail_length_days'),
                })

    results_df = pd.DataFrame(records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_DIR / 'expanded_features.csv', index=False)
    print(f"\nSaved: {RESULTS_DIR / 'expanded_features.csv'}")
    new_feat = results_df[results_df['Is_new_feature']]
    print(f"\nNew-feature mean OT index: {new_feat['OT_Index'].mean():.4f} "
          f"(vs original-feature mean: {results_df[~results_df['Is_new_feature']]['OT_Index'].mean():.4f})")
    return results_df




# ============================================================================
# CHECK: expanded_robustness — bootstrap + permutation over all nine features
# ============================================================================

def run_expanded_robustness(B=500, n_perm=500, M=25, p=2, seed=42):
    """
    Extends the `bootstrap` and `permutation` checks to
    EXPANDED_FEATURE_COLS (canonical six + sex_binary, charge_felony,
    jail_length_days), keeping the suite's exact seed discipline so the
    canonical-six results reproduce bootstrap_ci.csv and
    permutation_test.csv bit-for-bit:

      - bootstrap: default_rng(seed) per stratum; resample indices depend
        only on (seed, n), and each feature's OT index is computed from its
        own column, so adding columns leaves the canonical columns'
        bootstrap draws unchanged.
      - permutation: default_rng(seed + k) per (stratum, feature) with k
        the feature's position in the list; canonical features keep
        k = 0..5, extensions get k = 6..8.

    Outputs: bootstrap_ci_expanded.csv,
             bootstrap_threshold_stability_expanded.csv,
             permutation_test_expanded.csv
    """
    df = load_compas()
    df = _prepare_expanded_features(df)
    if df[EXPANDED_FEATURE_COLS].isna().any().any():
        n_before = len(df)
        df = df.dropna(subset=EXPANDED_FEATURE_COLS)
        print(f"Dropped {n_before - len(df)} rows with missing expanded-feature values")

    scaler = MinMaxScaler()
    X = np.asarray(scaler.fit_transform(df[EXPANDED_FEATURE_COLS].copy()))

    strata = [(g, e, Xs, ys) for g, e, Xs, ys in _iter_expanded_strata(df, X)]

    ci_records, stab_records = [], []
    for group, error_type, X_subset, y_subset in strata:
        n = len(y_subset)
        print(f"  [bootstrap] {group} / {error_type}: n={n}")
        point = ot_indices_1d_python(X_subset, y_subset.reshape(-1, 1), M=M, p=p)['indices']
        boot = bootstrap_subset(X_subset, y_subset, B=B, M=M, p=p, seed=seed)
        for k, feature in enumerate(EXPANDED_FEATURE_COLS):
            vals = boot[:, k]
            vals = vals[~np.isnan(vals)]
            lo, hi = np.percentile(vals, [2.5, 97.5])
            ci_records.append({
                'Group': group, 'Error_Type': error_type, 'Feature': feature,
                'N': n, 'Point_Estimate': point[k],
                'Bootstrap_Mean': np.mean(vals), 'Bootstrap_SE': np.std(vals, ddof=1),
                'CI_2.5%': lo, 'CI_97.5%': hi, 'CI_width': hi - lo,
            })
            for thr in THRESHOLDS:
                p_exceed = np.mean(vals > thr)
                stab_records.append({
                    'Group': group, 'Error_Type': error_type, 'Feature': feature,
                    'N': n, 'Point_Estimate': point[k], 'Threshold': thr,
                    'Point_Exceeds': point[k] > thr,
                    'P(bootstrap > threshold)': p_exceed,
                    'Threshold_Stable': (p_exceed > 0.95) or (p_exceed < 0.05),
                })

    perm_records = []
    for group, error_type, X_subset, y_subset in strata:
        n = len(y_subset)
        print(f"  [permutation] {group} / {error_type}: n={n}")
        point = ot_indices_1d_python(X_subset, y_subset.reshape(-1, 1), M=M, p=p)['indices']
        for k, feature in enumerate(EXPANDED_FEATURE_COLS):
            null_vals = permutation_null(X_subset[:, k], y_subset, n_perm=n_perm,
                                         M=M, p=p, seed=seed + k)
            observed = point[k]
            p_value = (np.sum(null_vals >= observed) + 1) / (n_perm + 1)
            perm_records.append({
                'Group': group, 'Error_Type': error_type, 'Feature': feature, 'N': n,
                'Observed_OT_Index': observed, 'Null_mean': null_vals.mean(),
                'Null_SD': null_vals.std(), 'Null_95th_pct': np.percentile(null_vals, 95),
                'p_value': p_value, 'Significant_at_0.05': p_value < 0.05,
            })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ci_df = pd.DataFrame(ci_records)
    stab_df = pd.DataFrame(stab_records)
    perm_df = pd.DataFrame(perm_records)
    ci_df.to_csv(RESULTS_DIR / 'bootstrap_ci_expanded.csv', index=False)
    stab_df.to_csv(RESULTS_DIR / 'bootstrap_threshold_stability_expanded.csv', index=False)
    perm_df.to_csv(RESULTS_DIR / 'permutation_test_expanded.csv', index=False)
    print(f"\nExpanded permutation significant at p<0.05: "
          f"{perm_df['Significant_at_0.05'].sum()} / {len(perm_df)}")
    n_unstable = (~stab_df['Threshold_Stable']).sum()
    print(f"Expanded threshold-marginal: {n_unstable} / {len(stab_df)}")
    return ci_df, stab_df, perm_df


def _iter_expanded_strata(df, X):
    """iter_compas_strata over the nine-column matrix (same masks)."""
    for group in ['African-American', 'Caucasian']:
        for error_type, error_col, cond_col, cond_val in [
            ('FPR', 'is_fp', 'two_year_recid', 0),
            ('FNR', 'is_fn', 'two_year_recid', 1),
        ]:
            mask = (df['race'] == group) & (df[cond_col] == cond_val)
            yield (group, error_type,
                   X[mask.values],
                   df.loc[mask, error_col].values.astype(float))


# ============================================================================
# CLI
# ============================================================================

CHECKS = {
    'bootstrap': run_bootstrap,
    'm_p_sensitivity': run_m_p_sensitivity,
    'benchmark': run_benchmark,
    'synthetic': run_synthetic_validation,
    'permutation': run_permutation_test,
    'sparse_bins': run_sparse_bin_diagnostic,
    'runtime': run_runtime_complexity,
    'calibration': run_calibration_analysis,
    'sample_size': run_sample_size_derivation,
    'asymmetry_imbalance': run_asymmetry_imbalance_test,
    'age_interpretation': run_age_interpretation,
    'expanded_features': run_expanded_features,
    'expanded_robustness': run_expanded_robustness,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="COMPAS OT-GSA robustness suite")
    parser.add_argument('--check', nargs='+', choices=list(CHECKS.keys()) + ['all'],
                         default=['all'], help="Which check(s) to run (default: all)")
    args = parser.parse_args()
    to_run = list(CHECKS.keys()) if 'all' in args.check else args.check

    for name in to_run:
        print("\n" + "=" * 80)
        print(f"RUNNING: {name}")
        print("=" * 80)
        CHECKS[name]()

