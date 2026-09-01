"""
CMS HRRP Temporal OT-GSA Analysis
===================================

Temporal fairness audit of the HRRP penalty algorithm across the two
policy eras (Pre-Cures, Post-Cures), restricted to the High-Penalty group
(Low-Penalty hospitals show no error variance). It computes the OT indices
(previously duplicated between cms_workflow.py and cms_analysis.py),
the temporal statistics, and both manuscript figures.

Prerequisite:
    python src/cms_prepare.py     # writes results/cms/cms_hrrp_final_prepared.csv
    (cms_analysis will trigger it automatically if the file is absent)

The confidence-quadrant figure additionally needs
results/cms/robustness/permutation_test.csv (from
`python src/cms_robustness.py --check permutation`); if it is not yet
available, the figure is skipped with a message and can be produced later
with `python src/cms_analysis.py --figures-only`.

Outputs (results/cms/):
    ot_indices_temporal.csv                 OT index per (Era, Error, Feature)
    temporal_summary.csv                    era means per feature
    feature_stability.csv                   mean / temporal variance per feature
    cms_single_group_stability.csv          stability metrics (variance, CV)
    cms_single_group_summary_stats.csv      OT index by era x feature category
    cms_temporal_shift.pdf / .png           manuscript Figure: by-category shift
    cms_temporal_confidence_quadrant.png    manuscript Figure: importance vs
                                            confirmed change, coloured by
                                            permutation significance tier

Usage:
    python src/cms_analysis.py
    python src/cms_analysis.py --figures-only
"""

import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Setup paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
RESULTS_DIR = PROJECT_ROOT / 'results'
sys.path.append(str(PROJECT_ROOT / 'src'))

# Import OT-GSA functions
from ot_fairness_audit import MinMaxScaler, ot_indices_1d_python

# Ensure output directories exist
(RESULTS_DIR / 'cms').mkdir(parents=True, exist_ok=True)

# ============================================================================
# CONFIGURATION
# ============================================================================

# Feature categories (a priori taxonomy; order fixes the feature-matrix
# column order used throughout the repository)
STABLE_FEATURES = ['Hospital_Type_Numeric', 'Ownership_Numeric', 'Has_Emergency']
MODERATE_FEATURES = ['Quality_Rating', 'Uses_EHR', 'Volume_Log', 'Discharges_Suppressed']
VOLATILE_FEATURES = ['Prior_ERR']
PROXY_FEATURES = ['High_Poverty_State', 'Medicaid_Expansion_State', 'Region']

ALL_FEATURES = STABLE_FEATURES + MODERATE_FEATURES + VOLATILE_FEATURES + PROXY_FEATURES

CATEGORY_MAP = {
    **{f: 'Stable' for f in STABLE_FEATURES},
    **{f: 'Moderate' for f in MODERATE_FEATURES},
    **{f: 'Volatile' for f in VOLATILE_FEATURES},
    **{f: 'Proxy' for f in PROXY_FEATURES}
}

CATEGORY_ORDER = ['Stable', 'Moderate', 'Volatile', 'Proxy']

ERA_COLORS = {'Pre-Cures': '#2ca02c', 'Post-Cures': '#d62728'}

# ============================================================================
# CORE ANALYSIS
# ============================================================================

def load_and_prepare_data() -> pd.DataFrame:
    """
    Load the final prepared CMS HRRP dataset for OT-GSA analysis.

    Resolution order:
      1. results/cms/cms_hrrp_final_prepared.csv  (written by cms_prepare.py)
      2. Automatically runs cms_prepare.main() if absent.
    """
    prepared_path = RESULTS_DIR / 'cms' / 'cms_hrrp_final_prepared.csv'

    if prepared_path.exists():
        print(f"Loading prepared dataset from: {prepared_path}")
        df = pd.read_csv(prepared_path)
        print(f"✓ Loaded {len(df):,} observations")
    else:
        print(f"Prepared dataset not found at {prepared_path}")
        print("Running cms_prepare.main() to build it …")
        from cms_prepare import main as prepare_main
        df, *_ = prepare_main()
        if df is None:
            raise RuntimeError(
                "cms_prepare.main() did not produce a dataset.\n"
                "Check that raw CMS CSVs are present in data/cms/."
            )

    required_cols = (
        ['Era', 'Hospital_Group', 'True_High_Risk', 'Is_FP', 'Is_FN']
        + ALL_FEATURES
    )
    missing_cols = set(required_cols) - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}\n"
            "Re-run cms_prepare.py to regenerate the prepared dataset."
        )

    return df


def run_otgsa_by_era(df, M=25, p=2):
    """
    Run OT-GSA for each era and error type (High-Penalty group only;
    Low-Penalty has no error variance).

    Returns:
        pd.DataFrame: OT indices for all eras/errors/features
    """
    print(f"\nRunning OT-GSA (M={M}, p={p})...")

    results = []

    for era in ['Pre-Cures', 'Post-Cures']:
        era_df = df[df['Era'] == era]

        if len(era_df) == 0:
            print(f"  ⚠️  No data for {era}")
            continue

        print(f"\n  Era: {era} (n={len(era_df):,})")

        # Prepare feature matrix
        X_raw = era_df[ALL_FEATURES].copy()
        scaler = MinMaxScaler()
        X = scaler.fit_transform(X_raw)

        for error_type, error_col, target_val in [('FPR', 'Is_FP', 0), ('FNR', 'Is_FN', 1)]:

            mask = (era_df['Hospital_Group'] == 'High-Penalty') & (era_df['True_High_Risk'] == target_val)

            if mask.sum() < 30:
                print(f"    {error_type}: Insufficient data (n={mask.sum()})")
                continue

            X_subset = X[mask.values]
            Y_subset = era_df.loc[mask, error_col].values.reshape(-1, 1)

            if Y_subset.var() == 0:
                print(f"    {error_type}: Zero variance in errors")
                continue

            print(f"    {error_type}: Computing (n={mask.sum()})")

            res = ot_indices_1d_python(X_subset, Y_subset, M=M, p=p)

            for i, feature in enumerate(ALL_FEATURES):
                results.append({
                    'Era': era,
                    'Error_Type': error_type,
                    'Feature': feature,
                    'OT_Index': res['indices'][i],
                    'N': mask.sum(),
                    'Category': CATEGORY_MAP[feature]
                })

    return pd.DataFrame(results)


def compute_temporal_statistics(results_df):
    """Compute temporal summary and stability tables per feature."""
    print("\nComputing temporal statistics...")

    temporal_summary = results_df.pivot_table(
        index=['Feature', 'Category'],
        columns='Era',
        values='OT_Index',
        aggfunc='mean'
    ).reset_index()

    temporal_summary.columns.name = None
    temporal_summary = temporal_summary.rename(columns={
        'Pre-Cures': 'Pre-Cures_mean',
        'Post-Cures': 'Post-Cures_mean',
    })

    feature_stability = []

    for feature in results_df['Feature'].unique():
        feature_data = results_df[results_df['Feature'] == feature]

        mean_ot = feature_data['OT_Index'].mean()
        temporal_variance = feature_data.groupby('Era')['OT_Index'].mean().var()

        feature_stability.append({
            'Feature': feature,
            'Category': CATEGORY_MAP[feature],
            'Mean_OT': mean_ot,
            'Temporal_Variance': temporal_variance,
            'Min_OT': feature_data['OT_Index'].min(),
            'Max_OT': feature_data['OT_Index'].max()
        })

    feature_stability_df = pd.DataFrame(feature_stability)

    return temporal_summary, feature_stability_df


def compute_single_group_stability(results_df):
    """
    Stability metrics within the High-Penalty group: 
    per-feature mean, variance across the
    four era--error strata, coefficient of variation, and a fragility
    flag, plus OT-index summary statistics by era and feature category.

    Outputs:
        results/cms/cms_single_group_stability.csv
        results/cms/cms_single_group_summary_stats.csv
    """
    df = results_df.copy()
    df['Feature_Type'] = df['Category'].str.upper()

    stability_rows = []
    for feature in df['Feature'].unique():
        feat_data = df[df['Feature'] == feature]
        mean_ot = feat_data['OT_Index'].mean()
        t_var = feat_data['OT_Index'].var()
        cv = (feat_data['OT_Index'].std() / mean_ot) if mean_ot > 0 else 0
        stability_rows.append({
            'Feature':               feature,
            'Feature_Type':          feat_data['Feature_Type'].iloc[0],
            'Mean_OT':               mean_ot,
            'Temporal_Variance':     t_var,
            'CV':                    cv,
            'Epistemically_Fragile': t_var > 0.01,
            'N_Eras':                feat_data['Era'].nunique(),
        })

    stability_df = (
        pd.DataFrame(stability_rows)
          .sort_values('Temporal_Variance', ascending=False)
    )

    stab_path = RESULTS_DIR / 'cms' / 'cms_single_group_stability.csv'
    stability_df.to_csv(stab_path, index=False)
    print(f"✓ Saved single-group stability: {stab_path}")

    summary = (
        df.groupby(['Era', 'Feature_Type'])['OT_Index']
          .agg(['mean', 'std', 'min', 'max'])
          .round(4)
    )
    summary_path = RESULTS_DIR / 'cms' / 'cms_single_group_summary_stats.csv'
    summary.to_csv(summary_path)
    print(f"✓ Saved single-group summary stats: {summary_path}")

    return stability_df, summary


# ============================================================================
# MANUSCRIPT FIGURE 1: TEMPORAL SHIFT BY FEATURE CATEGORY
# ============================================================================

def generate_temporal_shift_figure(results_df, output_stem=None):
    """
    Grouped bar chart of mean OT index per a priori feature category,
    Pre-Cures vs. Post-Cures, against the Pre-Cures all-feature baseline.
    Saved as both PDF (for the manuscript) and PNG.
    """
    if output_stem is None:
        output_stem = RESULTS_DIR / 'cms' / 'cms_temporal_shift'

    eras = ['Pre-Cures', 'Post-Cures']
    cats = [c for c in CATEGORY_ORDER if c in results_df['Category'].unique()]
    pre_mean = results_df[results_df['Era'] == 'Pre-Cures']['OT_Index'].mean()

    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(cats))
    width = 0.36

    for i, era in enumerate(eras):
        vals = [results_df[(results_df['Category'] == c) & (results_df['Era'] == era)]['OT_Index'].mean()
                for c in cats]
        bars = ax.bar(x + i * width, vals, width, label=era,
                      color=ERA_COLORS[era], alpha=0.9,
                      edgecolor='black', linewidth=1.0)
        for bar in bars:
            h = bar.get_height()
            if h > 0.005:
                ax.text(bar.get_x() + bar.get_width() / 2., h,
                        f'{h:.2f}', ha='center', va='bottom', fontsize=11)

    ax.axhline(y=pre_mean, color='green', linestyle='--', linewidth=1.6,
               alpha=0.7, label=f'Pre-Cures all-feature mean ({pre_mean:.3f})')
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(cats, fontsize=12)
    ax.tick_params(axis='y', labelsize=11)
    ax.set_xlabel('Feature category', fontsize=13)
    ax.set_ylabel('Mean OT index', fontsize=13)
    ax.legend(fontsize=11, framealpha=0.95)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()

    for ext in ('pdf', 'png'):
        out = Path(f"{output_stem}.{ext}")
        plt.savefig(out, dpi=400, bbox_inches='tight', facecolor='white')
        print(f"✓ Saved: {out}")
    plt.close()


# ============================================================================
# MANUSCRIPT FIGURE 2: CONFIDENCE-WEIGHTED TEMPORAL CHANGE QUADRANT
# ============================================================================
# The y-axis of a raw-variance fragility quadrant conflates two different
# things for a 2-era comparison: a large, statistically-confirmed change
# (e.g. Discharges_Suppressed, significant in 4/4 strata) and a small,
# noisy, largely-uncertain one (e.g. Region, significant in 1/4). This
# figure instead uses:
#   x-axis: mean OT index across both eras (importance)
#   y-axis: |Post-Cures mean - Pre-Cures mean| (magnitude of change)
#   colour: permutation-test significance tier (from permutation_test.csv,
#           the already-validated significance results)

SIG_TIER_STYLE = {
    4: {'color': '#b2182b', 'label': 'Significant in 4/4 strata', 'marker': 'o', 'size': 220},
    3: {'color': '#ef8a62', 'label': 'Significant in 3/4 strata', 'marker': 'o', 'size': 190},
    2: {'color': '#fddbc7', 'label': 'Significant in 2/4 strata', 'marker': 's', 'size': 160},
    1: {'color': '#d1e5f0', 'label': 'Significant in 1/4 strata', 'marker': 's', 'size': 160},
    0: {'color': '#999999', 'label': 'Not significant in any stratum', 'marker': 'D', 'size': 140},
}


def build_confidence_quadrant_data(ot_indices_path, permutation_path):
    df = pd.read_csv(ot_indices_path)
    perm = pd.read_csv(permutation_path)

    # Mean OT index per feature across both eras (importance, x-axis)
    importance = df.groupby('Feature')['OT_Index'].mean().rename('Mean_OT')

    # Raw |Post - Pre| change per feature (y-axis)
    era_means = df.groupby(['Feature', 'Era'])['OT_Index'].mean().unstack('Era')
    if 'Pre-Cures' not in era_means.columns or 'Post-Cures' not in era_means.columns:
        raise ValueError(
            f"Expected 'Pre-Cures' and 'Post-Cures' columns, got: {list(era_means.columns)}. "
            f"This figure assumes the current 2-era pipeline."
        )
    change = (era_means['Post-Cures'] - era_means['Pre-Cures']).abs().rename('Abs_Change')

    # Significance tier per feature: how many of the 4 (Group x Error_Type)
    # combinations are significant at p<0.05 (already computed, not re-derived here)
    sig_tier = perm.groupby('Feature')['Significant_at_0.05'].sum().rename('Sig_Tier')

    plot_df = pd.concat([importance, change, sig_tier], axis=1).dropna()
    return plot_df.reset_index()


# Manual offset overrides for specific features whose local geometry a
# generic clustering heuristic can't resolve well (e.g. a point sandwiched
# between two neighbors in x needs a direction-aware nudge, not just "the
# next slot in a fixed rotation"). Tuned against the real CMS run; if the
# underlying data shifts substantially, these may need revisiting.
LABEL_OVERRIDES = {
    # Bottom-left cluster – fan out in four directions
    'Hospital_Type_Numeric':      (-70, -20),   # down-left
    'Uses_EHR':                   (-60,  35),   # up-left
    'Has_Emergency':              ( 15, -15),   # down-right
    'Medicaid_Expansion_State':   ( 15,  25),   # up-right
    'Region':                      ( 15,  15),   # up-left (collides with Uses_EHR; nudge more)
    # If Ownership_Numeric's label still collides, nudge it a bit more
    'Ownership_Numeric':          ( 12, -16),   # keep as is; it's far enough right
}


def plot_confidence_quadrant(plot_df, output_path):
    fig, ax = plt.subplots(figsize=(11, 8.5))

    importance_threshold = plot_df['Mean_OT'].median()
    change_threshold = 0.05  # illustrative separator sitting in the natural gap
                              # between the small-movers and confirmed-movers
                              # clusters in this dataset; not a derived or
                              # universal cutoff -- re-examine if rerun on
                              # different data, since the gap's location is
                              # data-dependent, not fixed by the method itself

    for tier in sorted(plot_df['Sig_Tier'].unique(), reverse=True):
        style = SIG_TIER_STYLE[int(tier)]
        sub = plot_df[plot_df['Sig_Tier'] == tier]
        ax.scatter(sub['Mean_OT'], sub['Abs_Change'],
                   s=style['size'], marker=style['marker'],
                   c=style['color'], edgecolors='black', linewidth=1.3,
                   alpha=0.9, zorder=3, label=style['label'])

    # Cluster-based decluttering: group points that are close together in
    # normalized (x, y) space, then cycle each cluster member through a set
    # of 8 candidate offset directions (increasing distance for larger
    # clusters) so labels fan out rather than collide. A simple greedy
    # single-linkage grouping is enough here given the small number of points.
    plot_df = plot_df.reset_index(drop=True)
    xr = plot_df['Mean_OT'].max() - plot_df['Mean_OT'].min() or 1
    yr = plot_df['Abs_Change'].max() - plot_df['Abs_Change'].min() or 1
    coords = np.column_stack([plot_df['Mean_OT'] / xr, plot_df['Abs_Change'] / yr])

    n = len(plot_df)
    cluster_id = -np.ones(n, dtype=int)
    next_cluster = 0
    PROX = 0.09
    for i in range(n):
        if cluster_id[i] != -1:
            continue
        cluster_id[i] = next_cluster
        for j in range(i + 1, n):
            if cluster_id[j] == -1 and np.linalg.norm(coords[i] - coords[j]) < PROX:
                cluster_id[j] = next_cluster
        next_cluster += 1

    DIRECTIONS = [(14, 14), (14, -18), (-90, 14), (-90, -18),
                  (14, 32), (-100, 32), (14, -36), (-100, -36)]

    for cid in np.unique(cluster_id):
        members = np.where(cluster_id == cid)[0]
        for k, idx in enumerate(members):
            row = plot_df.iloc[idx]
            if row['Feature'] in LABEL_OVERRIDES:
                ox, oy = LABEL_OVERRIDES[row['Feature']]
            else:
                ox, oy = DIRECTIONS[k % len(DIRECTIONS)]
            ax.annotate(row['Feature'], xy=(row['Mean_OT'], row['Abs_Change']),
                        xytext=(ox, oy), textcoords='offset points',
                        fontsize=12, fontweight='bold', zorder=5,
                        arrowprops=dict(arrowstyle='-', color='gray',
                                        linewidth=0.7, alpha=0.7, shrinkA=2, shrinkB=6),
                        bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                                  alpha=0.92, edgecolor='gray', linewidth=0.8))

    ax.axvline(x=importance_threshold, color='blue', linestyle='--',
               linewidth=2, alpha=0.6, label='Median importance', zorder=2)
    ax.axhline(y=change_threshold, color='green', linestyle='--',
               linewidth=2, alpha=0.6, label=f'Illustrative threshold ({change_threshold})', zorder=2)

    ax.tick_params(axis='both', labelsize=13)
    ax.set_xlabel('Mean OT Index Across Both Eras (Importance)', fontsize=15)
    ax.set_ylabel('|Post-Cures $-$ Pre-Cures| Mean OT Index (Magnitude of Change)', fontsize=15)
    ax.set_title(r'CMS Feature Importance vs.\ Confirmed Temporal Change' '\n'
                 r'(colour = permutation-test significance tier, not raw variance)',
                 fontsize=16)
    ax.set_xlim(ax.get_xlim()[0], ax.get_xlim()[1] * 1.12)
    ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] * 1.18)
    ax.legend(fontsize=11, loc='upper right', framealpha=0.95, ncol=1)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=400, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Saved: {output_path}")


def generate_confidence_quadrant():
    """Build the confidence quadrant if the permutation results exist."""
    ot_path = RESULTS_DIR / 'cms' / 'ot_indices_temporal.csv'
    perm_path = RESULTS_DIR / 'cms' / 'robustness' / 'permutation_test.csv'
    out_path = RESULTS_DIR / 'cms' / 'cms_temporal_confidence_quadrant.png'

    if not perm_path.exists():
        print(f"\n⚠️  {perm_path} not found — skipping confidence quadrant.")
        print("   Run `python src/cms_robustness.py --check permutation` first,")
        print("   then `python src/cms_analysis.py --figures-only`.")
        return None

    plot_df = build_confidence_quadrant_data(ot_path, perm_path)
    print(plot_df.sort_values('Mean_OT', ascending=False).to_string(index=False))
    plot_confidence_quadrant(plot_df, out_path)
    return plot_df


# ============================================================================
# MAIN
# ============================================================================

def run_cms_analysis(M=25, p=2, figures_only=False):
    """Run the complete CMS HRRP temporal OT-GSA analysis."""
    print("=" * 80)
    print("CMS HOSPITAL READMISSIONS REDUCTION PROGRAM ANALYSIS")
    print("=" * 80)
    print(f"\nParameters: M={M}, p={p}")
    print(f"Results directory: {RESULTS_DIR / 'cms'}\n")

    indices_path = RESULTS_DIR / 'cms' / 'ot_indices_temporal.csv'

    if figures_only and indices_path.exists():
        results_df = pd.read_csv(indices_path)
    else:
        df = load_and_prepare_data()
        results_df = run_otgsa_by_era(df, M=M, p=p)

        results_df.to_csv(indices_path, index=False)
        print(f"\n✓ Saved OT indices: {indices_path}")

        temporal_summary, feature_stability = compute_temporal_statistics(results_df)

        summary_file = RESULTS_DIR / 'cms' / 'temporal_summary.csv'
        temporal_summary.to_csv(summary_file, index=False)
        print(f"✓ Saved temporal summary: {summary_file}")

        stability_file = RESULTS_DIR / 'cms' / 'feature_stability.csv'
        feature_stability.to_csv(stability_file, index=False)
        print(f"✓ Saved feature stability: {stability_file}")

        compute_single_group_stability(results_df)

    print("\n" + "=" * 80)
    print("GENERATING MANUSCRIPT FIGURES")
    print("=" * 80)
    generate_temporal_shift_figure(results_df)
    generate_confidence_quadrant()

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)

    return results_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CMS HRRP temporal OT-GSA analysis")
    parser.add_argument('--figures-only', action='store_true',
                        help="Regenerate figures from existing CSVs without recomputing indices")
    args = parser.parse_args()

    run_cms_analysis(figures_only=args.figures_only)
