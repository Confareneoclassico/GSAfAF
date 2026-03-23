"""
CMS HRRP Single-Group Temporal Analysis
========================================

Because Low-Penalty hospitals show no variance in prediction errors,
this script analyses temporal trends *within* the High-Penalty group.

Prerequisite:
    Run src/cms_workflow.py first to generate:
        results/cms/ot_indices_temporal.csv

Outputs (results/cms/):
    - cms_single_group_stability.csv
    - cms_single_group_summary_stats.csv
    - cms_single_group_temporal_analysis.png
    - cms_post_cures_shock_diagram.png
    - cms_fragility_importance_quadrant.png
    - cms_feature_trajectories_by_category.png

Usage:
    python src/cms_single_group_analysis.py
"""

import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.parent
RESULTS_DIR  = PROJECT_ROOT / 'results' / 'cms'


# ============================================================================
# MAIN ANALYSIS FUNCTION
# ============================================================================

def analyze_single_group_temporal(
    results_csv:      Path = None,
    feature_metadata: dict = None,
) -> tuple:
    """
    Analyse temporal trends within the High-Penalty group.

    Args:
        results_csv:      Path to OT indices CSV (default: results/cms/ot_indices_temporal.csv).
        feature_metadata: Dict mapping category names to feature lists.
                          Defaults to the standard HRRP feature taxonomy.

    Returns:
        (results_df, stability_df)
    """
    if results_csv is None:
        results_csv = RESULTS_DIR / 'ot_indices_temporal.csv'

    results_csv = Path(results_csv)

    print("=" * 80)
    print("SINGLE-GROUP TEMPORAL ANALYSIS")
    print("=" * 80)

    if not results_csv.exists():
        raise FileNotFoundError(
            f"OT indices file not found: {results_csv}\n"
            "Run src/cms_workflow.py first to generate it."
        )

    df = pd.read_csv(results_csv)
    print(f"\n✓ Loaded {len(df):,} OT index measurements")
    print(f"  Eras:       {df['Era'].unique()}")
    print(f"  Groups:     {df['Group'].unique()}")
    print(f"  Error types:{df['Error_Type'].unique()}")
    print(f"  Features:   {df['Feature'].nunique()}")

    # Default feature taxonomy
    if feature_metadata is None:
        feature_metadata = {
            'proxy':    ['High_Poverty_State', 'Medicaid_Expansion_State', 'Region'],
            'volatile': ['Prior_ERR'],
            'stable':   ['Hospital_Type_Numeric', 'Ownership_Numeric', 'Has_Emergency'],
            'moderate': ['Quality_Rating', 'Uses_EHR', 'Volume_Log'],
        }

    def classify_feature(feature: str) -> str:
        for ftype, feats in feature_metadata.items():
            if feature in feats:
                return ftype.upper()
        return 'OTHER'

    df['Feature_Type'] = df['Feature'].apply(classify_feature)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # ANALYSIS 1: Temporal Evolution by Feature Type
    # -----------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("ANALYSIS 1: TEMPORAL EVOLUTION BY FEATURE TYPE")
    print("=" * 80)

    temporal_by_type = (
        df.groupby(['Era', 'Feature_Type', 'Error_Type'])['OT_Index']
          .mean()
          .reset_index()
    )

    pivot = temporal_by_type.pivot_table(
        index=['Feature_Type', 'Error_Type'],
        columns='Era',
        values='OT_Index',
    ).round(4)
    print(f"\nMean OT Index by Era and Feature Type:\n{pivot}")

    print("\n" + "-" * 80)
    print("TEMPORAL CHANGES (Pre-Cures → COVID-Recovery)")
    print("-" * 80)

    for ftype in df['Feature_Type'].unique():
        for error_type in ['FPR', 'FNR']:
            pre  = temporal_by_type.loc[
                (temporal_by_type['Era'] == 'Pre-Cures') &
                (temporal_by_type['Feature_Type'] == ftype) &
                (temporal_by_type['Error_Type'] == error_type),
                'OT_Index'
            ].values

            post = temporal_by_type.loc[
                (temporal_by_type['Era'] == 'COVID-Recovery') &
                (temporal_by_type['Feature_Type'] == ftype) &
                (temporal_by_type['Error_Type'] == error_type),
                'OT_Index'
            ].values

            if len(pre) > 0 and len(post) > 0:
                change     = post[0] - pre[0]
                pct_change = (change / pre[0] * 100) if pre[0] != 0 else 0
                direction  = "↑" if change > 0 else "↓"
                print(f"\n{ftype} – {error_type}:")
                print(f"  Pre-Cures:      {pre[0]:.4f}")
                print(f"  COVID-Recovery: {post[0]:.4f}")
                print(f"  Change: {direction} {abs(change):.4f} ({pct_change:+.1f}%)")

    # -----------------------------------------------------------------------
    # ANALYSIS 2: Feature Importance Rankings by Era
    # -----------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("ANALYSIS 2: FEATURE IMPORTANCE RANKINGS BY ERA")
    print("=" * 80)

    for era in ['Pre-Cures', 'COVID-Recovery']:
        if era in df['Era'].values:
            era_data    = df[df['Era'] == era]
            importance  = era_data.groupby('Feature')['OT_Index'].mean().sort_values(ascending=False)
            print(f"\n{era} – Top 5:")
            print("-" * 60)
            for i, (feat, val) in enumerate(importance.head(5).items(), 1):
                print(f"  {i}. {feat:30s} OT={val:.4f}  [{classify_feature(feat)}]")

    # -----------------------------------------------------------------------
    # ANALYSIS 3: Temporal Stability
    # -----------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("ANALYSIS 3: TEMPORAL STABILITY ANALYSIS")
    print("=" * 80)

    stability_rows = []
    for feature in df['Feature'].unique():
        feat_data = df[df['Feature'] == feature]
        mean_ot   = feat_data['OT_Index'].mean()
        t_var     = feat_data['OT_Index'].var()
        cv        = (feat_data['OT_Index'].std() / mean_ot) if mean_ot > 0 else 0
        stability_rows.append({
            'Feature':             feature,
            'Feature_Type':        classify_feature(feature),
            'Mean_OT':             mean_ot,
            'Temporal_Variance':   t_var,
            'CV':                  cv,
            'Epistemically_Fragile': t_var > 0.01,
            'N_Eras':              feat_data['Era'].nunique(),
        })

    stability_df = (
        pd.DataFrame(stability_rows)
          .sort_values('Temporal_Variance', ascending=False)
    )

    print("\nTop 5 Most Temporally Unstable Features:")
    for _, row in stability_df.head(5).iterrows():
        tag = "⚠️ FRAGILE" if row['Epistemically_Fragile'] else "✓ Stable"
        print(f"  {row['Feature']:30s} σ²={row['Temporal_Variance']:.4f}  {tag}")

    print("\nBottom 5 Most Stable Features:")
    for _, row in stability_df.tail(5).iterrows():
        tag = "⚠️ FRAGILE" if row['Epistemically_Fragile'] else "✓ Stable"
        print(f"  {row['Feature']:30s} σ²={row['Temporal_Variance']:.4f}  {tag}")

    stab_path = RESULTS_DIR / 'cms_single_group_stability.csv'
    stability_df.to_csv(stab_path, index=False)
    print(f"\n✓ Saved: {stab_path}")

    # -----------------------------------------------------------------------
    # ANALYSIS 4: Policy Impact – Proxy Features
    # -----------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("ANALYSIS 4: POLICY IMPACT ASSESSMENT")
    print("=" * 80)
    print("\nSOCIOECONOMIC PROXY FEATURES (potential disparate impact):")
    print("-" * 60)

    for feature in feature_metadata['proxy']:
        if feature in df['Feature'].values:
            feat_data = df[df['Feature'] == feature]
            print(f"\n{feature}:")
            for era in ['Pre-Cures', 'Post-Cures', 'COVID-Recovery']:
                if era in feat_data['Era'].values:
                    val = feat_data[feat_data['Era'] == era]['OT_Index'].mean()
                    print(f"  {era:20s} OT = {val:.4f}")

            pre  = feat_data[feat_data['Era'] == 'Pre-Cures']['OT_Index'].mean()
            post = feat_data[feat_data['Era'] == 'COVID-Recovery']['OT_Index'].mean()
            if not np.isnan(pre) and not np.isnan(post):
                trend = "WORSENING ⚠️" if post > pre else "IMPROVING ✓"
                print(f"  Trend: {trend}")

    # -----------------------------------------------------------------------
    # VISUALISATIONS
    # -----------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("GENERATING VISUALISATIONS")
    print("=" * 80)

    eras_order   = ['Pre-Cures', 'Post-Cures', 'COVID-Recovery']
    eras_present = [e for e in eras_order if e in df['Era'].values]

    # --- Figure 1: 2×2 overview ---
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    ax = axes[0, 0]
    for ftype in df['Feature_Type'].unique():
        means = (df[df['Feature_Type'] == ftype]
                   .groupby('Era')['OT_Index'].mean()
                   .reindex(eras_present))
        ax.plot(range(len(eras_present)), means.values,
                marker='o', linewidth=2.5, markersize=10, label=ftype)
    ax.set_xticks(range(len(eras_present)))
    ax.set_xticklabels(eras_present, rotation=45, ha='right')
    ax.set(ylabel='Mean OT Index',
           title='Temporal Evolution by Feature Type\n(High-Penalty Group Only)')
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    for era in ['Pre-Cures', 'COVID-Recovery']:
        if era in df['Era'].values:
            top5 = (df[df['Era'] == era]
                      .groupby('Feature')['OT_Index'].mean()
                      .nlargest(5))
            ax.barh(range(len(top5)), top5.values, alpha=0.7, label=era)
            ax.set_yticks(range(len(top5)))
            ax.set_yticklabels(top5.index, fontsize=9)
    ax.set(xlabel='Mean OT Index', title='Top 5 Features by Era')
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3, axis='x')

    ax = axes[1, 0]
    colours = ['#d62728' if x else '#2ca02c'
               for x in stability_df['Epistemically_Fragile']]
    ax.scatter(stability_df['Mean_OT'], stability_df['Temporal_Variance'],
               s=100, alpha=0.7, c=colours, edgecolors='black', linewidth=1)
    ax.axhline(y=0.05, color='red', linestyle='--', alpha=0.5, label='Fragility (σ²=0.05)')
    ax.set(xlabel='Mean OT Index', ylabel='Temporal Variance',
           title='Feature Importance vs. Temporal Stability')
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    for feature in feature_metadata['proxy']:
        if feature in df['Feature'].values:
            means = (df[df['Feature'] == feature]
                       .groupby('Era')['OT_Index'].mean()
                       .reindex(eras_present))
            ax.plot(range(len(eras_present)), means.values,
                    marker='o', linewidth=2.5, markersize=10, label=feature)
    ax.set_xticks(range(len(eras_present)))
    ax.set_xticklabels(eras_present, rotation=45, ha='right')
    ax.set(ylabel='OT Index', title='Socioeconomic Proxy Features Over Time')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    plt.suptitle('CMS HRRP Single-Group Temporal Analysis\n(High-Penalty Hospitals)',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    p1 = RESULTS_DIR / 'cms_single_group_temporal_analysis.png'
    plt.savefig(p1, dpi=400, bbox_inches='tight'); plt.close()
    print(f"✓ Saved: {p1}")

    # --- Figure 2: Post-Cures shock grouped bar ---
    fig2, ax = plt.subplots(figsize=(14, 8))
    feature_types = df['Feature_Type'].unique()
    x     = np.arange(len(feature_types))
    width = 0.25
    era_colors = {'Pre-Cures': '#2ca02c', 'Post-Cures': '#d62728',
                  'COVID-Recovery': '#1f77b4'}
    pre_mean = df[df['Era'] == 'Pre-Cures']['OT_Index'].mean()

    for i, era in enumerate(['Pre-Cures', 'Post-Cures', 'COVID-Recovery']):
        vals = []
        for ft in feature_types:
            sub = df[(df['Feature_Type'] == ft) & (df['Era'] == era)]
            vals.append(sub['OT_Index'].mean() if len(sub) else 0)
        bars = ax.bar(x + i * width, vals, width, label=era,
                      color=era_colors.get(era, 'gray'),
                      alpha=0.9, edgecolor='black', linewidth=1.5)
        for bar in bars:
            h = bar.get_height()
            if h > 0.01:
                ax.text(bar.get_x() + bar.get_width() / 2., h,
                        f'{h:.2f}', ha='center', va='bottom',
                        fontsize=12, fontweight='bold')

    ax.axhline(y=pre_mean, color='green', linestyle='--', linewidth=2,
               alpha=0.5, label=f'Pre-Cures baseline ({pre_mean:.3f})')
    ax.set_xticks(x + width)
    ax.set_xticklabels([ft.title() for ft in feature_types], fontsize=12)
    ax.set(xlabel='Feature Type', ylabel='Mean OT Index',
           title='Temporal Shock in CMS Feature Sensitivities')
    ax.legend(fontsize=12, loc='upper left', framealpha=0.95)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    p2 = RESULTS_DIR / 'cms_post_cures_shock_diagram.png'
    plt.savefig(p2, dpi=400, bbox_inches='tight'); plt.close()
    print(f"✓ Saved: {p2}")

    # --- Figure 3: Fragility-importance quadrant ---
    fig3, ax = plt.subplots(figsize=(14, 10))
    importance_threshold = stability_df['Mean_OT'].median()
    fragility_threshold  = 0.05
    type_colors = {'PROXY': '#d62728', 'VOLATILE': '#ff7f0e',
                   'MODERATE': '#2ca02c', 'STABLE': '#1f77b4', 'OTHER': '#9467bd'}
    colours = [type_colors.get(row['Feature_Type'], '#9467bd')
               for _, row in stability_df.iterrows()]

    ax.scatter(stability_df['Mean_OT'], stability_df['Temporal_Variance'],
               s=200, alpha=0.7, c=colours, edgecolors='black', linewidth=2)

    for _, row in stability_df.iterrows():
        if row['Mean_OT'] > 0.05 or row['Temporal_Variance'] > 0.02:
            ax.annotate(
                row['Feature'],
                xy=(row['Mean_OT'], row['Temporal_Variance']),
                xytext=(5, 5), textcoords='offset points',
                fontsize=11, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                          alpha=0.8, edgecolor='gray'),
            )

    ax.axhline(y=fragility_threshold, color='red', linestyle='--',
               linewidth=2.5, alpha=0.7,
               label=f'Fragility threshold (σ² = {fragility_threshold})')
    ax.axvline(x=importance_threshold, color='blue', linestyle='--',
               linewidth=2.5, alpha=0.7, label='Importance threshold (median OT)')

    ylim = ax.get_ylim(); xlim = ax.get_xlim()
    ax.text(0.01, 0.002, 'Stable &\nUnimportant\n(Safe to ignore)',
            fontsize=11, ha='left', va='bottom',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='lightgreen', alpha=0.4))
    ax.text(xlim[1] * 0.95, 0.005, 'Important &\nStable\n(Reliable)',
            fontsize=11, ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='lightblue', alpha=0.4))
    ax.text(0.02, ylim[1] * 0.95, 'Fragile but\nUnimportant\n(Monitor)',
            fontsize=11, ha='left', va='top',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow', alpha=0.4))
    ax.text(xlim[1] * 0.95, ylim[1] * 0.85, '⚠️ DANGER ZONE\nHigh impact +\nEpistemically fragile',
            fontsize=11, ha='right', va='top', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#ffcccc',
                      alpha=0.8, edgecolor='red', linewidth=2))

    legend_elements = [mpatches.Patch(facecolor=c, edgecolor='black', label=ft.title())
                       for ft, c in type_colors.items()
                       if ft in stability_df['Feature_Type'].values]
    leg1 = ax.legend(handles=legend_elements, title='Feature Type',
                     loc='upper left', bbox_to_anchor=(0.02, 0.88), fontsize=10)
    ax.add_artist(leg1)
    ax.legend(loc='lower right', fontsize=10)
    ax.set(xlabel='Mean OT Index (Feature Importance)',
           ylabel='Temporal Variance σ² (Fragility)',
           title='Fragility-Importance Quadrant Analysis')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    p3 = RESULTS_DIR / 'cms_fragility_importance_quadrant.png'
    plt.savefig(p3, dpi=300, bbox_inches='tight'); plt.close()
    print(f"✓ Saved: {p3}")

    # --- Figure 4: Trajectories by category ---
    fig4, axes = plt.subplots(2, 2, figsize=(16, 12))
    categories = [
        ('PROXY',    'Socioeconomic Proxies'),
        ('VOLATILE', 'Temporally Volatile'),
        ('MODERATE', 'Quality/Volume'),
        ('STABLE',   'Infrastructure'),
    ]
    for idx, (ftype, title) in enumerate(categories):
        ax   = axes[idx // 2, idx % 2]
        feats = stability_df[stability_df['Feature_Type'] == ftype]['Feature'].values
        for feat in feats[:5]:
            feat_data = df[df['Feature'] == feat]
            era_means = feat_data.groupby('Era')['OT_Index'].mean().reindex(eras_present)
            era_stds  = feat_data.groupby('Era')['OT_Index'].std().reindex(eras_present)
            ax.errorbar(range(len(eras_present)), era_means.values,
                        yerr=era_stds.values, marker='o', linewidth=2.5,
                        markersize=10, capsize=5, label=feat, alpha=0.8)
        ax.set_xticks(range(len(eras_present)))
        ax.set_xticklabels(eras_present, rotation=45, ha='right')
        ax.set(ylabel='OT Index', title=title)
        ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
        if 'Post-Cures' in eras_present:
            pi = eras_present.index('Post-Cures')
            ax.axvspan(pi - 0.3, pi + 0.3, alpha=0.15, color='red')

    plt.suptitle('Temporal Trajectories by Feature Category\n'
                 '(Error bars = within-era SD)',
                 fontsize=15, fontweight='bold')
    plt.tight_layout()
    p4 = RESULTS_DIR / 'cms_feature_trajectories_by_category.png'
    plt.savefig(p4, dpi=300, bbox_inches='tight'); plt.close()
    print(f"✓ Saved: {p4}")

    # -----------------------------------------------------------------------
    # Summary statistics
    # -----------------------------------------------------------------------
    summary = (
        df.groupby(['Era', 'Feature_Type'])['OT_Index']
          .agg(['mean', 'std', 'min', 'max'])
          .round(4)
    )
    print(f"\nOT Index by Era & Feature Type:\n{summary}")

    summary_path = RESULTS_DIR / 'cms_single_group_summary_stats.csv'
    summary.to_csv(summary_path)
    print(f"\n✓ Saved: {summary_path}")

    return df, stability_df


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    feature_metadata = {
        'proxy':    ['High_Poverty_State', 'Medicaid_Expansion_State', 'Region'],
        'volatile': ['Prior_ERR'],
        'stable':   ['Hospital_Type_Numeric', 'Ownership_Numeric', 'Has_Emergency'],
        'moderate': ['Quality_Rating', 'Uses_EHR', 'Volume_Log'],
    }

    results_df, stability_df = analyze_single_group_temporal(
        feature_metadata=feature_metadata,
    )

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)
    print("\nOutputs saved to results/cms/")
