"""
CMS Hospital Readmissions Reduction Program (HRRP) Analysis using OT-GSA
==========================================================================

Temporal fairness audit of the HRRP penalty algorithm across four policy eras
(Pre-Cures, Post-Cures, COVID-Transition, COVID-Recovery) using OT-GSA.

Data preparation pipeline (must run before this script if the prepared CSV
does not yet exist):
    python src/cms_loader.py      # harmonise raw CMS CSVs → data/cms/cms_hrrp_prepared.csv
    python src/cms_workflow.py    # merge with HGI + derive features
                                  #   → results/cms/cms_hrrp_final_prepared.csv

This script loads the final prepared dataset and runs the temporal OT-GSA
analysis restricted to the High-Penalty group (Low-Penalty has no variance).

Usage:
    python src/cms_analysis.py

Outputs (results/cms/):
    - ot_indices_temporal.csv
    - temporal_summary.csv
    - feature_stability.csv
    - post_cures_shock.png
    - fragility_importance_quadrant.png
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.patches as mpatches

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

# Feature categories
STABLE_FEATURES = ['Hospital_Type_Numeric', 'Ownership_Numeric', 'Has_Emergency']
MODERATE_FEATURES = ['Quality_Rating', 'Uses_EHR', 'Volume_Log']
VOLATILE_FEATURES = ['Prior_ERR']
PROXY_FEATURES = ['High_Poverty_State', 'Medicaid_Expansion_State', 'Region']

ALL_FEATURES = STABLE_FEATURES + MODERATE_FEATURES + VOLATILE_FEATURES + PROXY_FEATURES

CATEGORY_MAP = {
    **{f: 'Stable' for f in STABLE_FEATURES},
    **{f: 'Moderate' for f in MODERATE_FEATURES},
    **{f: 'Volatile' for f in VOLATILE_FEATURES},
    **{f: 'Proxy' for f in PROXY_FEATURES}
}

# Colors for visualization
CATEGORY_COLORS = {
    'Stable': '#2ecc71',
    'Moderate': '#3498db',
    'Volatile': '#e74c3c',
    'Proxy': '#f39c12'
}

# ============================================================================
# CORE ANALYSIS FUNCTIONS
# ============================================================================

def load_and_prepare_data() -> pd.DataFrame:
    """
    Load the final prepared CMS HRRP dataset for OT-GSA analysis.

    Resolution order:
      1. results/cms/cms_hrrp_final_prepared.csv  (written by cms_workflow.py)
      2. Automatically runs cms_workflow.run_complete_analysis() if absent.

    Returns:
        pd.DataFrame with columns including Era, Hospital_Group,
        True_High_Risk, Is_FP, Is_FN, and all feature columns.
    """
    # Primary path: output of cms_workflow.py
    prepared_path = RESULTS_DIR / 'cms' / 'cms_hrrp_final_prepared.csv'

    if prepared_path.exists():
        print(f"Loading prepared dataset from: {prepared_path}")
        df = pd.read_csv(prepared_path)
        print(f"✓ Loaded {len(df):,} observations")
    else:
        print(f"Prepared dataset not found at {prepared_path}")
        print("Running cms_workflow.run_complete_analysis() to build it …")
        from cms_workflow import run_complete_analysis
        df, *_ = run_complete_analysis()
        if df is None:
            raise RuntimeError(
                "cms_workflow.run_complete_analysis() did not produce a dataset.\n"
                "Check that raw CMS CSVs are present in data/cms/ and that\n"
                "cms_loader.py ran without errors."
            )

    # Validate required columns
    required_cols = (
        ['Era', 'Hospital_Group', 'True_High_Risk', 'Is_FP', 'Is_FN']
        + ALL_FEATURES
    )
    missing_cols = set(required_cols) - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}\n"
            "Re-run cms_workflow.py to regenerate the prepared dataset."
        )

    return df


def run_otgsa_by_era(df, M=25, p=2):
    """
    Run OT-GSA for each era and error type
    
    Args:
        df: Prepared DataFrame
        M: Number of partitions
        p: Wasserstein distance parameter
        
    Returns:
        pd.DataFrame: OT indices for all eras/errors/features
    """
    print(f"\nRunning OT-GSA (M={M}, p={p})...")
    
    results = []
    
    # Analyze Pre-Cures and COVID-Recovery (main comparison eras)
    for era in ['Pre-Cures', 'COVID-Recovery']:
        era_df = df[df['Era'] == era]
        
        if len(era_df) == 0:
            print(f"  ⚠️  No data for {era}")
            continue
        
        print(f"\n  Era: {era} (n={len(era_df):,})")
        
        # Prepare feature matrix
        X_raw = era_df[ALL_FEATURES].copy()
        scaler = MinMaxScaler()
        X = scaler.fit_transform(X_raw)
        
        # Analyze High-Penalty group only (Low-Penalty has no variance)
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
            
            # Run OT-GSA
            res = ot_indices_1d_python(X_subset, Y_subset, M=M, p=p)
            
            # Store results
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
    """
    Compute temporal statistics for each feature
    
    Args:
        results_df: DataFrame with OT indices across eras
        
    Returns:
        tuple: (temporal_summary, feature_stability)
    """
    print("\nComputing temporal statistics...")
    
    # Summary by feature and era
    temporal_summary = results_df.pivot_table(
        index=['Feature', 'Category'],
        columns='Era',
        values='OT_Index',
        aggfunc='mean'
    ).reset_index()
    
    # Add Post-Cures if available
    if 'Post-Cures' not in temporal_summary.columns:
        temporal_summary['Post-Cures'] = np.nan
    
    # Rename columns for clarity
    temporal_summary.columns.name = None
    temporal_summary = temporal_summary.rename(columns={
        'Pre-Cures': 'Pre-Cures_mean',
        'Post-Cures': 'Post-Cures_mean',
        'COVID-Recovery': 'COVID-Recovery_mean'
    })
    
    # Compute stability metrics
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


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def generate_post_cures_shock_visualization(temporal_summary, output_path):
    """
    Generate improved Post-Cures shock visualization
    
    Args:
        temporal_summary: DataFrame with mean OT by era
        output_path: Path to save figure
    """
    print(f"\nGenerating Post-Cures shock visualization...")
    
    fig, ax = plt.subplots(figsize=(14, 10))
    
    # Era positions
    eras = ['Pre-Cures', 'Post-Cures', 'COVID-Recovery']
    era_cols = ['Pre-Cures_mean', 'Post-Cures_mean', 'COVID-Recovery_mean']
    x_positions = [0, 1, 2]
    
    # Plot each feature
    for _, row in temporal_summary.iterrows():
        feature = row['Feature']
        category = row['Category']
        color = CATEGORY_COLORS.get(category, '#95a5a6')
        
        # Extract values
        values = [row[col] if pd.notna(row[col]) else 0 for col in era_cols]
        
        # Plot line
        ax.plot(x_positions, values,
               marker='o', linewidth=2.5, markersize=10,
               color=color, alpha=0.8, label=f'{feature} ({category})')
        
        # Add value labels - ROUNDED TO 2 DECIMAL PLACES
        for x, y in zip(x_positions, values):
            if y > 0.01:  # Only label significant values
                ax.text(x, y + 0.015, f'{y:.2f}',
                       ha='center', va='bottom', fontsize=12,
                       fontweight='bold', color=color)
    
    # Styling
    ax.set_xticks(x_positions)
    ax.set_xticklabels(eras, fontsize=18, fontweight='bold')
    ax.set_ylabel('Mean OT Index', fontsize=20, fontweight='bold')
    ax.set_title('Temporal Shock in CMS Feature Sensitivities\nDuring 21st Century Cures Act Implementation',
                fontsize=22, fontweight='bold', pad=20)
    ax.tick_params(axis='y', labelsize=16)
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=1.2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Set y-axis limits
    max_val = temporal_summary[era_cols].max().max()
    ax.set_ylim([-0.02, max_val * 1.15])
    
    # Create legend by category
    legend_elements = [
        mpatches.Patch(facecolor=CATEGORY_COLORS['Stable'], label='Stable features', alpha=0.8),
        mpatches.Patch(facecolor=CATEGORY_COLORS['Moderate'], label='Moderate features', alpha=0.8),
        mpatches.Patch(facecolor=CATEGORY_COLORS['Volatile'], label='Volatile features', alpha=0.8),
        mpatches.Patch(facecolor=CATEGORY_COLORS['Proxy'], label='Proxy features', alpha=0.8)
    ]
    
    ax.legend(handles=legend_elements, fontsize=15, loc='upper left',
             frameon=True, fancybox=True, shadow=True)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=400, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"✓ Saved: {output_path}")


def generate_fragility_importance_quadrant(feature_stability, output_path):
    """
    Generate improved fragility vs importance quadrant
    
    Args:
        feature_stability: DataFrame with temporal statistics
        output_path: Path to save figure
    """
    print(f"\nGenerating fragility-importance quadrant...")
    
    fig, ax = plt.subplots(figsize=(14, 10))
    
    # Thresholds - FRAGILITY AT 0.05
    importance_threshold = 0.15
    fragility_threshold = 0.05
    
    # Quadrant colors
    quadrant_colors = {
        'low_low': '#2ecc71',
        'low_high': '#f39c12',
        'high_low': '#3498db',
        'danger': '#e74c3c'
    }
    
    # Plot each feature
    for _, row in feature_stability.iterrows():
        feature = row['Feature']
        mean_ot = row['Mean_OT']
        variance = row['Temporal_Variance']
        
        # Determine quadrant
        if mean_ot >= importance_threshold and variance >= fragility_threshold:
            color = quadrant_colors['danger']
            marker = 's'  # Square
            size = 300
            zorder = 10
        elif mean_ot >= importance_threshold and variance < fragility_threshold:
            color = quadrant_colors['high_low']
            marker = 'o'
            size = 250
            zorder = 5
        elif mean_ot < importance_threshold and variance >= fragility_threshold:
            color = quadrant_colors['low_high']
            marker = '^'
            size = 250
            zorder = 5
        else:
            color = quadrant_colors['low_low']
            marker = 'o'
            size = 200
            zorder = 3
        
        # Plot point
        ax.scatter(mean_ot, variance, c=color, s=size, alpha=0.8,
                  edgecolors='black', linewidth=2, marker=marker, zorder=zorder)
        
        # Smart label positioning
        offset_x = 0.02 if mean_ot > importance_threshold else -0.02
        offset_y = 0.003
        ha = 'left' if mean_ot > importance_threshold else 'right'
        
        ax.text(mean_ot + offset_x, variance + offset_y, feature,
               fontsize=13, fontweight='bold', ha=ha, va='bottom',
               bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                        edgecolor='gray', alpha=0.8))
    
    # Threshold lines
    ax.axhline(y=fragility_threshold, color='red', linestyle='--',
              linewidth=2.5, alpha=0.7, label=f'Fragility threshold (σ² = {fragility_threshold})')
    ax.axvline(x=importance_threshold, color='blue', linestyle='--',
              linewidth=2.5, alpha=0.7, label=f'Importance threshold (Mean OT = {importance_threshold})')
    
    # Quadrant labels
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    
    quadrant_style = dict(fontsize=15, fontweight='bold', alpha=0.6,
                         bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.7))
    
    ax.text(0.02, ylim[1] * 0.92, 'Low importance\nHigh fragility',
           color=quadrant_colors['low_high'], **quadrant_style)
    
    ax.text(xlim[1] * 0.70, ylim[1] * 0.92, 'Danger zone:\nHigh importance\nHigh fragility',
           color=quadrant_colors['danger'], **quadrant_style)
    
    ax.text(0.02, ylim[0] + 0.003, 'Low importance\nLow fragility',
           color=quadrant_colors['low_low'], **quadrant_style)
    
    ax.text(xlim[1] * 0.70, ylim[0] + 0.003, 'High importance\nLow fragility',
           color=quadrant_colors['high_low'], **quadrant_style)
    
    # Styling
    ax.set_xlabel('Mean OT Index (Feature Importance)', fontsize=20, fontweight='bold')
    ax.set_ylabel('Temporal Variance σ² (Fragility)', fontsize=20, fontweight='bold')
    ax.set_title('Feature Importance vs Temporal Stability',
                fontsize=22, fontweight='bold', pad=20)
    ax.tick_params(axis='both', labelsize=16)
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=1.2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Legend
    ax.legend(fontsize=14, loc='lower right', frameon=True,
             fancybox=True, shadow=True)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=400, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"✓ Saved: {output_path}")


# ============================================================================
# MAIN ANALYSIS
# ============================================================================

def run_cms_analysis(M=25, p=2):
    """
    Run complete CMS HRRP OT-GSA analysis
    
    Args:
        M: Number of partitions for OT-GSA (default: 25)
        p: Wasserstein distance parameter (default: 2)
    """
    print("="*80)
    print("CMS HOSPITAL READMISSIONS REDUCTION PROGRAM ANALYSIS")
    print("="*80)
    print(f"\nParameters: M={M}, p={p}")
    print(f"Data directory: {DATA_DIR}")
    print(f"Results directory: {RESULTS_DIR / 'cms'}\n")
    
    # Load data
    df = load_and_prepare_data()
    
    # Run OT-GSA
    results_df = run_otgsa_by_era(df, M=M, p=p)
    
    # Save OT indices
    output_file = RESULTS_DIR / 'cms' / 'ot_indices_temporal.csv'
    results_df.to_csv(output_file, index=False)
    print(f"\n✓ Saved OT indices: {output_file}")
    
    # Compute temporal statistics
    temporal_summary, feature_stability = compute_temporal_statistics(results_df)
    
    # Save statistics
    summary_file = RESULTS_DIR / 'cms' / 'temporal_summary.csv'
    temporal_summary.to_csv(summary_file, index=False)
    print(f"✓ Saved temporal summary: {summary_file}")
    
    stability_file = RESULTS_DIR / 'cms' / 'feature_stability.csv'
    feature_stability.to_csv(stability_file, index=False)
    print(f"✓ Saved feature stability: {stability_file}")
    
    # Generate visualizations
    print("\n" + "="*80)
    print("GENERATING VISUALIZATIONS")
    print("="*80)
    
    shock_file = RESULTS_DIR / 'cms' / 'post_cures_shock.png'
    generate_post_cures_shock_visualization(temporal_summary, shock_file)
    
    quadrant_file = RESULTS_DIR / 'cms' / 'fragility_importance_quadrant.png'
    generate_fragility_importance_quadrant(feature_stability, quadrant_file)
    
    # Summary statistics
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print("\nTemporal Instability (Top 5):")
    print(feature_stability.nlargest(5, 'Temporal_Variance')[
        ['Feature', 'Category', 'Mean_OT', 'Temporal_Variance']
    ])
    
    print("\nDanger Zone Features (High importance + High fragility):")
    danger_zone = feature_stability[
        (feature_stability['Mean_OT'] >= 0.15) & 
        (feature_stability['Temporal_Variance'] >= 0.05)
    ]
    if len(danger_zone) > 0:
        print(danger_zone[['Feature', 'Category', 'Mean_OT', 'Temporal_Variance']])
    else:
        print("  None")
    
    return results_df, temporal_summary, feature_stability


if __name__ == "__main__":
    # Set plotting style
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")
    
    # Run analysis
    results_df, temporal_summary, feature_stability = run_cms_analysis(M=25, p=2)
