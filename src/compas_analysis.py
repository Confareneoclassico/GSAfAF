"""
COMPAS Recidivism Analysis using OT-GSA
========================================

Usage:
    python src/compas_analysis.py
    
Outputs:
    - results/compas/ot_indices.csv
    - results/compas/taxonomy_classification.csv
    - results/compas/taxonomy_dashboard.png
    - results/compas/counterfactual_comparison.png
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List
from enum import Enum
from dataclasses import dataclass
from matplotlib.patches import Patch

# Setup paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
RESULTS_DIR = PROJECT_ROOT / 'results'
sys.path.append(str(PROJECT_ROOT / 'src'))

# Import OT-GSA functions
from ot_fairness_audit import MinMaxScaler, ot_indices_1d_python

# Ensure output directories exist
(RESULTS_DIR / 'compas').mkdir(parents=True, exist_ok=True)

# ============================================================================
# ETHICAL SENSITIVITY TAXONOMY
# ============================================================================

class SensitivityPattern(Enum):
    STRUCTURAL_AMPLIFICATION = "structural_amplification"
    ASYMMETRIC_RELIABILITY = "asymmetric_reliability"
    EPISTEMIC_FRAGILITY = "epistemic_fragility"
    LEGITIMATE_RELIANCE = "legitimate_reliance"
    LOW_SENSITIVITY = "low_sensitivity"

@dataclass
class SensitivityInterpretation:
    pattern: SensitivityPattern
    description: str
    criteria: str
    ethical_implication: str
    intervention: str

SENSITIVITY_TAXONOMY = {
    SensitivityPattern.STRUCTURAL_AMPLIFICATION: SensitivityInterpretation(
        pattern=SensitivityPattern.STRUCTURAL_AMPLIFICATION,
        description="High sensitivity to proxy with known disparate impact",
        criteria="OT Index > 0.2 for feature correlated with protected class",
        ethical_implication="Systemic bias encoded through proxy features",
        intervention="Reweight, add counterbalancing factors, or remove"
    ),
    SensitivityPattern.ASYMMETRIC_RELIABILITY: SensitivityInterpretation(
        pattern=SensitivityPattern.ASYMMETRIC_RELIABILITY,
        description="Different features drive errors across groups",
        criteria="Asymmetry > 0.15 in OT Index across groups",
        ethical_implication="Differential reliability; unfair treatment",
        intervention="Group-specific calibration or redesign"
    ),
    SensitivityPattern.EPISTEMIC_FRAGILITY: SensitivityInterpretation(
        pattern=SensitivityPattern.EPISTEMIC_FRAGILITY,
        description="High sensitivity to unstable/volatile features",
        criteria="OT Index > 0.25 for volatile feature",
        ethical_implication="Conclusions not robust to distributional shifts",
        intervention="Replace with stable proxies"
    ),
    SensitivityPattern.LEGITIMATE_RELIANCE: SensitivityInterpretation(
        pattern=SensitivityPattern.LEGITIMATE_RELIANCE,
        description="High but symmetric sensitivity to justified feature",
        criteria="OT Index > 0.25, asymmetry < 0.15",
        ethical_implication="Expected behavior; monitor for drift",
        intervention="Document and monitor"
    )
}

class SensitivityClassifier:
    """Classifies OT-SA results into ethical sensitivity patterns"""
    
    def __init__(self, asymmetry_threshold=0.15, high_threshold=0.25):
        self.asymmetry_threshold = asymmetry_threshold
        self.high_threshold = high_threshold
        self.proxy_features = {
            'priors_count': 'Encodes policing bias',
            'juv_fel_count': 'Encodes early policing',
            'juv_misd_count': 'Encodes early policing',
        }
        self.volatile_features = ['c_days_from_compas']
    
    def classify_feature(self, feature_name: str, ot_indices: Dict[str, float]) -> List[SensitivityPattern]:
        patterns = []
        indices_list = list(ot_indices.values())
        max_index = max(indices_list)
        min_index = min(indices_list)
        asymmetry = max_index - min_index
        
        # Rule 0: Low sensitivity (check first)
        if max_index < 0.15:
            patterns.append(SensitivityPattern.LOW_SENSITIVITY)
            return patterns
        
        # Rule 1: Structural amplification
        if feature_name in self.proxy_features and max_index > 0.2:
            patterns.append(SensitivityPattern.STRUCTURAL_AMPLIFICATION)
        
        # Rule 2: Asymmetric reliability
        if asymmetry > self.asymmetry_threshold:
            patterns.append(SensitivityPattern.ASYMMETRIC_RELIABILITY)
        
        # Rule 3: Epistemic fragility
        if any(vf in feature_name for vf in self.volatile_features) and max_index > 0.25:
            patterns.append(SensitivityPattern.EPISTEMIC_FRAGILITY)
        
        # Rule 4: Legitimate reliance (default if high but symmetric)
        if max_index > self.high_threshold and asymmetry < self.asymmetry_threshold:
            if not patterns:
                patterns.append(SensitivityPattern.LEGITIMATE_RELIANCE)
        
        return patterns if patterns else [SensitivityPattern.LEGITIMATE_RELIANCE]
    
    def generate_report(self, results_df: pd.DataFrame) -> pd.DataFrame:
        classifications = []
        
        for feature in results_df['Feature'].unique():
            feature_data = results_df[results_df['Feature'] == feature]
            
            for error_type in feature_data['Error_Type'].unique():
                error_data = feature_data[feature_data['Error_Type'] == error_type]
                ot_indices = dict(zip(error_data['Group'], error_data['OT_Index']))
                patterns = self.classify_feature(feature, ot_indices)
                
                max_ot = error_data['OT_Index'].max()
                min_ot = error_data['OT_Index'].min()
                asymmetry = max_ot - min_ot
                
                for pattern in patterns:
                    interp = SENSITIVITY_TAXONOMY.get(pattern, 
                        SensitivityInterpretation(pattern, "", "", "", ""))
                    classifications.append({
                        'Feature': feature,
                        'Error_Type': error_type,
                        'Pattern': pattern.value,
                        'Max_OT_Index': max_ot,
                        'Min_OT_Index': min_ot,
                        'Asymmetry': asymmetry,
                        'Interpretation': interp.ethical_implication,
                        'Intervention': interp.intervention
                    })
        
        return pd.DataFrame(classifications)

# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_taxonomy_dashboard(classification_df, output_path):
    """Generate taxonomy dashboard with 2 subplots"""
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 14))
    
    # TOP: Pattern Frequency
    ax1 = axes[0]
    pattern_counts = classification_df['Pattern'].value_counts()
    colors = plt.cm.Set3(range(len(pattern_counts)))
    
    bars = ax1.barh(range(len(pattern_counts)), pattern_counts.values, 
                    color=colors, alpha=0.8, edgecolors='black', linewidth=1.5)
    
    ax1.set_yticks(range(len(pattern_counts)))
    ax1.set_yticklabels([p.replace('_', ' ').title() for p in pattern_counts.index], 
                        fontsize=16, fontweight='bold')
    ax1.set_xlabel('Frequency', fontsize=18, fontweight='bold')
    ax1.set_title('Sensitivity Pattern Distribution', fontweight='bold', fontsize=20, pad=20)
    ax1.grid(True, alpha=0.3, axis='x', linestyle='--', linewidth=1.2)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    for bar, count in zip(bars, pattern_counts.values):
        width = bar.get_width()
        ax1.text(width + 0.3, bar.get_y() + bar.get_height()/2, 
                f'{int(count)}', ha='left', va='center', 
                fontsize=15, fontweight='bold')
    
    # BOTTOM: Intervention Priority
    ax2 = axes[1]
    intervention_priority = classification_df.groupby('Pattern')['Max_OT_Index'].mean().sort_values(ascending=False)
    colors_priority = plt.cm.Reds(np.linspace(0.4, 0.9, len(intervention_priority)))
    
    bars = ax2.bar(range(len(intervention_priority)), intervention_priority.values, 
                   color=colors_priority, alpha=0.85, edgecolors='black', 
                   linewidth=1.5, width=0.65)
    
    ax2.set_xticks(range(len(intervention_priority)))
    ax2.set_xticklabels([p.replace('_', '\n').title() for p in intervention_priority.index], 
                        rotation=0, ha='center', fontsize=15, fontweight='bold')
    ax2.set_ylabel('Average Max OT Index', fontsize=18, fontweight='bold')
    ax2.set_title('Intervention Priority by Pattern', fontweight='bold', fontsize=20, pad=20)
    ax2.grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=1.2)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    for bar in bars:
        height = bar.get_height()
        rounded_height = float(f'{height:.2g}')
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.012,
                f'{rounded_height:.2f}', ha='center', va='bottom', 
                fontsize=15, fontweight='bold')
    
    max_val = intervention_priority.max()
    ax2.set_ylim([0, max_val * 1.18])
    
    plt.suptitle('Ethical Sensitivity Taxonomy Dashboard', 
                 fontsize=22, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(output_path, dpi=400, bbox_inches='tight', facecolor='white')
    plt.close()

# ============================================================================
# MAIN ANALYSIS
# ============================================================================

def run_compas_analysis(M=25, p=2):
    """
    Run complete COMPAS OT-GSA analysis
    
    Args:
        M: Number of partitions for OT-GSA (default: 25)
        p: Wasserstein distance parameter (default: 2)
    """
    
    print("="*80)
    print("COMPAS RECIDIVISM ANALYSIS USING OT-GSA")
    print("="*80)
    print(f"\nParameters: M={M}, p={p}")
    print(f"Data directory: {DATA_DIR}")
    print(f"Results directory: {RESULTS_DIR / 'compas'}\n")
    
    # Load data
    data_path = DATA_DIR / 'compas' / 'compas_recidivism_data.csv'
    print(f"Loading data from: {data_path}")
    df = pd.read_csv(data_path)
    
    # Apply ProPublica filters
    df = df[df['c_charge_degree'].isin(['F', 'M'])]
    df = df[df['type_of_assessment'] == 'Risk of Recidivism']
    df = df[df['days_b_screening_arrest'].between(-30, 30)]
    df = df[df['race'].isin(['African-American', 'Caucasian'])]
    df = df[~df['decile_score'].isna()]
    
    print(f"✓ Filtered data: {len(df):,} observations")
    
    # Create predictions and errors
    df['is_high_risk'] = df['decile_score'].apply(lambda x: 1 if x >= 5 else 0)
    df['is_fp'] = ((df['is_high_risk'] == 1) & (df['two_year_recid'] == 0)).astype(int)
    df['is_fn'] = ((df['is_high_risk'] == 0) & (df['two_year_recid'] == 1)).astype(int)
    
    # Define features
    feature_cols = ['age', 'priors_count', 'juv_fel_count', 
                    'juv_misd_count', 'juv_other_count', 'c_days_from_compas']
    
    # Scale features
    X_raw = df[feature_cols].copy()
    scaler = MinMaxScaler()
    X = scaler.fit_transform(X_raw)
    
    print(f"✓ Features: {', '.join(feature_cols)}\n")
    
    # Run OT-GSA for each group and error type
    print("[STEP 1] Computing OT-GSA indices...")
    baseline_results = []
    
    for group in ['African-American', 'Caucasian']:
        for error_type, error_col in [('FPR', 'is_fp'), ('FNR', 'is_fn')]:
            print(f"  Processing: {group} - {error_type}")
            
            if error_type == 'FPR':
                mask = (df['race'] == group) & (df['two_year_recid'] == 0)
            else:
                mask = (df['race'] == group) & (df['two_year_recid'] == 1)
            
            X_subset = X[mask.values]
            Y_subset = df.loc[mask, error_col].values.reshape(-1, 1)
            
            if len(Y_subset) > 0:
                res = ot_indices_1d_python(X_subset, Y_subset, M=M, p=p)
                baseline_results.append({
                    'Group': group,
                    'Error_Type': error_type,
                    'Features': feature_cols,
                    'OT_Indices': res['indices']
                })
    
    # Convert to DataFrame
    output_data = []
    for res in baseline_results:
        for i, feature in enumerate(res['Features']):
            output_data.append({
                'Group': res['Group'],
                'Error_Type': res['Error_Type'],
                'Feature': feature,
                'OT_Index': res['OT_Indices'][i]
            })
    
    results_df = pd.DataFrame(output_data)
    
    # Save OT indices
    output_file = RESULTS_DIR / 'compas' / 'ot_indices.csv'
    results_df.to_csv(output_file, index=False)
    print(f"\n✓ Saved OT indices: {output_file}")
    
    # Classify patterns
    print("\n[STEP 2] Classifying sensitivity patterns...")
    classifier = SensitivityClassifier()
    classification_df = classifier.generate_report(results_df)
    
    # Save classifications
    class_file = RESULTS_DIR / 'compas' / 'taxonomy_classification.csv'
    classification_df.to_csv(class_file, index=False)
    print(f"✓ Saved classifications: {class_file}")
    
    # Generate visualization
    print("\n[STEP 3] Generating visualizations...")
    viz_file = RESULTS_DIR / 'compas' / 'taxonomy_dashboard.png'
    plot_taxonomy_dashboard(classification_df, viz_file)
    print(f"✓ Saved visualization: {viz_file}")
    
    # Summary statistics
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print("\nPattern Summary:")
    print(classification_df['Pattern'].value_counts())
    print("\nTop Features by Max OT Index:")
    print(classification_df.nlargest(5, 'Max_OT_Index')[['Feature', 'Error_Type', 'Max_OT_Index', 'Pattern']])
    
    return results_df, classification_df

if __name__ == "__main__":
    # Set plotting style
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")
    
    # Run analysis
    results_df, classification_df = run_compas_analysis(M=25, p=2)
