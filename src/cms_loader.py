"""
CMS HRRP Multi-Year Data Loader
================================

Loads and harmonizes raw CMS Hospital Readmissions Reduction Program CSVs
across fiscal years 2018-2025. Handles inconsistent filenames, column naming
changes, and overlapping 3-year rolling measurement windows.

Inputs (data/cms/):
    - Readmission Reduction.csv              (FY2016 / Download 2018)
    - HOSPITAL_QUARTERLY_QUALITYMEASURE_RRP_HOSPITAL.csv  (FY2017 / Download 2019)
    - 9n3s-kdb3.csv                          (FY2018 / Download 2020)
    - FY_2021_Hospital_Readmissions_Reduction_Program_Hospital.csv
    - FY_2022_Hospital_Readmissions_Reduction_Program_Hospital.csv
    - FY_2023_Hospital_Readmissions_Reduction_Program_Hospital.csv
    - FY_2024_Hospital_Readmissions_Reduction_Program_Hospital.csv
    - FY_2025_Hospital_Readmissions_Reduction_Program_Hospital.csv

Outputs (data/cms/):
    - cms_hrrp_prepared.csv   — harmonized, deduplicated, feature-ready dataset

Usage:
    python src/cms_loader.py
    # or import:
    from cms_loader import main as load_hrrp
    df = load_hrrp()
"""

import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR     = PROJECT_ROOT / 'data' / 'cms'
RESULTS_DIR  = PROJECT_ROOT / 'results' / 'cms'

# ---------------------------------------------------------------------------
# FILE MAPPING  (download year → raw filename, fiscal-year metadata, era)
# ---------------------------------------------------------------------------

FILE_MAPPING = {
    2018: {
        'filename':     'Readmission Reduction.csv',
        'period_start': '2013-07-01',
        'period_end':   '2016-06-30',
        'fiscal_year':  2016,
        'era':          'Pre-Cures',
        'column_mapping': {
            'Hospital Name':   'Facility Name',
            'Provider Number': 'Facility ID',
        },
    },
    2019: {
        'filename':     'HOSPITAL_QUARTERLY_QUALITYMEASURE_RRP_HOSPITAL.csv',
        'period_start': '2014-07-01',
        'period_end':   '2017-06-30',
        'fiscal_year':  2017,
        'era':          'Pre-Cures',
        'column_mapping': {},
    },
    2020: {
        'filename':     '9n3s-kdb3.csv',
        'period_start': '2015-07-01',
        'period_end':   '2018-06-30',
        'fiscal_year':  2018,
        'era':          'Post-Cures',   # transition year
        'column_mapping': {},
    },
    2021: {
        'filename':     'FY_2021_Hospital_Readmissions_Reduction_Program_Hospital.csv',
        'period_start': '2016-07-01',
        'period_end':   '2019-06-30',
        'fiscal_year':  2019,
        'era':          'Post-Cures',
        'column_mapping': {},
    },
    2022: {
        'filename':     'FY_2022_Hospital_Readmissions_Reduction_Program_Hospital.csv',
        'period_start': '2017-07-01',
        'period_end':   '2019-12-01',
        'fiscal_year':  2020,
        'era':          'COVID-Transition',
        'column_mapping': {},
    },
    2023: {
        'filename':     'FY_2023_Hospital_Readmissions_Reduction_Program_Hospital.csv',
        'period_start': '2018-07-01',
        'period_end':   '2021-06-30',
        'fiscal_year':  2021,
        'era':          'COVID-Recovery',
        'column_mapping': {},
    },
    2024: {
        'filename':     'FY_2024_Hospital_Readmissions_Reduction_Program_Hospital.csv',
        'period_start': '2019-07-01',
        'period_end':   '2022-06-30',
        'fiscal_year':  2022,
        'era':          'COVID-Recovery',
        'column_mapping': {},
    },
    2025: {
        'filename':     'FY_2025_Hospital_Readmissions_Reduction_Program_Hospital.csv',
        'period_start': '2020-07-01',
        'period_end':   '2023-06-30',
        'fiscal_year':  2023,
        'era':          'COVID-Recovery',
        'column_mapping': {},
    },
}

# Canonical column names shared across all vintages
STANDARD_COLUMNS = {
    'Facility Name':              'Facility Name',
    'Facility ID':                'Facility ID',
    'Provider Number':            'Facility ID',   # 2018 alias
    'Hospital Name':              'Facility Name', # 2018 alias
    'State':                      'State',
    'Measure Name':               'Measure Name',
    'Number of Discharges':       'Number of Discharges',
    'Footnote':                   'Footnote',
    'Excess Readmission Ratio':   'Excess Readmission Ratio',
    'Predicted Readmission Rate': 'Predicted Readmission Rate',
    'Expected Readmission Rate':  'Expected Readmission Rate',
    'Number of Readmissions':     'Number of Readmissions',
    'Start Date':                 'Start Date',
    'End Date':                   'End Date',
}


# ============================================================================
# LOAD AND STANDARDIZE A SINGLE VINTAGE
# ============================================================================

def load_single_year(data_year: int, data_dir: Path = None) -> pd.DataFrame:
    """
    Load one CMS HRRP vintage and standardise its column names.

    Args:
        data_year: Download year (2018-2025).
        data_dir:  Directory that contains the raw CSVs
                   (defaults to data/cms/ relative to project root).

    Returns:
        Standardised DataFrame, or None if the file is missing.
    """
    if data_dir is None:
        data_dir = DATA_DIR

    data_dir = Path(data_dir)

    if data_year not in FILE_MAPPING:
        raise ValueError(
            f"Year {data_year} not in FILE_MAPPING. Valid years: 2018-2025"
        )

    info     = FILE_MAPPING[data_year]
    filepath = data_dir / info['filename']

    print(f"\n{'='*60}")
    print(f"Loading {data_year} data")
    print(f"{'='*60}")
    print(f"File:        {info['filename']}")
    print(f"Period:      {info['period_start']} → {info['period_end']}")
    print(f"Fiscal Year: {info['fiscal_year']}  |  Era: {info['era']}")

    if not filepath.exists():
        print(f"  ⚠️  FILE NOT FOUND: {filepath}")
        print(f"      Expected location: {data_dir.resolve()}")
        return None

    try:
        df = pd.read_csv(filepath, encoding='utf-8', low_memory=False)
        print(f"  ✓ Loaded: {len(df):,} rows, {len(df.columns)} columns")
    except Exception as exc:
        print(f"  ✗ Error loading file: {exc}")
        return None

    # Normalise whitespace in column names then apply canonical mapping
    df.columns = df.columns.str.strip()
    rename = {c: STANDARD_COLUMNS[c] for c in df.columns if c in STANDARD_COLUMNS}
    if rename:
        df = df.rename(columns=rename)
        print(f"  ✓ Renamed columns: {rename}")

    # Validate required columns
    required = ['Facility Name', 'Facility ID', 'State', 'Measure Name']
    missing  = [c for c in required if c not in df.columns]
    if missing:
        print(f"  ⚠️  Missing required columns: {missing}")

    # Attach metadata columns
    df['Download_Year'] = data_year
    df['Fiscal_Year']   = info['fiscal_year']
    df['Era']           = info['era']
    df['Period_Start']  = info['period_start']
    df['Period_End']    = info['period_end']

    return df


# ============================================================================
# LOAD ALL VINTAGES AND COMBINE
# ============================================================================

def load_all_years(
    years: list = None,
    data_dir: Path = None,
) -> pd.DataFrame:
    """
    Load and concatenate multiple CMS HRRP vintages.

    Args:
        years:    List of download years to load (default: 2018-2025).
        data_dir: Directory containing raw CSVs.

    Returns:
        Combined DataFrame with all vintages stacked vertically.
    """
    if years is None:
        years = list(range(2018, 2026))
    if data_dir is None:
        data_dir = DATA_DIR

    print("=" * 80)
    print("CMS HRRP MULTI-YEAR DATA LOADER")
    print("=" * 80)
    print(f"\nYears to load: {years}")
    print(f"Data directory: {Path(data_dir).resolve()}")

    all_dfs = []
    load_summary = []

    for year in years:
        df_year = load_single_year(year, data_dir)

        if df_year is not None:
            all_dfs.append(df_year)
            load_summary.append({
                'Year':        year,
                'Rows':        len(df_year),
                'Hospitals':   df_year['Facility ID'].nunique()
                               if 'Facility ID' in df_year.columns else 0,
                'Fiscal_Year': FILE_MAPPING[year]['fiscal_year'],
                'Era':         FILE_MAPPING[year]['era'],
            })
        else:
            load_summary.append({
                'Year':        year,
                'Rows':        0,
                'Hospitals':   0,
                'Fiscal_Year': FILE_MAPPING[year]['fiscal_year'],
                'Era':         'NOT LOADED',
            })

    if not all_dfs:
        raise FileNotFoundError(
            "No CMS data files found!\n"
            f"Expected files in: {Path(data_dir).resolve()}\n"
            f"See data/cms/README.md for download instructions."
        )

    df_combined = pd.concat(all_dfs, ignore_index=True)

    print(f"\n{'='*80}")
    print("LOAD SUMMARY")
    print("=" * 80)
    print(pd.DataFrame(load_summary).to_string(index=False))
    print(f"\n✓ Combined {len(all_dfs)} vintages:")
    print(f"  Total rows:       {len(df_combined):,}")
    print(f"  Unique hospitals: {df_combined['Facility ID'].nunique():,}")
    print(f"  Fiscal years:     {sorted(df_combined['Fiscal_Year'].unique())}")
    print(f"  Eras:             {list(df_combined['Era'].unique())}")

    return df_combined


# ============================================================================
# HANDLE OVERLAPPING 3-YEAR ROLLING WINDOWS
# ============================================================================

def deduplicate_overlapping_periods(df: pd.DataFrame) -> pd.DataFrame:
    """
    Resolve overlapping rolling windows by keeping the most recent
    fiscal-year record for each (hospital, condition) pair.
    """
    print("\n" + "=" * 80)
    print("HANDLING OVERLAPPING PERIODS")
    print("=" * 80)
    print("Strategy: keep the most recent fiscal year per hospital-condition")

    before = len(df)
    df_dedup = (
        df.sort_values('Fiscal_Year')
          .groupby(['Facility ID', 'Measure Name'])
          .tail(1)
          .reset_index(drop=True)
    )
    removed = before - len(df_dedup)

    print(f"\n✓ Before: {before:,} rows  →  After: {len(df_dedup):,} rows")
    print(f"  Removed {removed:,} overlapping records ({removed/before*100:.1f}%)")
    return df_dedup


# ============================================================================
# CLEAN AND PREPARE FOR OT-GSA
# ============================================================================

def prepare_for_analysis(
    df: pd.DataFrame,
    deduplicate: bool = True,
) -> pd.DataFrame:
    """
    Clean raw combined data and derive columns required for OT-GSA:
    Hospital_Group, Predicted_High_Risk, True_High_Risk, Is_FP, Is_FN.
    """
    print("\n" + "=" * 80)
    print("PREPARING DATA FOR ANALYSIS")
    print("=" * 80)

    df = df.copy()

    if deduplicate:
        df = deduplicate_overlapping_periods(df)

    # Standardise numeric columns
    numeric_map = {
        'ERR':             'Excess Readmission Ratio',
        'Predicted_Rate':  'Predicted Readmission Rate',
        'Expected_Rate':   'Expected Readmission Rate',
        'Discharges':      'Number of Discharges',
        'Readmissions':    'Number of Readmissions',
    }
    for new_col, orig_col in numeric_map.items():
        if orig_col in df.columns:
            df[new_col] = pd.to_numeric(df[orig_col], errors='coerce')

    # Drop rows without a valid ERR
    before = len(df)
    df = df.dropna(subset=['ERR'])
    print(f"\n✓ Removed {before - len(df):,} rows with missing ERR")

    # Binary hospital classification (balanced around median ERR)
    err_median = df['ERR'].median()
    df['Hospital_Group'] = df['ERR'].apply(
        lambda x: 'High-Penalty' if x > err_median else 'Low-Penalty'
    )
    print(f"\n✓ Hospital groups (ERR > {err_median:.3f}):")
    print(df['Hospital_Group'].value_counts().to_string())

    # Define prediction / truth labels for OT-GSA
    df['Predicted_High_Risk'] = (df['ERR'] > 1.0).astype(int)

    if 'Expected_Rate' in df.columns:
        exp_med = df['Expected_Rate'].median()
        df['True_High_Risk'] = (df['Expected_Rate'] > exp_med).astype(int)
    else:
        df['True_High_Risk'] = (df['ERR'] > df['ERR'].quantile(0.55)).astype(int)

    df['Is_FP'] = (
        (df['Predicted_High_Risk'] == 1) & (df['True_High_Risk'] == 0)
    ).astype(int)
    df['Is_FN'] = (
        (df['Predicted_High_Risk'] == 0) & (df['True_High_Risk'] == 1)
    ).astype(int)

    print(f"\n✓ Error rates:  FP = {df['Is_FP'].mean()*100:.1f}%  "
          f"|  FN = {df['Is_FN'].mean()*100:.1f}%")

    # Tag clinical condition from Measure Name
    condition_patterns = {
        'AMI': 'AMI', 'HF': 'HF', 'Heart Failure': 'HF',
        'PN': 'Pneumonia', 'Pneumonia': 'Pneumonia',
        'COPD': 'COPD', 'CABG': 'CABG',
        'Hip': 'Hip_Knee', 'Knee': 'Hip_Knee',
    }
    df['Condition'] = None
    for pattern, label in condition_patterns.items():
        mask = df['Measure Name'].str.contains(pattern, case=False, na=False)
        df.loc[mask, 'Condition'] = label

    # Temporal readiness summary
    print("\n" + "=" * 80)
    print("TEMPORAL ANALYSIS READINESS")
    print("=" * 80)
    era_counts = df['Era'].value_counts()
    print(f"\n{era_counts.to_string()}")

    has_pre   = 'Pre-Cures'      in era_counts.index
    has_post  = 'Post-Cures'     in era_counts.index
    has_covid = any(e in era_counts.index
                    for e in ['COVID-Transition', 'COVID-Recovery'])

    if has_pre and has_post:
        print("  ✅ Pre-Cures vs Post-Cures comparison available")
    if has_pre and has_covid:
        print("  ✅ Pre-Cures vs COVID-Recovery comparison available")

    return df


# ============================================================================
# DATA QUALITY REPORT
# ============================================================================

def generate_data_report(
    df: pd.DataFrame,
    output_file: Path = None,
) -> None:
    """Save a 6-panel data-quality figure to results/cms/."""
    if output_file is None:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        output_file = RESULTS_DIR / 'cms_data_report.png'

    print("\n" + "=" * 80)
    print("GENERATING DATA QUALITY REPORT")
    print("=" * 80)

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # --- panel 1: observations by fiscal year ---
    ax = axes[0, 0]
    fy_counts = df['Fiscal_Year'].value_counts().sort_index()
    ax.bar(fy_counts.index, fy_counts.values, alpha=0.7, edgecolor='black')
    ax.axvline(x=2018, color='red', linestyle='--', linewidth=2,
               label='21st Century Cures Act')
    ax.set(xlabel='Fiscal Year', ylabel='Observations',
           title='Temporal Coverage by Fiscal Year')
    ax.legend(); ax.grid(True, alpha=0.3, axis='y')

    # --- panel 2: era distribution ---
    ax = axes[0, 1]
    era_counts = df['Era'].value_counts()
    colours = {'Pre-Cures': '#2ca02c', 'Post-Cures': '#ff7f0e',
               'COVID-Transition': '#d62728', 'COVID-Recovery': '#9467bd'}
    bar_col  = [colours.get(e, 'gray') for e in era_counts.index]
    ax.bar(range(len(era_counts)), era_counts.values, color=bar_col, alpha=0.7)
    ax.set_xticks(range(len(era_counts)))
    ax.set_xticklabels(era_counts.index, rotation=45, ha='right')
    ax.set(ylabel='Observations', title='Distribution Across Policy Eras')
    ax.grid(True, alpha=0.3, axis='y')

    # --- panel 3: ERR distribution over time ---
    ax = axes[0, 2]
    fys    = sorted(df['Fiscal_Year'].dropna().unique())
    bp_data = [df[df['Fiscal_Year'] == fy]['ERR'].dropna() for fy in fys]
    bp = ax.boxplot(bp_data, labels=fys, patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
    ax.axhline(y=1.0, color='red', linestyle='--', linewidth=2, label='ERR = 1.0')
    ax.set(xlabel='Fiscal Year', ylabel='Excess Readmission Ratio',
           title='ERR Distribution Over Time')
    ax.legend(); ax.grid(True, alpha=0.3, axis='y')

    # --- panel 4: hospital groups ---
    ax = axes[1, 0]
    grp_counts = df['Hospital_Group'].value_counts()
    ax.pie(grp_counts.values, labels=grp_counts.index,
           autopct='%1.1f%%', colors=['#d62728', '#2ca02c'], startangle=90)
    ax.set_title('Hospital Group Distribution')

    # --- panel 5: conditions ---
    ax = axes[1, 1]
    if df['Condition'].notna().any():
        cond = df['Condition'].value_counts()
        ax.barh(range(len(cond)), cond.values, alpha=0.7)
        ax.set_yticks(range(len(cond))); ax.set_yticklabels(cond.index)
        ax.set(xlabel='Observations', title='Readmission Conditions')
        ax.grid(True, alpha=0.3, axis='x')

    # --- panel 6: unique hospitals over time ---
    ax = axes[1, 2]
    hosp_fy = df.groupby('Fiscal_Year')['Facility ID'].nunique().sort_index()
    ax.plot(hosp_fy.index, hosp_fy.values, marker='o', linewidth=2,
            markersize=8, color='steelblue')
    ax.set(xlabel='Fiscal Year', ylabel='Unique Hospitals',
           title='Hospital Coverage Over Time')
    ax.grid(True, alpha=0.3)

    plt.suptitle('CMS HRRP Multi-Year Data Quality Report',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n✓ Saved report: {output_file}")


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main(
    data_dir: Path = None,
    years: list = None,
    deduplicate: bool = True,
    save: bool = True,
) -> pd.DataFrame:
    """
    Full data-preparation pipeline: load → harmonise → deduplicate → derive labels.

    Args:
        data_dir:    Directory containing raw CSVs (default: data/cms/).
        years:       Download years to load (default: 2018-2025).
        deduplicate: Remove overlapping rolling-window records (default: True).
        save:        Write prepared CSV to data/cms/ (default: True).

    Returns:
        Prepared DataFrame ready for cms_workflow.py / cms_analysis.py.
    """
    if data_dir is None:
        data_dir = DATA_DIR

    df_combined = load_all_years(years, data_dir)
    df_prepared = prepare_for_analysis(df_combined, deduplicate=deduplicate)
    generate_data_report(df_prepared)

    if save:
        out_path = Path(data_dir) / 'cms_hrrp_prepared.csv'
        df_prepared.to_csv(out_path, index=False)
        print(f"\n✓ Saved prepared data: {out_path}")
        print(f"  Rows:        {len(df_prepared):,}")
        print(f"  Hospitals:   {df_prepared['Facility ID'].nunique():,}")
        print(f"  Fiscal years: {sorted(df_prepared['Fiscal_Year'].unique())}")
        print(f"  Eras:         {list(df_prepared['Era'].unique())}")

    return df_prepared


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    df = main()
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    print(f"Total observations: {len(df):,}")
    print(f"Unique hospitals:   {df['Facility ID'].nunique():,}")
    print(f"Fiscal years:       FY{df['Fiscal_Year'].min()} – FY{df['Fiscal_Year'].max()}")
    print(f"\nEra breakdown:\n{df['Era'].value_counts().to_string()}")
    print(f"\nERR — mean: {df['ERR'].mean():.3f}  "
          f"median: {df['ERR'].median():.3f}  "
          f"% > 1.0: {(df['ERR'] > 1.0).mean()*100:.1f}%")
