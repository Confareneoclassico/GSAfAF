"""
CMS HRRP Data Preparation Pipeline
====================================

Single entry point for every data-preparation step that must run before
the CMS analysis and robustness scripts.

Stages:
    A  Hospital General Information (HGI): load yearly files, keep the
       most recent record per hospital, engineer structural / quality /
       proxy features.
    B  HRRP readmissions: load and harmonise the 8 raw CMS vintages, 
       derive penalty groups and error indicators.
    C  Merge HRRP + HGI on the (string-normalised) facility identifier,
       engineer Volume_Log / Discharges_Suppressed / Prior_ERR, drop the
       ~64 rows with failed HGI matches, and save the final analysis
       dataset.

Inputs (data/cms/):
    2018_HGI.csv .. 2025_HGI.csv           (see data/cms/README.md)
    Readmission Reduction.csv, HOSPITAL_QUARTERLY_..., 9n3s-kdb3.csv,
    FY_2021_..csv .. FY_2025_..csv

Outputs:
    data/cms/Hospital_General_Information_Combined.csv   (stage A)
    data/cms/cms_hrrp_prepared.csv                       (stage B)
    results/cms/cms_data_report.png                      (stage B QA figure)
    results/cms/cms_hrrp_final_prepared.csv              (stage C — the
        dataset every downstream CMS script consumes)

Usage:
    python src/cms_prepare.py
"""

import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR     = PROJECT_ROOT / 'data' / 'cms'
RESULTS_DIR  = PROJECT_ROOT / 'results' / 'cms'
sys.path.insert(0, str(PROJECT_ROOT / 'src'))


# ============================================================================
# STAGE A — HOSPITAL GENERAL INFORMATION (HGI)
# ============================================================================

def load_single_hgi(year: int, data_dir=None) -> pd.DataFrame:
    """
    Load a single year's Hospital General Information
    
    Args:
        year: Year (2018-2025)
        data_dir: Directory containing files
    
    Returns:
        DataFrame with standardized columns
    """
    
    if data_dir is None:
        data_dir = DATA_DIR
    filename = f"{year}_HGI.csv"
    filepath = Path(data_dir) / filename
    
    print(f"\nLoading {year} HGI...")
    
    if not filepath.exists():
        print(f"  ⚠️  File not found: {filepath}")
        return None
    
    try:
        df = pd.read_csv(filepath, encoding='utf-8', low_memory=False)
        print(f"  ✓ Loaded: {len(df):,} hospitals, {len(df.columns)} columns")
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return None
    
    # Add year column
    df['HGI_Year'] = year
    
    # Standardize column names (remove extra spaces, lowercase for key columns)
    df.columns = df.columns.str.strip()
    
    # Key column standardization
    column_mapping = {
        'Provider ID': 'Facility_ID',
        'Facility ID': 'Facility_ID',
        'CCN': 'Facility_ID',
        
        'Hospital Name': 'Facility_Name',
        'Facility Name': 'Facility_Name',
        'Provider Name': 'Facility_Name',
        
        'Address': 'Address',
        'City': 'City',
        'State': 'State',
        'ZIP Code': 'ZIP_Code',
        'Zip Code': 'ZIP_Code',
        'County Name': 'County',
        
        'Phone Number': 'Phone',
        
        'Hospital Type': 'Hospital_Type',
        'Hospital Ownership': 'Hospital_Ownership',
        'Emergency Services': 'Emergency_Services',
        
        'Hospital overall rating': 'Hospital_Overall_Rating',
        'Overall Rating': 'Hospital_Overall_Rating',
        
        'Meets criteria for meaningful use of EHRs': 'Meets_EHR_Criteria',
        'EHR Meaningful Use': 'Meets_EHR_Criteria'
    }
    
    # Rename columns that exist
    for old_col, new_col in column_mapping.items():
        if old_col in df.columns:
            df = df.rename(columns={old_col: new_col})
    
    return df

# ============================================================================
# COMBINE HGI FILES WITH TEMPORAL TRACKING
# ============================================================================

def combine_hgi_files(years: list = None, data_dir=None) -> pd.DataFrame:
    """
    Combine multiple years of HGI data
    
    Strategy: Keep most recent information for each hospital
    (hospitals update their information over time)
    
    Args:
        years: List of years (default: 2018-2025)
        data_dir: Directory containing files
    
    Returns:
        Combined DataFrame with most recent info per hospital
    """
    
    if years is None:
        years = list(range(2018, 2026))
    if data_dir is None:
        data_dir = DATA_DIR
    
    print("="*80)
    print("COMBINING HOSPITAL GENERAL INFORMATION FILES")
    print("="*80)
    
    all_dfs = []
    load_summary = []
    
    for year in years:
        df_year = load_single_hgi(year, data_dir)
        
        if df_year is not None:
            all_dfs.append(df_year)
            
            facility_id_col = 'Facility_ID' if 'Facility_ID' in df_year.columns else 'Provider ID'
            n_hospitals = df_year[facility_id_col].nunique() if facility_id_col in df_year.columns else len(df_year)
            
            load_summary.append({
                'Year': year,
                'Hospitals': n_hospitals,
                'Rows': len(df_year)
            })
    
    if not all_dfs:
        raise FileNotFoundError(
            "No HGI files found!\n"
            "Expected files: 2018_HGI.csv, 2019_HGI.csv, ..., 2025_HGI.csv"
        )
    
    print("\n" + "="*80)
    print("COMBINING DATA")
    print("="*80)
    
    # Combine all years
    df_combined = pd.concat(all_dfs, ignore_index=True)
    
    print(f"\n✓ Combined {len(all_dfs)} files")
    print(f"  Total rows: {len(df_combined):,}")
    
    # Summary table
    print("\n" + "="*80)
    print("LOAD SUMMARY")
    print("="*80)
    summary_df = pd.DataFrame(load_summary)
    print(summary_df.to_string(index=False))
    
    return df_combined

# ============================================================================
# HANDLE TEMPORAL CHANGES IN HOSPITAL CHARACTERISTICS
# ============================================================================

def handle_temporal_changes(df: pd.DataFrame, strategy: str = 'most_recent') -> pd.DataFrame:
    """
    Handle hospitals whose characteristics change over time
    
    Args:
        df: Combined DataFrame
        strategy: How to handle changes
            - 'most_recent': Keep most recent year's data (default)
            - 'most_complete': Keep year with most complete data
            - 'all': Keep all years (for temporal analysis of characteristics)
    
    Returns:
        DataFrame with one row per hospital (or all rows if strategy='all')
    """
    
    print("\n" + "="*80)
    print("HANDLING TEMPORAL CHANGES")
    print("="*80)
    
    if 'Facility_ID' not in df.columns:
        print("  ⚠️  Warning: No Facility_ID column found")
        return df
    
    before_rows = len(df)
    unique_hospitals = df['Facility_ID'].nunique()
    
    print(f"\nBefore deduplication:")
    print(f"  Total rows: {before_rows:,}")
    print(f"  Unique hospitals: {unique_hospitals:,}")
    print(f"  Average rows per hospital: {before_rows/unique_hospitals:.1f}")
    
    if strategy == 'most_recent':
        print("\n✓ Strategy: Keep most recent year for each hospital")
        
        # Sort by year descending, keep first (most recent)
        df_dedup = df.sort_values('HGI_Year', ascending=False).groupby('Facility_ID').first().reset_index()
        
    elif strategy == 'most_complete':
        print("\n✓ Strategy: Keep year with most complete data for each hospital")
        
        # Count non-null values per row
        df['completeness'] = df.notna().sum(axis=1)
        
        # Keep row with highest completeness per hospital
        df_dedup = df.sort_values('completeness', ascending=False).groupby('Facility_ID').first().reset_index()
        df_dedup = df_dedup.drop('completeness', axis=1)
        
    elif strategy == 'all':
        print("\n✓ Strategy: Keep all years (for temporal characteristic analysis)")
        df_dedup = df
        
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    
    after_rows = len(df_dedup)
    
    print(f"\nAfter processing:")
    print(f"  Total rows: {after_rows:,}")
    print(f"  Unique hospitals: {df_dedup['Facility_ID'].nunique():,}")
    print(f"  Removed: {before_rows - after_rows:,} duplicate entries")
    
    return df_dedup

# ============================================================================
# EXTRACT KEY FEATURES FOR OT-GSA
# ============================================================================

def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract and engineer features for OT-GSA analysis
    
    Features we need:
    - STABLE: Hospital type, ownership
    - MODERATE: Quality rating, size
    - VOLATILE: N/A in HGI (these come from HRRP data)
    - PROXY: Geographic location as proxy for socioeconomic context
    """
    
    print("\n" + "="*80)
    print("EXTRACTING FEATURES FOR OT-GSA")
    print("="*80)
    
    df = df.copy()
    
    # ========================================================================
    # 1. STABLE FEATURES
    # ========================================================================
    
    print("\n1. STABLE FEATURES (Hospital Infrastructure)")
    print("-" * 40)
    
    # Hospital Type
    if 'Hospital_Type' in df.columns:
        type_map = {
            'Acute Care Hospitals': 0,
            'Critical Access Hospitals': 1,
            'Childrens': 2,
            "Children's": 2
        }
        df['Hospital_Type_Numeric'] = df['Hospital_Type'].map(type_map)
        df['Hospital_Type_Numeric'] = df['Hospital_Type_Numeric'].fillna(0)
        
        print(f"  ✓ Hospital Type:")
        print(df['Hospital_Type'].value_counts())
    
    # Hospital Ownership
    if 'Hospital_Ownership' in df.columns:
        owner_map = {
            'Government - Federal': 0,
            'Government - Local': 1,
            'Government - State': 2,
            'Proprietary': 3,
            'Voluntary non-profit - Private': 4,
            'Voluntary non-profit - Church': 5,
            'Voluntary non-profit - Other': 6,
            'Physician': 7,
            'Tribal': 8
        }
        df['Ownership_Numeric'] = df['Hospital_Ownership'].map(owner_map)
        df['Ownership_Numeric'] = df['Ownership_Numeric'].fillna(4)  # Default to nonprofit
        
        print(f"\n  ✓ Hospital Ownership:")
        print(df['Hospital_Ownership'].value_counts().head())
    
    # Emergency Services
    if 'Emergency_Services' in df.columns:
        df['Has_Emergency'] = (df['Emergency_Services'] == 'Yes').astype(int)
        print(f"\n  ✓ Emergency Services: {df['Has_Emergency'].sum():,} hospitals")
    
    # ========================================================================
    # 2. MODERATE FEATURES
    # ========================================================================
    
    print("\n2. MODERATE FEATURES (Quality/Complexity)")
    print("-" * 40)
    
    # Hospital Overall Rating (1-5 stars)
    if 'Hospital_Overall_Rating' in df.columns:
        df['Quality_Rating'] = pd.to_numeric(df['Hospital_Overall_Rating'], errors='coerce')
        
        # Fill missing with median
        median_rating = df['Quality_Rating'].median()
        df['Quality_Rating'] = df['Quality_Rating'].fillna(median_rating)
        
        print(f"  ✓ Quality Rating (1-5 stars):")
        print(f"    Mean: {df['Quality_Rating'].mean():.2f}")
        print(f"    Missing: {df['Hospital_Overall_Rating'].isna().sum():,}")
    
    # EHR Meaningful Use (proxy for tech sophistication)
    if 'Meets_EHR_Criteria' in df.columns:
        df['Uses_EHR'] = (df['Meets_EHR_Criteria'] == 'Y').astype(int)
        print(f"\n  ✓ Meaningful Use EHR: {df['Uses_EHR'].sum():,} hospitals")
    
    # ========================================================================
    # 3. PROXY FEATURES (Geographic = Socioeconomic Context)
    # ========================================================================
    
    print("\n3. PROXY FEATURES (Geographic/Socioeconomic)")
    print("-" * 40)
    
    # State-level grouping
    if 'State' in df.columns:
        # High-poverty states (proxy for safety-net burden)
        high_poverty_states = ['MS', 'LA', 'NM', 'AR', 'KY', 'WV', 'AL', 'OK', 
                              'SC', 'TN', 'NC', 'GA']
        df['High_Poverty_State'] = df['State'].isin(high_poverty_states).astype(int)
        
        # Medicaid expansion states (affects dual-eligible proportion)
        expansion_states = ['CA', 'NY', 'MA', 'CT', 'NJ', 'WA', 'OR', 'CO', 'NV',
                           'MD', 'DE', 'RI', 'VT', 'NH', 'MI', 'OH', 'IL', 'MN',
                           'IA', 'PA', 'AZ', 'NM', 'AK', 'HI', 'DC', 'MT', 'VA', 'IN', 'LA']
        df['Medicaid_Expansion_State'] = df['State'].isin(expansion_states).astype(int)
        
        # Regional grouping
        region_map = {
            # Northeast (affluent, high quality)
            'MA': 1, 'CT': 1, 'NY': 1, 'NJ': 1, 'PA': 1, 'RI': 1, 'VT': 1, 
            'NH': 1, 'ME': 1, 'DE': 1, 'MD': 1,
            
            # South (mixed, includes rural poverty)
            'AL': 3, 'MS': 3, 'LA': 3, 'AR': 3, 'KY': 3, 'WV': 3, 'TN': 3,
            'SC': 3, 'NC': 3, 'GA': 3, 'FL': 2, 'TX': 2, 'VA': 2, 'OK': 3,
            
            # Midwest
            'OH': 2, 'MI': 2, 'IN': 2, 'IL': 2, 'WI': 2, 'MN': 2, 'IA': 2,
            'MO': 2, 'KS': 2, 'NE': 2, 'SD': 2, 'ND': 2,
            
            # West
            'CA': 2, 'WA': 2, 'OR': 2, 'CO': 2, 'AZ': 2, 'NV': 2, 'ID': 2,
            'MT': 2, 'WY': 2, 'UT': 2, 'NM': 3, 'AK': 2, 'HI': 2
        }
        df['Region'] = df['State'].map(region_map)
        df['Region'] = df['Region'].fillna(2)  # Default to "mixed"
        
        print(f"  ✓ High-poverty states: {df['High_Poverty_State'].sum():,} hospitals")
        print(f"  ✓ Medicaid expansion states: {df['Medicaid_Expansion_State'].sum():,} hospitals")
        print(f"  ✓ Regional distribution:")
        print(f"    Northeast (1): {(df['Region']==1).sum():,}")
        print(f"    Mixed (2): {(df['Region']==2).sum():,}")
        print(f"    South/Rural (3): {(df['Region']==3).sum():,}")
    
    # ========================================================================
    # 4. FEATURE SUMMARY
    # ========================================================================
    
    feature_cols = []
    
    for col in ['Hospital_Type_Numeric', 'Ownership_Numeric', 'Has_Emergency',
                'Quality_Rating', 'Uses_EHR',
                'High_Poverty_State', 'Medicaid_Expansion_State', 'Region']:
        if col in df.columns:
            feature_cols.append(col)
    
    print("\n" + "="*80)
    print(f"FEATURE EXTRACTION COMPLETE")
    print("="*80)
    print(f"\n✓ Extracted {len(feature_cols)} features:")
    print(f"  {', '.join(feature_cols)}")
    
    # Check missing values
    print(f"\n✓ Missing values:")
    for col in feature_cols:
        missing = df[col].isna().sum()
        if missing > 0:
            print(f"  {col}: {missing:,} ({missing/len(df)*100:.1f}%)")
    
    return df

# ============================================================================
# MAIN WORKFLOW
# ============================================================================


def prepare_hgi(data_dir=None, years=None, strategy='most_recent', save=True):
    """Stage A: load, combine, deduplicate, and feature-engineer HGI data."""
    if data_dir is None:
        data_dir = DATA_DIR
    df_combined  = combine_hgi_files(years, data_dir)

    df_combined['Facility_ID'] = (
        df_combined['Facility_ID'].astype('string').str.strip().str.zfill(6)
    )

    df_processed = handle_temporal_changes(df_combined, strategy)
    df_processed = extract_features(df_processed)

    if not df_processed['Facility_ID'].is_unique:
        dups = df_processed[df_processed['Facility_ID'].duplicated(keep=False)]
        raise RuntimeError(
            f"HGI deduplication left {dups['Facility_ID'].nunique()} hospitals "
            f"with multiple records (e.g. {dups['Facility_ID'].head(3).tolist()}); "
            "the Stage-C merge would fan out. Inspect handle_temporal_changes."
        )
    if save:
        out_path = Path(data_dir) / 'Hospital_General_Information_Combined.csv'
        df_processed.to_csv(out_path, index=False)
        print(f"\n✓ Saved combined HGI: {out_path}")
    return df_processed


# ============================================================================
# STAGE B — HRRP READMISSIONS (8 VINTAGES)
# ============================================================================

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
        'era':          'Post-Cures',   
        'column_mapping': {},
    },
    2023: {
        'filename':     'FY_2023_Hospital_Readmissions_Reduction_Program_Hospital.csv',
        'period_start': '2018-07-01',
        'period_end':   '2021-06-30',
        'fiscal_year':  2021,
        'era':          'Post-Cures',  
        'column_mapping': {},
    },
    2024: {
        'filename':     'FY_2024_Hospital_Readmissions_Reduction_Program_Hospital.csv',
        'period_start': '2019-07-01',
        'period_end':   '2022-06-30',
        'fiscal_year':  2022,
        'era':          'Post-Cures',  
        'column_mapping': {},
    },
    2025: {
        'filename':     'FY_2025_Hospital_Readmissions_Reduction_Program_Hospital.csv',
        'period_start': '2020-07-01',
        'period_end':   '2023-06-30',
        'fiscal_year':  2023,
        'era':          'Post-Cures',  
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

    df_combined['Measure Name'] = (
        df_combined['Measure Name'].astype(str).str.replace('-', '_', regex=False)
    )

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
    fiscal-year record for each (hospital, condition) pair *within each
    policy era*.
    """
    print("\n" + "=" * 80)
    print("HANDLING OVERLAPPING PERIODS")
    print("=" * 80)
    print("Strategy: keep the most recent fiscal year per hospital-condition-era")

    before = len(df)
    df_dedup = (
        df.sort_values('Fiscal_Year')
          .groupby(['Facility ID', 'Measure Name', 'Era'])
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

    has_pre  = 'Pre-Cures'  in era_counts.index
    has_post = 'Post-Cures' in era_counts.index

    if has_pre and has_post:
        print("  ✅ Pre-Cures vs Post-Cures comparison available")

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
    colours = {'Pre-Cures': '#2ca02c', 'Post-Cures': '#ff7f0e'}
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
    bp = ax.boxplot(bp_data, label=fys, patch_artist=True)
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


def prepare_hrrp(data_dir=None, years=None, deduplicate=True, save=True):
    """Stage B: load all vintages, harmonise, deduplicate, derive labels."""
    if data_dir is None:
        data_dir = DATA_DIR
    df_combined = load_all_years(years, data_dir)
    df_prepared = prepare_for_analysis(df_combined, deduplicate=deduplicate)
    generate_data_report(df_prepared)
    if save:
        out_path = Path(data_dir) / 'cms_hrrp_prepared.csv'
        df_prepared.to_csv(out_path, index=False)
        print(f"\n✓ Saved prepared HRRP data: {out_path}")
    return df_prepared


# ============================================================================
# STAGE C — MERGE + FEATURE ENGINEERING
# ============================================================================

def merge_hrrp_hgi(
    df_hrrp: pd.DataFrame,
    df_hgi: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge HRRP data with Hospital General Information data.

    The output is validated to ensure that all variables required by
    downstream CMS analysis scripts are present.
    """

    print("\n" + "=" * 80)
    print("STEP 3: MERGING HRRP + HOSPITAL CHARACTERISTICS")
    print("=" * 80)

    # ------------------------------------------------------------------
    # Validate merge identifiers
    # ------------------------------------------------------------------

    if "Facility ID" not in df_hrrp.columns:
        raise KeyError(
            "The HRRP dataset does not contain 'Facility ID'. "
            f"Available columns are:\n{df_hrrp.columns.tolist()}"
        )

    if "Facility_ID" not in df_hgi.columns:
        raise KeyError(
            "The HGI dataset does not contain 'Facility_ID'. "
            f"Available columns are:\n{df_hgi.columns.tolist()}"
        )

    # Ensure that both identifiers have the same type and formatting.
    #
    # CMS facility identifiers are codes rather than numerical quantities.
    # String conversion prevents merge failures caused by one dataset
    # reading them as integers and the other as strings.

    df_hrrp = df_hrrp.copy()
    df_hgi = df_hgi.copy()

    df_hrrp["Facility ID"] = (
        df_hrrp["Facility ID"]
        .astype("string")
        .str.strip()
        .str.zfill(6)
    )

    df_hgi["Facility_ID"] = (
        df_hgi["Facility_ID"]
        .astype("string")
        .str.strip()
        .str.zfill(6)
    )

    print("\nBefore merge:")
    print(
        f"  HRRP: {len(df_hrrp):,} rows, "
        f"{df_hrrp['Facility ID'].nunique():,} unique hospitals"
    )
    print(
        f"  HGI:  {len(df_hgi):,} rows, "
        f"{df_hgi['Facility_ID'].nunique():,} unique hospitals"
    )

    # ------------------------------------------------------------------
    # Merge
    # ------------------------------------------------------------------

    if not df_hgi["Facility_ID"].is_unique:
        raise RuntimeError(
            "HGI has duplicate Facility_ID values after normalisation -- "
            "the merge would duplicate HRRP rows. Re-run Stage A."
        )

    df_merged = df_hrrp.merge(
        df_hgi,
        left_on="Facility ID",
        right_on="Facility_ID",
        how="left",
        suffixes=("", "_hgi"),
        indicator="_HGI_Merge_Status",
    )

    if len(df_merged) != len(df_hrrp):
        raise RuntimeError(
            f"Merge fan-out detected: {len(df_hrrp):,} HRRP rows became "
            f"{len(df_merged):,} merged rows (x{len(df_merged)/len(df_hrrp):.2f})."
        )

    n_matched = (df_merged["_HGI_Merge_Status"] == "both").sum()
    n_unmatched = (
        df_merged["_HGI_Merge_Status"] == "left_only"
    ).sum()

    match_rate = n_matched / len(df_merged) * 100

    print("\nAfter merge:")
    print(f"  Total rows:         {len(df_merged):,}")
    print(
        f"  Successful matches: {n_matched:,} "
        f"({match_rate:.1f}%)"
    )
    print(f"  Unmatched records:  {n_unmatched:,}")

    # ------------------------------------------------------------------
    # Validate the complete downstream schema
    # ------------------------------------------------------------------

    required_hgi_columns = {
        "Hospital_Type_Numeric",
        "Ownership_Numeric",
        "Quality_Rating",
        "Uses_EHR",
        "Has_Emergency",
        "High_Poverty_State",
        "Medicaid_Expansion_State",
        "Region",
    }

    missing_columns = (
        required_hgi_columns - set(df_merged.columns)
    )

    if missing_columns:
        raise ValueError(
            "\nThe HGI merge completed, but the resulting dataset "
            "does not contain all variables required by the downstream "
            "CMS analysis.\n\n"
            f"Missing columns: {sorted(missing_columns)}\n\n"
            "This usually means that Stage A (prepare_hgi) did not create "
            "the required engineered variables. Check that "
            "extract_features_flag=True is implemented correctly and "
            "that the HGI feature-extraction code produces all eight "
            "variables."
        )

    print("\n✓ All required HGI-derived columns are present.")

    print("\nFeature availability after merge:")

    for col in sorted(required_hgi_columns):
        n_available = df_merged[col].notna().sum()
        pct_available = n_available / len(df_merged) * 100

        print(
            f"  {col:<28} "
            f"{n_available:>8,} "
            f"({pct_available:5.1f}%)"
        )

    # ------------------------------------------------------------------
    # Hospital group diagnostics
    # ------------------------------------------------------------------

    print("\n" + "=" * 80)
    print("DIAGNOSTIC: HOSPITAL GROUP DISTRIBUTION")
    print("=" * 80)

    if "Hospital_Group" not in df_merged.columns:
        raise ValueError(
            "Hospital_Group is missing after the HRRP–HGI merge. "
            "Check Stage B (prepare_hrrp)."
        )

    print(
        "\nOverall distribution:\n"
        f"{df_merged['Hospital_Group'].value_counts().to_string()}"
    )

    if "Era" in df_merged.columns:

        distribution = (
            df_merged
            .groupby(
                ["Era", "Hospital_Group"],
                observed=True,
            )
            .size()
            .unstack(fill_value=0)
        )

        print(
            "\nDistribution by era:\n"
            f"{distribution.to_string()}"
        )

        print("\nSample size check:")

        for era in df_merged["Era"].dropna().unique():

            era_data = df_merged[
                df_merged["Era"] == era
            ]

            for group in [
                "High-Penalty",
                "Low-Penalty",
            ]:

                n = (
                    era_data["Hospital_Group"] == group
                ).sum()

                status = "✓" if n >= 30 else "⚠️"

                print(
                    f"  {status} {era} — "
                    f"{group}: n={n}"
                )

    # Remove the temporary merge indicator before saving.
    df_merged = df_merged.drop(
        columns="_HGI_Merge_Status"
    )

    return df_merged




def engineer_features(df: pd.DataFrame) -> tuple:
    """Build the feature matrix and metadata dictionary."""

    print("\n" + "=" * 80)
    print("STEP 4: PREPARING FEATURES FOR OT-GSA")
    print("=" * 80)

    df = df.copy()
    
    required_feature_columns = {
        "Hospital_Type_Numeric",
        "Ownership_Numeric",
        "Has_Emergency",
        "Quality_Rating",
        "Uses_EHR",
        "High_Poverty_State",
        "Medicaid_Expansion_State",
        "Region",
        "Discharges",
        "ERR",
    }

    missing_feature_columns = (
        required_feature_columns - set(df.columns)
    )

    if missing_feature_columns:
        raise ValueError(
            "The feature-preparation dataset is incomplete.\n"
            f"Missing columns: {sorted(missing_feature_columns)}"
        )
        
    stable_features = [
        "Hospital_Type_Numeric",
        "Ownership_Numeric",
        "Has_Emergency",
    ]

    moderate_features = [
        "Quality_Rating",
        "Uses_EHR",
    ]

    proxy_features = [
        "High_Poverty_State",
        "Medicaid_Expansion_State",
        "Region",
    ]

    df["Volume_Log"] = np.log1p(
        pd.to_numeric(
            df["Discharges"],
            errors="coerce",
        )
    )

    # CMS applies small-cell suppression to discharge/volume counts for
    # hospital-condition combinations with too few patients, to protect
    # patient privacy. Missingness in `Discharges` is therefore NOT random:
    # it is concentrated in low-volume conditions (e.g. 61% missing for
    # Hip/Knee, 48% for CABG, vs 9-12% for HF/Pneumonia) and differs
    # between High-Penalty (19.0%) and Low-Penalty (31.6%) hospitals. A
    # hospital's Discharges value being missing is itself evidence that its
    # true volume is likely small. Median-filling Volume_Log alone would
    # silently assign these hospitals a "typical" (i.e. not small) volume,
    # attenuating exactly the signal ("this hospital has unusually few
    # patients") the missingness encodes. We still median-fill Volume_Log
    # (OT-GSA needs a numeric value), but also add an explicit suppression
    # indicator so that signal is preserved as its own feature rather than
    # only smoothed away — standard practice in health-services research
    # for CMS-suppressed cells.
    df["Discharges_Suppressed"] = df["Volume_Log"].isna().astype(int)

    moderate_features.append("Volume_Log")
    moderate_features.append("Discharges_Suppressed")

    df_sorted = df.sort_values(
        ["Facility ID", "Measure Name", "Fiscal_Year"]
    )

    df["Prior_ERR"] = (
        df_sorted
        .groupby(
            ["Facility ID", "Measure Name"],
            observed=True,
        )["ERR"]
        .shift(1)
    )

    df["Prior_ERR"] = (
        df["Prior_ERR"]
        .fillna(df["ERR"].median())
    )

    volatile_features = [
        "Prior_ERR",
    ]

    all_feature_cols = (
        stable_features
        + moderate_features
        + volatile_features
        + proxy_features
    )

    print(f"\n✓ Feature categories:")
    print(f"  STABLE   ({len(stable_features)}):   {stable_features}")
    print(f"  MODERATE ({len(moderate_features)}): {moderate_features}")
    print(f"  VOLATILE ({len(volatile_features)}): {volatile_features}")
    print(f"  PROXY    ({len(proxy_features)}):    {proxy_features}")
    print(f"\n  Total for OT-GSA: {len(all_feature_cols)}")

    # HGI merge failures (a hospital's Facility ID with no match in the HGI
    # file) leave all eight HGI-derived columns simultaneously NaN for the
    # same ~64 rows (0.1% of the dataset). Unlike Volume_Log, these are
    # categorical/ordinal codes (e.g. Region, Hospital_Type_Numeric) for
    # which median-imputation has no principled interpretation -- the
    # "median" of a category code is not a meaningful placeholder value.
    # At 0.1% of rows, dropping them costs essentially nothing statistically
    # and is more defensible than fabricating hospital characteristics for
    # hospitals we have no HGI record for.
    hgi_derived_cols = stable_features + proxy_features + ["Quality_Rating", "Uses_EHR"]
    n_before = len(df)
    df = df.dropna(subset=hgi_derived_cols)
    n_dropped = n_before - len(df)
    if n_dropped > 0:
        print(f"  Dropped {n_dropped:,} rows with missing HGI-derived features "
              f"(failed HGI merge match)")

    # Volume_Log is the only remaining feature needing numeric imputation
    # (Discharges_Suppressed, added above, preserves the missingness signal
    # itself rather than relying on the median fill alone to be sufficient).
    n_missing_volume = df["Volume_Log"].isna().sum()
    if n_missing_volume > 0:
        df["Volume_Log"] = df["Volume_Log"].fillna(df["Volume_Log"].median())
        print(f"  Filled {n_missing_volume:,} missing values in Volume_Log (median)")

    feature_metadata = {
        'stable':   stable_features,
        'moderate': moderate_features,
        'volatile': volatile_features,
        'proxy':    proxy_features,
    }
    return df, all_feature_cols, feature_metadata



# ============================================================================
# ORCHESTRATION
# ============================================================================

def main(data_dir=None):
    """Run stages A-C and save results/cms/cms_hrrp_final_prepared.csv.

    Returns (df_final, feature_cols, feature_metadata)."""
    if data_dir is None:
        data_dir = DATA_DIR

    print("=" * 80)
    print("CMS HRRP DATA PREPARATION (stages A-C)")
    print("=" * 80)

    df_hrrp = prepare_hrrp(data_dir)
    df_hgi  = prepare_hgi(data_dir)
    df_merged = merge_hrrp_hgi(df_hrrp, df_hgi)
    if 'Hospital_Group' not in df_merged.columns:
        raise RuntimeError("Hospital_Group missing after merge — check Stage B.")
    df_final, feature_cols, feature_metadata = engineer_features(df_merged)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prepared_path = RESULTS_DIR / 'cms_hrrp_final_prepared.csv'
    df_final.to_csv(prepared_path, index=False)
    print(f"\n✓ Saved final prepared dataset: {prepared_path}")
    print(f"  Rows: {len(df_final):,}  |  Features: {len(feature_cols)}")
    return df_final, feature_cols, feature_metadata


if __name__ == "__main__":
    main()
