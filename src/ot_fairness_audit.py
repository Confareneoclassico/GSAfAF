import numpy as np
import pandas as pd
from pathlib import Path

class MinMaxScaler:
    def fit(self, X):
        self.min_ = np.min(X, axis=0)
        self.scale_ = np.max(X, axis=0) - self.min_
        self.scale_[self.scale_ == 0] = 1 # Avoid division by zero
        return self

    def transform(self, X):
        return (X - self.min_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

def r_quantile_type7(x, probs):
    x = np.sort(np.asarray(x))
    n = len(x)
    q = np.zeros_like(probs)
    for i, p in enumerate(probs):
        if p <= 0:
            q[i] = x[0]
        elif p >= 1:
            q[i] = x[-1]
        else:
            h = (n - 1) * p + 1
            hf = int(np.floor(h))
            hc = int(np.ceil(h))
            x_f = x[hf - 1]
            x_c = x[hc - 1]
            q[i] = x_f + (h - hf) * (x_c - x_f)
    return q

def build_partition_r_exact(X, M):
    X = np.asarray(X)
    n, k = X.shape
    partitions = np.zeros((n, k), dtype=int)
    for j in range(k):
        col = X[:, j]
        probs = np.linspace(0, 1, M + 1)
        cuts = np.unique(r_quantile_type7(col, probs))
        bins = np.zeros(n, dtype=int)
        for i in range(1, len(cuts)):
            if i == 1:
                mask = (col >= cuts[i-1]) & (col <= cuts[i])
            else:
                mask = (col > cuts[i-1]) & (col <= cuts[i])
            bins[mask] = i
        partitions[:, j] = bins
    return partitions

def optimal_transport_1d(y_sort, yc, p=2):
    N = len(y_sort)
    Nc = len(yc)
    map_idx = np.floor(np.linspace(1 / Nc, 1, N) * Nc + 0.5).astype(int) - 1
    # Clamp indices to be within bounds [0, Nc-1]
    map_idx = np.clip(map_idx, 0, Nc - 1)
    yc_expanded = yc[map_idx]
    return np.mean(np.abs(y_sort - yc_expanded) ** p)

def ot_indices_1d_python(X, y, M=25, p=2):
    X = np.asarray(X)
    y = np.asarray(y)
    if y.ndim == 1:
        y = y.reshape(-1, 1)  # shape (N, 1)
    
    n_outputs = y.shape[1]
    results = []

    for output_idx in range(n_outputs):
        y_col = y[:, output_idx]
        mask = ~np.isnan(y_col)
        X_masked = X[mask, :]
        y_masked = y_col[mask]

        N, K = X_masked.shape
        partitions = build_partition_r_exact(X_masked, M)
        y_sort = np.sort(y_masked)
        V = 2 * np.var(y_masked, ddof=1)

        W = np.zeros(K)
        IS = []
        
        # Check for zero variance
        if V == 0:
            print(f"Warning: Variance for output {output_idx} is zero. OT indices will be 0.")
            W = np.zeros(K)
        else:
            for k in range(K):
                part_k = partitions[:, k]
                Mk = np.max(part_k)
                Wk = np.zeros(Mk)
                n = np.zeros(Mk)
                for m in range(1, Mk + 1):
                    idx = np.where(part_k == m)[0]
                    yc = np.sort(y_masked[idx])
                    n[m - 1] = len(idx)
                    Wk[m - 1] = optimal_transport_1d(y_sort, yc, p) if len(idx) > 0 else 0.0
                W[k] = np.sum(Wk * n) / (V * N)
                IS.append(Wk / V)

        results.append({
            "output_idx": output_idx,
            "indices": W,
            "IS": IS,
            "partitions": partitions,
            "V": V,
            "method": "python-1d-L2-faithful"
        })

    return results[0] if n_outputs == 1 else results

# --- COMPAS Data Processing and OT-SA Application ---

def run_compas_ot_audit(M=25, p=2):
    # Load the dataset
    df = pd.read_csv('compas_recidivism_data.csv')

    # --- Data Cleaning and Filtering (as per ProPublica's Methodology) ---
    df = df[df['c_charge_degree'].isin(['F', 'M'])]
    df = df[df['type_of_assessment'] == 'Risk of Recidivism']
    df = df[df['days_b_screening_arrest'].between(-30, 30)]
    df = df[df['race'].isin(['African-American', 'Caucasian'])]
    df = df[~df['decile_score'].isna()]

    # Define the predicted risk (High/Low)
    df['is_high_risk'] = df['decile_score'].apply(lambda x: 1 if x >= 5 else 0)

    # --- Feature Selection (Input Matrix X) ---
    # Select non-demographic, non-outcome features that are inputs to the COMPAS score
    # We will use the most common features used in re-implementations of COMPAS
    feature_cols = [
        'age', 
        'priors_count', 
        'juv_fel_count', 
        'juv_misd_count', 
        'juv_other_count',
        'c_days_from_compas' # Days between COMPAS assessment and charge date
    ]
    
    # Create the input matrix X
    X_raw = df[feature_cols].copy()
    
    # Scale X to [0, 1] for robust partitioning, as OT-SA is based on quantiles
    scaler = MinMaxScaler()
    X = scaler.fit_transform(X_raw)
    
    # --- Fairness Metric Calculation (Output Matrix Y) ---
    # We will calculate the *individual* contribution to the error rate.
    # The model output Y is the error itself, which is 1 if the prediction is wrong, 0 otherwise.
    
    # 1. False Positive (FP) / Type I Error: Predicted High (1) but Actual Low (0)
    df['is_fp'] = ((df['is_high_risk'] == 1) & (df['two_year_recid'] == 0)).astype(int)
    
    # 2. False Negative (FN) / Type II Error: Predicted Low (0) but Actual High (1)
    df['is_fn'] = ((df['is_high_risk'] == 0) & (df['two_year_recid'] == 1)).astype(int)
    
    # We will run the OT-SA on the *error* for each group, as the error is the quantity of interest.
    
    results = []
    
    for group in ['African-American', 'Caucasian']:
        group_df = df[df['race'] == group].copy()
        
        # Y1: Individual False Positive Error (relevant for African-American bias)
        # We only care about the error among non-recidivists (Actual Negative)
        # Get the positional indices of the current group within the full filtered DataFrame df
        group_indices = df[df['race'] == group].index
        
        # Y1: Individual False Positive Error (relevant for African-American bias)
        # We only care about the error among non-recidivists (Actual Negative)
        df_fp = group_df[group_df['two_year_recid'] == 0].copy()
        
        # Get the positional indices of df_fp within the full filtered DataFrame df
        # This is the correct way to slice the NumPy array X
        fp_mask = (df['race'] == group) & (df['two_year_recid'] == 0)
        X_fp = X[fp_mask.values]
        Y_fp = df_fp['is_fp'].values.reshape(-1, 1)
        
        # Y2: Individual False Negative Error (relevant for Caucasian bias)
        # We only care about the error among recidivists (Actual Positive)
        df_fn = group_df[group_df['two_year_recid'] == 1].copy()
        
        # Get the positional indices of df_fn within the full filtered DataFrame df
        fn_mask = (df['race'] == group) & (df['two_year_recid'] == 1)
        X_fn = X[fn_mask.values]
        Y_fn = df_fn['is_fn'].values.reshape(-1, 1)
        
        # Run OT-SA for FPR (False Positive Rate)
        if len(Y_fp) > 0:
            res_fp = ot_indices_1d_python(X_fp, Y_fp, M=M, p=p)
            results.append({
                'Group': group,
                'Error_Type': 'FPR (False Positive Rate)',
                'Input_Features': feature_cols,
                'OT_Indices': res_fp['indices']
            })
        
        # Run OT-SA for FNR (False Negative Rate)
        if len(Y_fn) > 0:
            res_fn = ot_indices_1d_python(X_fn, Y_fn, M=M, p=p)
            results.append({
                'Group': group,
                'Error_Type': 'FNR (False Negative Rate)',
                'Input_Features': feature_cols,
                'OT_Indices': res_fn['indices']
            })

    # --- Save Results ---
    output_data = []
    for res in results:
        for i, feature in enumerate(res['Input_Features']):
            output_data.append({
                'Group': res['Group'],
                'Error_Type': res['Error_Type'],
                'Feature': feature,
                'OT_Index': res['OT_Indices'][i]
            })
            
    results_df = pd.DataFrame(output_data)
    results_df.to_csv('ot_fairness_audit_results.csv', index=False)
    
    # Print results to console for immediate review
    print("\n--- OT-SA Fairness Audit Results ---")
    print(results_df.to_markdown(index=False, floatfmt=".4f"))
    print("\nResults saved to ot_fairness_audit_results.csv")
    
    # Save a markdown summary
    with open('ot_fairness_audit_summary.md', 'w') as f:
        f.write("# Optimal Transport Sensitivity Audit of COMPAS Fairness\n\n")
        f.write("## Methodology\n")
        f.write(f"The analysis uses the user's custom Optimal Transport-based Sensitivity Indices (OT-SA) with M={M} partitions and p={p}.\n")
        f.write("The OT-SA is applied to the *individual error* (False Positive or False Negative) within the relevant sub-populations (Actual Non-Recidivists for FPR, Actual Recidivists for FNR).\n\n")
        f.write("## Input Features (X)\n")
        f.write(f"The sensitivity of the error rates is measured against the following features:\n")
        f.write(f"- {', '.join(feature_cols)}\n\n")
        f.write("## OT-SA Results (Sensitivity of Error Rates)\n")
        f.write("The OT Index indicates the proportion of the error's variance explained by each input feature.\n\n")
        f.write(results_df.to_markdown(index=False, floatfmt=".4f"))
        f.write("\n\n")
        f.write("This table quantifies which input features are the primary drivers of the observed fairness disparities (FPR and FNR) for each racial group.")

if __name__ == "__main__":
    run_compas_ot_audit(M=25, p=2)
