"""
Core OT-GSA estimator
=====================
Optimal-transport global sensitivity indices for a scalar output
(here: an individual-level error indicator) against each input feature.
Pure estimation library: no I/O, no dataset-specific code. Imported by
every analysis and robustness script in this repository.
"""
import numpy as np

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
    """
    Partition each column of X into up to M bins.

    For features with more than M unique values, this uses the original
    quantile-based scheme (R quantile type 7 cut points).

    For features with M or fewer unique values (in particular binary/
    low-cardinality categorical features), this instead assigns one
    partition per unique value.

    Why: for any feature with <=2 unique values, `np.unique(quantile(...))`
    can only ever return those 2 values as cut points regardless of the
    split proportion (a 99.6/0.4 skew and a 51/49 near-even split both
    reduce to cuts=[min, max]). The single resulting interval, evaluated
    with inclusive bounds on both ends, then captures literally every
    observation — majority and minority class alike — in one degenerate
    bin. That forces OT-Index to exactly 0 for the feature regardless of
    the true effect size; verified empirically on both synthetic data and
    the CMS dataset (5 of 10 CMS features are binary and were all silently
    collapsing this way, independent of how skewed each one was).

    The categorical branch is not a deviation from the partitioning
    philosophy, it is its natural limiting case: quantile partitioning is
    trying to build the finest set of <=M groups the data support: when a
    feature already has <=M distinct values, one bin per value *is* that
    finest achievable partition, and is what the quantile scheme would
    converge to if it could resolve ties exactly. This also makes
    higher-cardinality-but-still-below-M features (e.g. a 5-level ordinal
    rating) exactly as many bins as they have distinct values, rather than
    relying on quantile cut deduplication to (usually, but not always)
    land on the same result.
    """
    X = np.asarray(X)
    n, k = X.shape
    partitions = np.zeros((n, k), dtype=int)
    for j in range(k):
        col = X[:, j]
        unique_vals = np.unique(col)

        if len(unique_vals) <= M:
            bins = np.zeros(n, dtype=int)
            for label, val in enumerate(unique_vals, start=1):
                bins[col == val] = label
            partitions[:, j] = bins
            continue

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
