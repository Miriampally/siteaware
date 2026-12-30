import numpy as np

def _groups(site, min_n):
    site = np.asarray(site).astype(str)
    vals, counts = np.unique(site, return_counts=True)
    small = set(vals[counts < min_n])
    return np.array(["__small__" if s in small else s for s in site])

def site_center(X, site, min_n=10):
    """Subtract each site's mean feature vector (no labels used). Sites with < min_n samples share one batch."""
    X = np.asarray(X, float).copy(); g = _groups(site, min_n)
    for s in np.unique(g):
        m = g == s; X[m] -= X[m].mean(axis=0)
    return X

def site_zscore(X, site, min_n=10, eps=1e-8):
    """Centre and divide by each site's feature SD (no labels used)."""
    X = np.asarray(X, float).copy(); g = _groups(site, min_n)
    for s in np.unique(g):
        m = g == s; X[m] = (X[m] - X[m].mean(axis=0)) / (X[m].std(axis=0) + eps)
    return X
