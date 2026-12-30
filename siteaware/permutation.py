import numpy as np

def shuffle_within_site(y, site, rng):
    """Shuffle labels among patients of the same site only (keeps each site's class balance)."""
    y, site = np.asarray(y), np.asarray(site)
    yp = y.copy()
    for s in np.unique(site):
        ix = np.where(site == s)[0]
        yp[ix] = y[rng.permutation(ix)]
    return yp

def permutation_pvalue(stat_fn, y, site, n_perm=200, seed=7):
    """stat_fn(y) -> array of statistics. Returns (observed, null_array, p, null_975) where
    p = (1 + #(null >= observed)) / (1 + n_perm), one-sided, per statistic."""
    rng = np.random.default_rng(seed)
    obs = np.atleast_1d(stat_fn(np.asarray(y)))
    null = np.array([np.atleast_1d(stat_fn(shuffle_within_site(y, site, rng))) for _ in range(n_perm)])
    p = (1 + (null >= obs).sum(axis=0)) / (1 + n_perm)
    return obs, null, p, np.nanquantile(null, 0.975, axis=0)
