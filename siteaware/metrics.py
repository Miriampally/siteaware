import numpy as np

def within_site_auc(score, y, site):
    """AUC computed only over (positive, negative) pairs from the SAME site, pooled over sites. Ties count 0.5.
    y = 1 for the class that should score higher. Returns nan if no site has both classes."""
    score, y, site = np.asarray(score, float), np.asarray(y), np.asarray(site)
    num = den = 0.0
    for s in np.unique(site):
        m = site == s
        neg, pos = score[m & (y == 0)], score[m & (y == 1)]
        if len(neg) and len(pos):
            diff = pos[:, None] - neg[None, :]
            num += (diff > 0).sum() + 0.5 * (diff == 0).sum()
            den += diff.size
    return num / den if den else float("nan")

def n_within_site_pairs(y, site):
    y, site = np.asarray(y), np.asarray(site)
    return int(sum(((site == s) & (y == 0)).sum() * ((site == s) & (y == 1)).sum() for s in np.unique(site)))
