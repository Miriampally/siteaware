import numpy as np
from sklearn.metrics import roc_auc_score
from .metrics import within_site_auc
from .cv import cv_scores, loso_scores, default_model
from .permutation import permutation_pvalue

def _stats(X, y, site, reps, model_factory):
    a = np.mean([roc_auc_score(y, cv_scores(X, y, r, model_factory=model_factory)) for r in range(reps)])
    b = np.mean([within_site_auc(cv_scores(X, y, r, model_factory=model_factory), y, site) for r in range(reps)])
    c = within_site_auc(loso_scores(X, y, site, model_factory), y, site)
    return np.array([a, b, c])

def evaluate(X, y, site, n_perm=200, reps=3, model_factory=default_model, seed=7):
    """Returns dict with, for tests A (pooled CV), B (within-site CV) and C (leave-one-site-out, within-site):
    auc, null_975 (97.5th percentile under within-site label shuffles) and one-sided p.
    The null uses one CV repeat per shuffle (as in the paper); the observed value averages `reps` repeats."""
    X, y, site = np.asarray(X, float), np.asarray(y), np.asarray(site).astype(str)
    obs = _stats(X, y, site, reps, model_factory)
    rng = np.random.default_rng(seed)
    from .permutation import shuffle_within_site
    null = np.array([_stats(X, shuffle_within_site(y, site, rng), site, 1, model_factory) for _ in range(n_perm)])
    p = (1 + (null >= obs).sum(axis=0)) / (1 + n_perm); q = np.nanquantile(null, 0.975, axis=0)
    names = ["A pooled CV", "B within-site CV", "C leave-one-site-out within-site"]
    return {n: {"auc": float(obs[i]), "null_975": float(q[i]), "p": float(p[i])} for i, n in enumerate(names)}
