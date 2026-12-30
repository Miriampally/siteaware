"""Sanity checks. Run:  python tests/test_basic.py
Negative control: stage unrelated to the images, but linked to the hospital -> pooled AUC high, within-site ~0.5.
Positive control: a real stage signal inside each hospital -> within-site AUC clearly above 0.5."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from sklearn.metrics import roc_auc_score
from siteaware import within_site_auc, cv_scores, loso_scores, site_center

rng = np.random.default_rng(0)
sites = np.repeat(np.arange(6), 40)
rate = np.array([.05, .1, .2, .35, .5, .65])
y = (rng.random(len(sites)) < rate[sites]).astype(int)          # label depends on hospital only
hosp = rng.normal(size=(6, 30)) * 2
def make(signal):
    X = rng.normal(size=(len(sites), 30)) + hosp[sites]
    X[:, 0] += signal * y                                        # optional true signal
    return X

X0 = make(0.0)
s = cv_scores(X0, y, 0)
pooled, within = roc_auc_score(y, s), within_site_auc(s, y, sites)
print(f"negative control: pooled {pooled:.2f}  within-site {within:.2f}")
assert pooled > 0.62 and abs(within - 0.5) < 0.12, "hospital shortcut should inflate pooled but not within-site"
assert abs(within_site_auc(loso_scores(X0, y, sites), y, sites) - 0.5) < 0.15

X1 = make(1.2)
s1 = cv_scores(site_center(X1, sites), y, 0)
w1 = within_site_auc(s1, y, sites)
print(f"positive control: within-site {w1:.2f} (after hospital centring)")
assert w1 > 0.7, "a real within-site signal must be detected"
print("all checks passed")
