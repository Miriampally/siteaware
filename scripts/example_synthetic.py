"""Minimal example on made-up data: a hospital shortcut inflates the pooled AUC; siteaware shows the within-site truth.
Usage: python scripts/example_synthetic.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from siteaware import evaluate
rng = np.random.default_rng(1); site = np.repeat(np.arange(6).astype(str), 40)
rate = np.array([.05, .1, .2, .35, .5, .65]); y = (rng.random(len(site)) < rate[site.astype(int)]).astype(int)
X = rng.normal(size=(len(site), 30)) + (rng.normal(size=(6, 30)) * 2)[site.astype(int)]
for k, v in evaluate(X, y, site, n_perm=50).items():
    print(f"{k:34s} AUC {v['auc']:.3f}  null97.5 {v['null_975']:.3f}  p {v['p']:.3f}")
