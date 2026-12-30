"""95% bootstrap confidence interval for the within-hospital AUC (tests B and C), for each harmonisation variant.
Out-of-fold scores are computed once; slides are then resampled with replacement within each hospital x stage cell
(keeps hospital structure and class balance), and the within-hospital AUC is recomputed 1000 times.
Usage: python scripts/run_bootstrap_ci.py <slide_features.csv> <selected_slides_extended.csv> [n_boot=1000]
Writes bootstrap_ci.csv"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd
from siteaware import within_site_auc, cv_scores, loso_scores, site_center, site_zscore

feat, sel = sys.argv[1], sys.argv[2]
n_boot = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
S = pd.read_csv(feat).set_index("slide"); d = pd.read_csv(sel).set_index("slide").join(S, how="inner")
X = d[list(S.columns)].values.astype(float); y = (d["group"] == "ADVANCED").astype(int).values
site = d["site"].astype(str).values
print("slides:", len(d), "| early", int((1 - y).sum()), "| advanced", int(y.sum()))
cells = {k: np.where((site == k[0]) & (y == k[1]))[0] for k in set(zip(site, y))}
rng = np.random.default_rng(11)
rows = []
for name, Xv in [("none", X), ("hospital centring", site_center(X, site)), ("centring + scaling", site_zscore(X, site))]:
    for test, sc in [("B", cv_scores(Xv, y, 0)), ("C", loso_scores(Xv, y, site))]:
        obs = within_site_auc(sc, y, site); bs = []
        for _ in range(n_boot):
            idx = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in cells.values()])
            try: bs.append(within_site_auc(sc[idx], y[idx], site[idx]))
            except Exception: pass
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append([name, test, round(obs, 3), round(lo, 3), round(hi, 3)])
        print(f"{name:20s} test {test}: AUC {obs:.3f}  95% CI {lo:.3f} - {hi:.3f}")
pd.DataFrame(rows, columns=["variant", "test", "auc", "ci_low", "ci_high"]).to_csv("bootstrap_ci.csv", index=False)
print("saved bootstrap_ci.csv")
