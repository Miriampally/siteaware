"""Pre-specified harmonisation experiment (variants fixed in advance: none, hospital centring, centring + scaling).
Usage: python scripts/run_harmonisation.py <slide_features.csv> <selected_slides_extended.csv> [n_perm=200]
Writes harmonisation_results.csv"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from siteaware import evaluate, site_center, site_zscore

feat, sel = sys.argv[1], sys.argv[2]
n_perm = int(sys.argv[3]) if len(sys.argv) > 3 else 200
S = pd.read_csv(feat).set_index("slide"); d = pd.read_csv(sel).set_index("slide").join(S, how="inner")
X = d[list(S.columns)].values; y = (d["group"] == "ADVANCED").astype(int).values; site = d["site"].astype(str).values
print("slides:", len(d), "| early", int((1 - y).sum()), "| advanced", int(y.sum()), "| sites", len(set(site)))

def site_accuracy(Xh):
    vc = pd.Series(site).value_counts(); keep = np.isin(site, vc[vc >= 5].index)
    pred = cross_val_predict(make_pipeline(StandardScaler(), PCA(20, random_state=0), LogisticRegression(C=0.1, max_iter=2000)),
                             Xh[keep], site[keep], cv=StratifiedKFold(5, shuffle=True, random_state=0))
    return float(np.mean(pred == site[keep])), float(vc.max() / vc.sum())

rows = []
for name, Xh in [("none", X), ("hospital centring", site_center(X, site)), ("centring + scaling", site_zscore(X, site))]:
    acc, base = site_accuracy(Xh); res = evaluate(Xh, y, site, n_perm=n_perm)
    print(f"\n[{name}]   image features -> hospital accuracy {acc:.3f} (guessing the largest hospital: {base:.3f})")
    for k, v in res.items():
        print(f"  {k:36s} AUC {v['auc']:.3f}   null 97.5%: {v['null_975']:.3f}   p = {v['p']:.3f}")
        rows.append([name, k, round(v["auc"], 3), round(v["null_975"], 3), round(v["p"], 3), round(acc, 3)])
pd.DataFrame(rows, columns=["harmonisation", "test", "auc", "null_975", "p", "site_id_accuracy"]).to_csv("harmonisation_results.csv", index=False)
print("\nsaved harmonisation_results.csv")
