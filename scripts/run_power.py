"""Power check: if a real stage signal of a known size existed, how often would tests B and C detect it?
Labels are first shuffled within hospital (removing any real signal); then a signal of `delta` standard deviations
(one random direction of the image-feature space) is added to the ADVANCED slides; hospital structure and class balance are kept. Detection = the AUC exceeds the 95th
percentile of its null (within-hospital label shuffles), matching our one-sided p < 0.05.
Usage: python scripts/run_power.py <slide_features.csv> <selected_slides_extended.csv> [n_null=200] [n_sim=20]
Writes power_results.csv"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from siteaware import within_site_auc, cv_scores, loso_scores
from siteaware.permutation import shuffle_within_site

feat, sel = sys.argv[1], sys.argv[2]
n_null = int(sys.argv[3]) if len(sys.argv) > 3 else 200
n_sim = int(sys.argv[4]) if len(sys.argv) > 4 else 20
S = pd.read_csv(feat).set_index("slide"); d = pd.read_csv(sel).set_index("slide").join(S, how="inner")
X = d[list(S.columns)].values.astype(float); y = (d["group"] == "ADVANCED").astype(int).values; site = d["site"].astype(str).values
print("slides:", len(d), "| early", int((1 - y).sum()), "| advanced", int(y.sum()))

def stat(Xm, yy):
    b = within_site_auc(cv_scores(Xm, yy, 0), yy, site)
    c = within_site_auc(loso_scores(Xm, yy, site), yy, site)
    return b, c
rng = np.random.default_rng(3)
print("building the null from", n_null, "within-hospital label shuffles ...")
null = np.array([stat(X, shuffle_within_site(y, site, rng)) for _ in range(n_null)])
thr = np.quantile(null, 0.95, axis=0); print(f"thresholds (95th percentile of null): B {thr[0]:.3f}   C {thr[1]:.3f}")

Z = StandardScaler().fit_transform(X); pca = PCA(20, random_state=0).fit(Z); sd = X.std(axis=0) + 1e-8
rows = []
print("\nsignal size (SD) | power of B | power of C")
for delta in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]:
    hit = []
    for k in range(n_sim):
        r = np.random.default_rng(100 + k); u = r.normal(size=20); u /= np.linalg.norm(u)
        v = u @ pca.components_; s = (Z @ v).std()
        yk = shuffle_within_site(y, site, r)   # destroys the real signal; keeps hospital structure and class balance
        Xm = X.copy(); Xm[yk == 1] += delta * s * v * sd
        hit.append([a >= t for a, t in zip(stat(Xm, yk), thr)])
    pw = np.mean(hit, axis=0); rows.append([delta, round(pw[0], 2), round(pw[1], 2)])
    print(f"      {delta:4.2f}       |   {pw[0]:.2f}     |   {pw[1]:.2f}")
pd.DataFrame(rows, columns=["delta_sd", "power_B", "power_C"]).to_csv("power_results.csv", index=False)
print("\nsaved power_results.csv   (delta 0.0 = false-positive rate, should be near 0.05)")
