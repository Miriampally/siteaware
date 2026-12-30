# siteaware

Hospital-controlled evaluation for image-based classifiers.

**Problem.** If a label (for example tumour stage) is unevenly spread across hospitals, a model can score well by
recognising the hospital instead of the disease. A pooled cross-validated AUC then looks good and means little.

**What siteaware does**
- `within_site_auc`: AUC over positive/negative pairs from the *same* hospital only.
- `loso_scores`: leave-one-hospital-out predictions, scored within the held-out hospital (closest substitute for external validation).
- `permutation_pvalue` / `shuffle_within_site`: permutation tests that shuffle labels *within* each hospital, so each hospital's class balance is kept.
- `site_center`, `site_zscore`: simple label-free hospital harmonisation.
- `evaluate`: one call giving tests A (pooled CV), B (within-site CV) and C (leave-one-site-out within-site) with null level and p-value.

## Install
```
pip install numpy scikit-learn pandas
```
Run from this folder (`python tests/test_basic.py`), or `pip install .`.

## Quick start
```python
from siteaware import evaluate
res = evaluate(X, y, site, n_perm=200)      # X: samples x features, y: 0/1, site: hospital id per sample
for test, v in res.items():
    print(test, v["auc"], v["null_975"], v["p"])
```
`python scripts/example_synthetic.py` shows a hospital shortcut inflating the pooled AUC on made-up data.

## Checks that ship with the package
`python tests/test_basic.py` runs a negative control (stage linked to hospital only: pooled AUC high, within-site near 0.5)
and a positive control (a real signal is detected within hospitals).

## Scripts from the paper
- `scripts/run_harmonisation.py`: pre-specified harmonisation experiment (none / centring / centring + scaling).
- `scripts/run_power.py`: power of tests B and C for artificial signals of known size.
- cripts/run_bootstrap_ci.py: 95% bootstrap confidence intervals for the within-site AUC of each harmonisation variant.

## Caveats
- Within-site scoring removes the between-hospital shortcut but not hospital-specific processing differences inside a hospital.
- Cross-validated AUC can fall slightly below 0.5 by chance with small samples; judge results against the permutation null, not against 0.5.
- Version 0.1.0. Please cite the accompanying paper (see Zenodo record) once available.
