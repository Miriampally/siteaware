import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut, cross_val_predict

def default_model(n_components=20, C=0.1):
    """standardise -> PCA -> class-balanced L2 logistic regression (PCA is fitted inside each training fold)."""
    return make_pipeline(StandardScaler(), PCA(n_components, random_state=0),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=2000))

def cv_scores(X, y, seed=0, n_splits=5, model_factory=default_model):
    """Out-of-fold probability of class 1 from stratified k-fold CV (all patients pooled)."""
    cv = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    return cross_val_predict(model_factory(), X, y, cv=cv, method="predict_proba")[:, 1]

def loso_scores(X, y, site, model_factory=default_model):
    """Leave-one-site-out predictions: each site is scored by a model that never saw it."""
    return cross_val_predict(model_factory(), X, y, groups=np.asarray(site), cv=LeaveOneGroupOut(),
                             method="predict_proba")[:, 1]
