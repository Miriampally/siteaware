import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
"""siteaware: hospital-controlled evaluation of image-based classifiers.

Core idea: when a label (e.g. tumour stage) is unevenly spread across hospitals, a model can score well by
recognising the hospital. siteaware scores predictions *within* hospitals, runs leave-one-hospital-out
evaluation, and tests significance by shuffling labels *within* each hospital.
"""
from .metrics import within_site_auc
from .cv import cv_scores, loso_scores, default_model
from .permutation import shuffle_within_site, permutation_pvalue
from .harmonize import site_center, site_zscore
from .report import evaluate
__version__ = "0.1.0"
__all__ = ["within_site_auc", "cv_scores", "loso_scores", "default_model", "shuffle_within_site",
           "permutation_pvalue", "site_center", "site_zscore", "evaluate"]
