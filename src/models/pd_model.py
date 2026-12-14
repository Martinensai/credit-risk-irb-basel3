"""Probability of Default (PD) models: WoE Logistic Regression & Calibrated LightGBM."""

from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from src.config import RANDOM_STATE
from src.features.woe_iv import WoEBinner
from src.models.gbdt_factory import make_gbdt_classifier


def evaluate_pd_model(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Compute regulatory PD validation metrics: ROC-AUC, Gini, KS, Brier Score, Log-Loss."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)

    auc = float(roc_auc_score(y_t, y_p))
    gini = 2.0 * auc - 1.0
    ks_stat = float(ks_2samp(y_p[y_t == 1], y_p[y_t == 0]).statistic)
    brier = float(brier_score_loss(y_t, y_p))
    ll = float(log_loss(y_t, y_p))

    return {
        "roc_auc": round(auc, 4),
        "gini": round(gini, 4),
        "ks_stat": round(ks_stat, 4),
        "brier_score": round(brier, 4),
        "log_loss": round(ll, 4),
    }


class WoELogisticPDModel:
    """Interpretable Basel IRB PD model using WoE binning + L2 Logistic Regression."""

    def __init__(self, features: List[str], n_bins: int = 8, c_reg: float = 1.0):
        self.features = features
        self.binner = WoEBinner(features=features, n_bins=n_bins)
        self.clf = LogisticRegression(C=c_reg, max_iter=1000, random_state=RANDOM_STATE)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "WoELogisticPDModel":
        X_woe = self.binner.fit_transform(X[self.features], y)
        self.clf.fit(X_woe, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X_woe = self.binner.transform(X[self.features])
        return self.clf.predict_proba(X_woe)[:, 1]


class CalibratedLightGBMPDModel:
    """Gradient Boosted PD model with Isotonic Probability Calibration."""

    def __init__(self, features: List[str], calibration_method: str = "isotonic"):
        self.features = features
        base_lgbm = make_gbdt_classifier()
        self.model = CalibratedClassifierCV(
            estimator=base_lgbm,
            method=calibration_method,
            cv=5,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "CalibratedLightGBMPDModel":
        self.model.fit(X[self.features], y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[self.features])[:, 1]
