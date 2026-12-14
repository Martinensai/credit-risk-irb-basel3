"""Exposure at Default (EAD) & Credit Conversion Factor (CCF) model."""

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.models.gbdt_factory import make_gbdt_regressor


class EADModel:
    """Predicts Credit Conversion Factor (CCF) and computes EAD = Drawn + CCF * Undrawn."""

    def __init__(self, features: List[str]):
        self.features = features
        self.ccf_reg = make_gbdt_regressor()

    def fit(self, X: pd.DataFrame, ccf: pd.Series) -> "EADModel":
        self.ccf_reg.fit(X[self.features], np.asarray(ccf, dtype=float))
        return self

    def predict_ccf(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(self.ccf_reg.predict(X[self.features]), 0.0, 1.0)

    def predict_ead(self, X: pd.DataFrame, drawn_col: str = "BILL_AMT1", limit_col: str = "LIMIT_BAL") -> np.ndarray:
        ccf = self.predict_ccf(X)
        drawn = np.maximum(X[drawn_col].values, 0.0)
        undrawn = np.maximum(X[limit_col].values - drawn, 0.0)
        return drawn + ccf * undrawn

    def evaluate(self, X: pd.DataFrame, ccf_true: pd.Series, ead_true: pd.Series) -> Dict[str, float]:
        ccf_pred = self.predict_ccf(X)
        ead_pred = self.predict_ead(X)
        return {
            "ccf_mae": round(float(mean_absolute_error(ccf_true, ccf_pred)), 4),
            "ead_rmse": round(float(np.sqrt(mean_squared_error(ead_true, ead_pred))), 2),
        }
