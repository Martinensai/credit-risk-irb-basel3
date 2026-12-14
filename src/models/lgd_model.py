"""Loss Given Default (LGD) models: Random Forest Regressor & Gradient Boosting Regressor."""

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import RANDOM_STATE
from src.models.gbdt_factory import make_gbdt_regressor


class LGDModel:
    """Models Loss Given Default (LGD) using Random Forest or Gradient Boosting regression."""

    def __init__(self, features: List[str], model_type: str = "random_forest"):
        self.features = features
        self.model_type = model_type
        if model_type == "random_forest":
            self.reg = RandomForestRegressor(
                n_estimators=200,
                max_depth=10,
                min_samples_leaf=10,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )
        else:
            self.reg = make_gbdt_regressor()

    def fit(self, X: pd.DataFrame, lgd: pd.Series) -> "LGDModel":
        self.reg.fit(X[self.features], np.asarray(lgd, dtype=float))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(self.reg.predict(X[self.features]), 0.0, 1.0)

    def evaluate(self, X: pd.DataFrame, lgd_true: pd.Series) -> Dict[str, float]:
        y_true = np.asarray(lgd_true, dtype=float)
        y_pred = self.predict(X)
        return {
            "model": self.model_type,
            "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
            "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
            "r2": round(float(r2_score(y_true, y_pred)), 4),
        }
