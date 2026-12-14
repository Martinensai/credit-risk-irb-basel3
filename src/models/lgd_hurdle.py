"""Two-Stage Hurdle Model for Loss Given Default (LGD)."""

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

from src.models.gbdt_factory import make_gbdt_classifier, make_gbdt_regressor


class TwoStageHurdleLGD:
    """Models bimodal LGD in two stages:
    Stage 1: P(LGD > 0 | Default) via binary classification.
    Stage 2: E[LGD | LGD > 0, Default] via severity regression.
    Expected LGD = P(LGD > 0) * E[LGD | LGD > 0].
    """

    def __init__(self, features: List[str]):
        self.features = features
        self.stage1_clf = make_gbdt_classifier()
        self.stage2_reg = make_gbdt_regressor()

    def fit(self, X: pd.DataFrame, lgd: pd.Series) -> "TwoStageHurdleLGD":
        y_lgd = np.asarray(lgd, dtype=float)
        has_loss = (y_lgd > 0.0).astype(int)

        self.stage1_clf.fit(X[self.features], has_loss)

        pos_mask = y_lgd > 0.0
        self.stage2_reg.fit(X.loc[pos_mask, self.features], y_lgd[pos_mask])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        p_loss = self.stage1_clf.predict_proba(X[self.features])[:, 1]
        sev = np.clip(self.stage2_reg.predict(X[self.features]), 0.01, 1.0)
        return np.clip(p_loss * sev, 0.0, 1.0)

    def evaluate(self, X: pd.DataFrame, lgd_true: pd.Series) -> Dict[str, float]:
        y_true = np.asarray(lgd_true, dtype=float)
        y_pred = self.predict(X)
        p_loss = self.stage1_clf.predict_proba(X[self.features])[:, 1]

        stage1_auc = float(roc_auc_score((y_true > 0).astype(int), p_loss))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae = float(mean_absolute_error(y_true, y_pred))
        r2 = float(r2_score(y_true, y_pred))

        return {
            "stage1_auc": round(stage1_auc, 4),
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "r2": round(r2, 4),
        }
