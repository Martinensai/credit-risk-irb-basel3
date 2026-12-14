"""GBDT model factory: uses LightGBM when available, with HistGradientBoosting fallback."""

import logging

from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from src.config import RANDOM_STATE

logger = logging.getLogger(__name__)


def make_gbdt_classifier():
    """Return LGBMClassifier or HistGradientBoostingClassifier fallback."""
    try:
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=250,
            learning_rate=0.04,
            num_leaves=31,
            subsample_for_bin=20000,
            colsample_bytree=0.85,
            subsample=0.85,
            random_state=RANDOM_STATE,
            verbose=-1,
        )
    except Exception as exc:
        logger.warning("LightGBM indisponible (%s), fallback sur HistGradientBoostingClassifier.", exc)
        return HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.04,
            max_leaf_nodes=31,
            random_state=RANDOM_STATE,
        )


def make_gbdt_regressor():
    """Return LGBMRegressor or HistGradientBoostingRegressor fallback."""
    try:
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=150,
            learning_rate=0.05,
            num_leaves=23,
            random_state=RANDOM_STATE,
            verbose=-1,
        )
    except Exception as exc:
        logger.warning("LightGBM indisponible (%s), fallback sur HistGradientBoostingRegressor.", exc)
        return HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=23,
            random_state=RANDOM_STATE,
        )
