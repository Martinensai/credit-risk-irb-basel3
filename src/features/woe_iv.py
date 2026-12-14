"""Weight of Evidence (WoE), Information Value (IV) binner, and PDO Credit Scorecard."""

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from src.config import SCORECARD_BASE_ODDS, SCORECARD_BASE_SCORE, SCORECARD_PDO


@dataclass
class WoEFeatureSummary:
    feature: str
    iv: float
    strength: str
    bins: pd.DataFrame


def _interpret_iv(iv: float) -> str:
    if iv < 0.02:
        return "Non prédictif"
    if iv < 0.10:
        return "Faible"
    if iv < 0.30:
        return "Moyen"
    if iv < 0.50:
        return "Fort"
    return "Très fort"


class WoEBinner:
    """Computes quantile/categorical WoE & IV transformations without target leakage."""

    def __init__(self, features: List[str], n_bins: int = 8, eps: float = 0.5):
        self.features = features
        self.n_bins = n_bins
        self.eps = eps
        self.bin_edges_: Dict[str, np.ndarray] = {}
        self.woe_maps_: Dict[str, Dict[str, float]] = {}
        self.iv_summary_: List[WoEFeatureSummary] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "WoEBinner":
        y_arr = np.asarray(y, dtype=int)
        total_bad = max(int((y_arr == 1).sum()), 1)
        total_good = max(int((y_arr == 0).sum()), 1)

        self.bin_edges_.clear()
        self.woe_maps_.clear()
        self.iv_summary_.clear()

        for col in self.features:
            series = X[col]
            unique_vals = series.nunique(dropna=True)

            if unique_vals <= self.n_bins:
                binned = series.astype(str).fillna("MISSING")
                self.bin_edges_[col] = np.array([])
            else:
                _, edges = pd.qcut(series, q=self.n_bins, retbins=True, duplicates="drop")
                edges[0] = -np.inf
                edges[-1] = np.inf
                self.bin_edges_[col] = edges
                binned = pd.cut(series, bins=edges).astype(str)

            df_tmp = pd.DataFrame({"bin": binned, "target": y_arr})
            grouped = df_tmp.groupby("bin", observed=False)["target"].agg(
                total="count", bad="sum"
            )
            grouped["good"] = grouped["total"] - grouped["bad"]
            grouped["dist_bad"] = (grouped["bad"] + self.eps) / (total_bad + self.eps * len(grouped))
            grouped["dist_good"] = (grouped["good"] + self.eps) / (total_good + self.eps * len(grouped))
            grouped["woe"] = np.log(grouped["dist_good"] / grouped["dist_bad"])
            grouped["iv_bin"] = (grouped["dist_good"] - grouped["dist_bad"]) * grouped["woe"]

            iv_total = float(grouped["iv_bin"].sum())
            self.woe_maps_[col] = grouped["woe"].to_dict()
            self.iv_summary_.append(
                WoEFeatureSummary(
                    feature=col,
                    iv=round(iv_total, 4),
                    strength=_interpret_iv(iv_total),
                    bins=grouped.reset_index(),
                )
            )

        self.iv_summary_.sort(key=lambda s: s.iv, reverse=True)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        for col in self.features:
            edges = self.bin_edges_[col]
            if len(edges) == 0:
                binned = X[col].astype(str).fillna("MISSING")
            else:
                binned = pd.cut(X[col], bins=edges).astype(str)
            woe_map = self.woe_maps_[col]
            out[f"{col}_woe"] = binned.map(woe_map).fillna(0.0).astype(float)
        return out

    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def get_iv_table(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"feature": s.feature, "iv": s.iv, "strength": s.strength}
                for s in self.iv_summary_
            ]
        )


def pd_to_score(
    pd_probs: np.ndarray,
    base_score: float = SCORECARD_BASE_SCORE,
    base_odds: float = SCORECARD_BASE_ODDS,
    pdo: float = SCORECARD_PDO,
) -> np.ndarray:
    """Convert calibrated PD probabilities into a standard credit score (600 pts at 50:1, PDO=20)."""
    p = np.clip(np.asarray(pd_probs, dtype=float), 1e-6, 1.0 - 1e-6)
    odds_good_bad = (1.0 - p) / p
    factor = pdo / np.log(2.0)
    offset = base_score - factor * np.log(base_odds)
    return np.round(offset + factor * np.log(odds_good_bad), 1)
