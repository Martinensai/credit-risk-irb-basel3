"""Unit tests for WoE/IV binner and PDO Credit Scorecard."""

import numpy as np
import pandas as pd

from src.features.woe_iv import WoEBinner, pd_to_score


def test_woe_binner_separates_risky_and_safe_bins():
    rng = np.random.default_rng(42)
    n = 400
    x1 = np.concatenate([rng.normal(0, 1, n // 2), rng.normal(3, 1, n // 2)])
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    df = pd.DataFrame({"risk_score": x1})

    binner = WoEBinner(features=["risk_score"], n_bins=5)
    transformed = binner.fit_transform(df, pd.Series(y))

    assert "risk_score_woe" in transformed.columns
    iv_table = binner.get_iv_table()
    assert iv_table.loc[0, "iv"] > 0.5


def test_pd_to_score_monotonic_and_base_odds():
    # At 50:1 good-to-bad odds -> p = 1/51, score should equal 600
    p_base = 1.0 / 51.0
    scores = pd_to_score(np.array([0.005, p_base, 0.20]))
    assert abs(scores[1] - 600.0) < 0.2
    assert scores[0] > scores[1] > scores[2]
