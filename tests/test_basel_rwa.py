"""Analytical verification tests for Basel III Vasicek RWA & Stress Testing."""

import numpy as np

from src.regulatory.basel_iii_rwa import (
    asset_correlation,
    compute_basel_irb_metrics,
    stress_test_portfolio,
)


def test_asset_correlation_bounds():
    pds = np.array([0.001, 0.05, 0.50])
    r_retail = asset_correlation(pds, "retail_other")
    assert np.all((r_retail >= 0.03) & (r_retail <= 0.16))
    # Higher PD -> lower correlation in Basel retail formula
    assert r_retail[0] > r_retail[1] > r_retail[2]

    r_rev = asset_correlation(pds, "retail_revolving")
    assert np.allclose(r_rev, 0.04)


def test_rwa_monotonicity_and_stress_test():
    pd_arr = np.array([0.01, 0.05])
    lgd_arr = np.array([0.45, 0.45])
    ead_arr = np.array([10000.0, 10000.0])

    res = compute_basel_irb_metrics(pd_arr, lgd_arr, ead_arr, exposure_class="retail_other")
    assert res["rwa"][1] > res["rwa"][0]
    assert np.allclose(res["expected_loss"], pd_arr * lgd_arr * ead_arr)

    stress = stress_test_portfolio(pd_arr, lgd_arr, ead_arr, pd_multiplier=1.5, lgd_addon=0.10)
    assert stress["stressed_total_rwa"] > stress["base_total_rwa"]
    assert stress["rwa_increase_pct"] > 0
