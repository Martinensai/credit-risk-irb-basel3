"""Analytical Basel III IRB Capital Requirement (K), RWA, Expected Loss, and Stress Testing."""

from typing import Literal

import numpy as np
from scipy.stats import norm

from src.config import (
    BASEL_CAPITAL_MULTIPLIER,
    BASEL_CONFIDENCE_LEVEL,
    BASEL_LGD_FLOOR,
    BASEL_PD_FLOOR,
)

ExposureClass = Literal["retail_other", "retail_revolving", "corporate"]


def asset_correlation(pd: np.ndarray, exposure_class: ExposureClass = "retail_other") -> np.ndarray:
    """Compute Basel III IRB asset correlation R."""
    p = np.clip(np.asarray(pd, dtype=float), BASEL_PD_FLOOR, 1.0 - 1e-6)
    if exposure_class == "retail_revolving":
        return np.full_like(p, 0.04, dtype=float)
    if exposure_class == "retail_other":
        w = (1.0 - np.exp(-35.0 * p)) / (1.0 - np.exp(-35.0))
        return 0.03 * w + 0.16 * (1.0 - w)
    if exposure_class == "corporate":
        w = (1.0 - np.exp(-50.0 * p)) / (1.0 - np.exp(-50.0))
        return 0.12 * w + 0.24 * (1.0 - w)
    raise ValueError(f"Classe d'exposition inconnue : {exposure_class}")


def maturity_adjustment(pd: np.ndarray, maturity_years: float = 2.5) -> np.ndarray:
    """Compute Basel III IRB maturity adjustment factor for corporate exposures."""
    p = np.clip(np.asarray(pd, dtype=float), BASEL_PD_FLOOR, 1.0 - 1e-6)
    b = (0.11852 - 0.05478 * np.log(p)) ** 2
    return (1.0 + (maturity_years - 2.5) * b) / (1.0 - 1.5 * b)


def compute_basel_irb_metrics(
    pd: np.ndarray,
    lgd: np.ndarray,
    ead: np.ndarray,
    exposure_class: ExposureClass = "retail_other",
    maturity_years: float = 2.5,
    apply_floors: bool = True,
) -> dict:
    """Compute Capital Requirement (K), Risk-Weighted Assets (RWA), and Expected Loss (EL)."""
    pd_arr = np.asarray(pd, dtype=float)
    lgd_arr = np.asarray(lgd, dtype=float)
    ead_arr = np.maximum(np.asarray(ead, dtype=float), 0.0)

    if apply_floors:
        pd_arr = np.clip(pd_arr, BASEL_PD_FLOOR, 0.9999)
        lgd_arr = np.clip(lgd_arr, BASEL_LGD_FLOOR, 1.0)

    r = asset_correlation(pd_arr, exposure_class=exposure_class)
    z_pd = norm.ppf(pd_arr)
    z_conf = norm.ppf(BASEL_CONFIDENCE_LEVEL)

    conditional_pd = norm.cdf((z_pd + np.sqrt(r) * z_conf) / np.sqrt(1.0 - r))
    k = (conditional_pd - pd_arr) * lgd_arr

    if exposure_class == "corporate":
        k = k * maturity_adjustment(pd_arr, maturity_years=maturity_years)

    k = np.maximum(k, 0.0)
    rwa = k * BASEL_CAPITAL_MULTIPLIER * ead_arr
    expected_loss = pd_arr * lgd_arr * ead_arr

    return {
        "r": r,
        "capital_requirement_k": k,
        "rwa": rwa,
        "expected_loss": expected_loss,
        "risk_weight_density": np.where(ead_arr > 0, rwa / ead_arr, 0.0),
    }


def stress_test_portfolio(
    pd: np.ndarray,
    lgd: np.ndarray,
    ead: np.ndarray,
    pd_multiplier: float = 1.5,
    lgd_addon: float = 0.10,
    exposure_class: ExposureClass = "retail_other",
) -> dict:
    """Run a macroeconomic stress test on PD and LGD and compare RWA & EL."""
    base = compute_basel_irb_metrics(pd, lgd, ead, exposure_class=exposure_class)
    stressed_pd = np.clip(np.asarray(pd, dtype=float) * pd_multiplier, BASEL_PD_FLOOR, 0.9999)
    stressed_lgd = np.clip(np.asarray(lgd, dtype=float) + lgd_addon, BASEL_LGD_FLOOR, 1.0)
    stressed = compute_basel_irb_metrics(stressed_pd, stressed_lgd, ead, exposure_class=exposure_class)

    base_rwa = float(base["rwa"].sum())
    stressed_rwa = float(stressed["rwa"].sum())
    delta_pct = ((stressed_rwa - base_rwa) / base_rwa * 100.0) if base_rwa > 0 else 0.0

    return {
        "base_total_rwa": round(base_rwa, 2),
        "stressed_total_rwa": round(stressed_rwa, 2),
        "rwa_increase_pct": round(delta_pct, 2),
        "base_total_el": round(float(base["expected_loss"].sum()), 2),
        "stressed_total_el": round(float(stressed["expected_loss"].sum()), 2),
    }
