"""End-to-end Basel III IRB Credit Risk training, evaluation, and scoring pipeline."""

import json
import logging
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import MODELS_DIR, PROCESSED_DIR, RANDOM_STATE
from src.data.download_dataset import load_and_engineer_dataset
from src.features.woe_iv import pd_to_score
from src.models.ead_model import EADModel
from src.models.lgd_hurdle import TwoStageHurdleLGD
from src.models.pd_model import CalibratedLightGBMPDModel, WoELogisticPDModel, evaluate_pd_model
from src.regulatory.basel_iii_rwa import compute_basel_irb_metrics, stress_test_portfolio

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

FEATURE_COLS = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "utilization_ratio",
    "avg_bill_amt",
    "avg_pay_amt",
    "payment_to_bill_ratio",
    "delinquency_count",
    "max_delinquency",
    "bill_trend",
]


def run_training_pipeline(force_download: bool = False) -> Dict:
    """Train PD (WoE Logistic & Calibrated LightGBM), Hurdle LGD, and EAD models, then compute Basel III RWA."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = load_and_engineer_dataset(force_download=force_download)
    train_df, test_df = train_test_split(
        df, test_size=0.25, stratify=df["default"], random_state=RANDOM_STATE
    )

    # 1. PD Models
    logger.info("Entraînement du modèle PD WoE + Régression Logistique...")
    pd_woe_model = WoELogisticPDModel(features=FEATURE_COLS, n_bins=8)
    pd_woe_model.fit(train_df, train_df["default"])
    woe_probs = pd_woe_model.predict_proba(test_df)
    woe_metrics = evaluate_pd_model(test_df["default"].values, woe_probs)

    logger.info("Entraînement du modèle PD LightGBM Calibré (Isotonic)...")
    pd_lgbm_model = CalibratedLightGBMPDModel(features=FEATURE_COLS, calibration_method="isotonic")
    pd_lgbm_model.fit(train_df, train_df["default"])
    lgbm_probs = pd_lgbm_model.predict_proba(test_df)
    lgbm_metrics = evaluate_pd_model(test_df["default"].values, lgbm_probs)

    # 2. Two-Stage Hurdle LGD Model (trained on defaulted observations)
    train_def = train_df[train_df["default"] == 1].copy()
    test_def = test_df[test_df["default"] == 1].copy()
    logger.info("Entraînement du modèle LGD Hurdle en 2 étapes (%d défauts train)...", len(train_def))
    lgd_model = TwoStageHurdleLGD(features=FEATURE_COLS)
    lgd_model.fit(train_def, train_def["lgd_observed"])
    lgd_metrics = lgd_model.evaluate(test_def, test_def["lgd_observed"])

    # 3. EAD / CCF Model (trained on defaulted observations)
    logger.info("Entraînement du modèle EAD / CCF...")
    ead_model = EADModel(features=FEATURE_COLS)
    ead_model.fit(train_def, train_def["ccf_observed"])
    ead_metrics = ead_model.evaluate(test_def, test_def["ccf_observed"], test_def["ead_observed"])

    # 4. Score Test Portfolio & Compute Basel III RWA
    pd_pred = lgbm_probs
    lgd_pred = lgd_model.predict(test_df)
    ead_pred = ead_model.predict_ead(test_df)
    basel = compute_basel_irb_metrics(pd_pred, lgd_pred, ead_pred, exposure_class="retail_other")
    stress = stress_test_portfolio(pd_pred, lgd_pred, ead_pred, pd_multiplier=1.5, lgd_addon=0.10)

    scored = test_df[["LIMIT_BAL", "AGE", "utilization_ratio", "delinquency_count", "default"]].copy()
    scored["pd_woe"] = np.round(woe_probs, 5)
    scored["pd_lgbm"] = np.round(pd_pred, 5)
    scored["credit_score"] = pd_to_score(pd_pred)
    scored["lgd_pred"] = np.round(lgd_pred, 4)
    scored["ead_pred"] = np.round(ead_pred, 2)
    scored["expected_loss"] = np.round(basel["expected_loss"], 2)
    scored["rwa"] = np.round(basel["rwa"], 2)
    scored["risk_weight_density"] = np.round(basel["risk_weight_density"], 4)
    scored.to_csv(PROCESSED_DIR / "scored_portfolio.csv", index=False)

    iv_table = pd_woe_model.binner.get_iv_table()
    iv_table.to_csv(PROCESSED_DIR / "iv_summary.csv", index=False)

    report = {
        "dataset": {
            "total_rows": int(len(df)),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "default_rate": round(float(df["default"].mean()), 4),
        },
        "pd_woe_logistic": woe_metrics,
        "pd_calibrated_lgbm": lgbm_metrics,
        "lgd_hurdle": lgd_metrics,
        "ead_model": ead_metrics,
        "basel_iii_portfolio": {
            "total_ead": round(float(ead_pred.sum()), 2),
            "total_expected_loss": round(float(basel["expected_loss"].sum()), 2),
            "total_rwa": round(float(basel["rwa"].sum()), 2),
            "avg_risk_weight_pct": round(float(basel["rwa"].sum() / max(ead_pred.sum(), 1.0) * 100.0), 2),
            "stress_test_1_5x_pd_10pct_lgd": stress,
        },
    }

    (MODELS_DIR / "metrics_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    joblib.dump(
        {
            "pd_woe": pd_woe_model,
            "pd_lgbm": pd_lgbm_model,
            "lgd_hurdle": lgd_model,
            "ead_model": ead_model,
            "features": FEATURE_COLS,
        },
        MODELS_DIR / "irb_models.joblib",
    )
    logger.info("Pipeline terminé. Rapport sauvegardé dans models/metrics_report.json")
    return report


if __name__ == "__main__":
    summary = run_training_pipeline()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
