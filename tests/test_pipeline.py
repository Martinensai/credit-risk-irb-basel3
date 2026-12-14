"""End-to-end tests on PD, Two-Stage Hurdle LGD, and EAD models using synthetic credit sample."""

import numpy as np
import pandas as pd

from src.models.ead_model import EADModel
from src.models.lgd_hurdle import TwoStageHurdleLGD
from src.models.pd_model import CalibratedLightGBMPDModel, WoELogisticPDModel, evaluate_pd_model


def test_pd_lgd_ead_models_fit_and_predict():
    rng = np.random.default_rng(7)
    n = 300
    f1 = rng.normal(0, 1, n)
    f2 = rng.uniform(0, 1, n)
    limit = rng.uniform(5000, 50000, n)
    drawn = limit * f2
    prob = 1 / (1 + np.exp(-(f1 + 1.5 * f2 - 1.2)))
    default = (rng.random(n) < prob).astype(int)

    df = pd.DataFrame(
        {
            "f1": f1,
            "f2": f2,
            "LIMIT_BAL": limit,
            "BILL_AMT1": drawn,
        }
    )
    feats = ["f1", "f2"]

    woe_pd = WoELogisticPDModel(features=feats, n_bins=5).fit(df, pd.Series(default))
    p_woe = woe_pd.predict_proba(df)
    m_woe = evaluate_pd_model(default, p_woe)
    assert m_woe["roc_auc"] > 0.65

    lgbm_pd = CalibratedLightGBMPDModel(features=feats).fit(df, pd.Series(default))
    p_lgbm = lgbm_pd.predict_proba(df)
    m_lgbm = evaluate_pd_model(default, p_lgbm)
    assert m_lgbm["roc_auc"] > 0.65

    lgd_vals = np.where(rng.random(n) < 0.25, 0.0, np.clip(0.3 + 0.4 * f2, 0.05, 0.95))
    hurdle = TwoStageHurdleLGD(features=feats).fit(df, pd.Series(lgd_vals))
    lgd_pred = hurdle.predict(df)
    assert np.all((lgd_pred >= 0.0) & (lgd_pred <= 1.0))

    ccf_vals = np.clip(0.3 + 0.4 * f2, 0.05, 1.0)
    ead_model = EADModel(features=feats).fit(df, pd.Series(ccf_vals))
    ead_pred = ead_model.predict_ead(df)
    assert np.all(ead_pred >= drawn)
