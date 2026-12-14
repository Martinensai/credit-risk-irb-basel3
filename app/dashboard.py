"""Interactive Streamlit Dashboard for Basel III IRB Credit Risk (PD, LGD, EAD & RWA)."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import MODELS_DIR, PROCESSED_DIR
from src.features.woe_iv import pd_to_score
from src.regulatory.basel_iii_rwa import compute_basel_irb_metrics, stress_test_portfolio

st.set_page_config(
    page_title="Basel III IRB Credit Risk Engine",
    page_icon="🏦",
    layout="wide",
)

st.title("🏦 Modélisation Risque de Crédit IRB — Bâle III (PD, LGD, EAD & RWA)")
st.caption(
    "Chaîne prudentielle complète entraînée sur 30 000 dossiers réels (UCI Credit Default) : "
    "PD WoE + LightGBM calibré, LGD Hurdle en 2 étapes, EAD/CCF et capital réglementaire Vasicek."
)

report_path = MODELS_DIR / "metrics_report.json"
scored_path = PROCESSED_DIR / "scored_portfolio.csv"
iv_path = PROCESSED_DIR / "iv_summary.csv"
bundle_path = MODELS_DIR / "irb_models.joblib"

if not (report_path.exists() and scored_path.exists()):
    st.warning("Modèles non encore entraînés. Exécutez `python -m src.pipeline` pour générer les artefacts.")
    st.stop()

report = json.loads(report_path.read_text(encoding="utf-8"))
scored = pd.read_csv(scored_path)
iv_df = pd.read_csv(iv_path) if iv_path.exists() else pd.DataFrame()

# --- KPIs ---
st.subheader("📊 Performance des Modèles & Portefeuille Test (7 500 dossiers)")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("ROC-AUC (LightGBM Calibré)", f"{report['pd_calibrated_lgbm']['roc_auc']:.4f}", f"Gini {report['pd_calibrated_lgbm']['gini']:.3f}")
c2.metric("Brier Score (PD)", f"{report['pd_calibrated_lgbm']['brier_score']:.4f}", f"KS {report['pd_calibrated_lgbm']['ks_stat']:.3f}")
c3.metric("LGD Hurdle Stage-1 AUC", f"{report['lgd_hurdle']['stage1_auc']:.4f}", f"RMSE {report['lgd_hurdle']['rmse']:.3f}")
c4.metric("RWA Total Portefeuille", f"{report['basel_iii_portfolio']['total_rwa']:,.0f}", f"RW moyen {report['basel_iii_portfolio']['avg_risk_weight_pct']}%")
c5.metric("Expected Loss (EL)", f"{report['basel_iii_portfolio']['total_expected_loss']:,.0f}")

tab1, tab2, tab3 = st.tabs(["📈 Analyse Portefeuille & IV", "⚡ Stress Test Bâle III", "🧮 Simulateur Emprunteur"])

with tab1:
    col_a, col_b = st.columns(2)
    with col_a:
        fig_score = px.histogram(
            scored,
            x="credit_score",
            color="default",
            nbins=40,
            barmode="overlay",
            title="Distribution du Score Crédit (PDO=20, Base=600) par Statut de Défaut",
            labels={"credit_score": "Score Crédit", "default": "Défaut"},
        )
        st.plotly_chart(fig_score, use_container_width=True)
    with col_b:
        if not iv_df.empty:
            fig_iv = px.bar(
                iv_df.head(12).sort_values("iv"),
                x="iv",
                y="feature",
                color="strength",
                orientation="h",
                title="Top 12 Variables par Information Value (IV)",
            )
            st.plotly_chart(fig_iv, use_container_width=True)

with tab2:
    st.markdown("Simulez un choc macroéconomique sur la **PD** et la **LGD** et observez l'impact sur les **RWA** (formule de Vasicek Bâle III).")
    s1, s2, s3 = st.columns(3)
    pd_mult = s1.slider("Multiplicateur de PD (choc récession)", 1.0, 3.0, 1.5, 0.1)
    lgd_add = s2.slider("Add-on Downturn LGD", 0.0, 0.30, 0.10, 0.02)
    exp_class = s3.selectbox("Classe d'exposition Bâle III", ["retail_other", "retail_revolving", "corporate"])

    stress_res = stress_test_portfolio(
        scored["pd_lgbm"].values,
        scored["lgd_pred"].values,
        scored["ead_pred"].values,
        pd_multiplier=pd_mult,
        lgd_addon=lgd_add,
        exposure_class=exp_class,
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("RWA Base", f"{stress_res['base_total_rwa']:,.0f}")
    m2.metric("RWA Stressé", f"{stress_res['stressed_total_rwa']:,.0f}", f"+{stress_res['rwa_increase_pct']}%")
    m3.metric("EL Stressée", f"{stress_res['stressed_total_el']:,.0f}")

with tab3:
    st.markdown("Calculez instantanément **PD, LGD, EAD, Score et RWA** pour un dossier individuel.")
    b1, b2, b3 = st.columns(3)
    pd_input = b1.slider("PD estimée (%)", 0.05, 50.0, 3.5, 0.1) / 100.0
    lgd_input = b2.slider("LGD estimée (%)", 5.0, 95.0, 45.0, 1.0) / 100.0
    ead_input = b3.number_input("EAD (Exposition au défaut)", min_value=100.0, value=50000.0, step=1000.0)

    res_ind = compute_basel_irb_metrics(
        np.array([pd_input]), np.array([lgd_input]), np.array([ead_input]), exposure_class="retail_other"
    )
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Score Crédit", f"{pd_to_score(np.array([pd_input]))[0]:.0f} pts")
    r2.metric("Capital K (%)", f"{res_ind['capital_requirement_k'][0] * 100:.2f} %")
    r3.metric("RWA (Vasicek)", f"{res_ind['rwa'][0]:,.2f}")
    r4.metric("Expected Loss", f"{res_ind['expected_loss'][0]:,.2f}")
