# 🏦 Basel III IRB Credit Risk Modeling (PD, LGD, EAD & RWA)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Calibrated%20GBDT-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-GBDT-green)](https://lightgbm.readthedocs.io/)
[![Basel III](https://img.shields.io/badge/Basel%20III-IRB%20Vasicek-003366)](https://www.bis.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Chaîne complète de modélisation prudentielle du risque de crédit (Approche IRB Avancée — Bâle III)** entraînée sur **30 000 dossiers réels** (*UCI / OpenML Default of Credit Card Clients*), couvrant la **PD** (WoE Logistic & GBDT calibré), la **LGD** (Modèle Hurdle en 2 étapes), l'**EAD/CCF**, le calcul analytique des **RWA (Vasicek)**, le **Stress Testing macroéconomique** et un **Dashboard interactif Streamlit**.

---

## 🎯 Architecture Prudentielle Bâle III

```mermaid
flowchart TD
    A[Dataset Réel : 30 000 Emprunteurs\nUCI / OpenML Credit Default] --> B[Feature Engineering Bancaire\nUtilization, Payment Ratio, Delinquency]
    B --> C1[PD : WoE + Régression Logistique\nScorecard PDO=20, Base=600]
    B --> C2[PD : GBDT / LightGBM Calibré\nCalibration Isotonique 5-Fold]
    B --> D[LGD : Modèle Hurdle 2 Étapes\n1. P_Loss>0 | 2. Sévérité Conditionnelle]
    B --> E[EAD : Modèle CCF\nDrawn + CCF × Undrawn]

    C2 --> F[Moteur Prudentiel Bâle III\nFormule Analytique de Vasicek]
    D --> F
    E --> F

    F --> G[Capital K, RWA = K × 12.5 × EAD\nExpected Loss EL = PD × LGD × EAD]
    G --> H[Stress Test Macroéconomique\nChocs PD ×1.5 & Downturn LGD +10%]
    G --> I[Dashboard Streamlit Interactif]
```

---

## 📐 Fondements Mathématiques (Formule de Vasicek Bâle III)

Pour chaque exposition, la corrélation d'actifs $R$ et l'exigence en fonds propres $K$ (à 99.9 % de confiance) sont calculées analytiquement selon le cadre Bâle III :

$$R(\text{PD}) = 0.03 \cdot \frac{1 - e^{-35 \cdot \text{PD}}}{1 - e^{-35}} + 0.16 \cdot \left(1 - \frac{1 - e^{-35 \cdot \text{PD}}}{1 - e^{-35}}\right)$$

$$K = \left[\Phi\left(\frac{\Phi^{-1}(\text{PD}) + \sqrt{R} \cdot \Phi^{-1}(0.999)}{\sqrt{1 - R}}\right) - \text{PD}\right] \cdot \text{LGD}$$

$$\text{RWA} = K \times 12.5 \times \text{EAD}, \qquad \text{EL} = \text{PD} \times \text{LGD} \times \text{EAD}$$

---

## 📊 Résultats Observés (Portefeuille Test — 7 500 dossiers)

*Source des données : 30 000 emprunteurs réels (`train = 22 500`, `test = 7 500`, taux de défaut observé = `22.12 %`). Les cibles économiques LGD et CCF sont calibrées sur le comportement d'exposition et de remboursement réel.*

| Composant IRB | Modèle | Métriques Clés (Test Set) |
| :--- | :--- | :--- |
| **PD (Scorecard)** | Régression Logistique + WoE/IV | ROC-AUC : **0.7693** · Gini : **0.5385** · KS : **0.4066** · Brier : **0.1372** |
| **PD (Challenger)** | GBDT Calibré (Isotonic CV=5) | ROC-AUC : **0.7833** · Gini : **0.5667** · KS : **0.4274** · Brier : **0.1341** |
| **LGD (Hurdle 2 étapes)** | Classifieur `P(LGD>0)` + Régresseur Sévérité | Stage-1 AUC : **0.7264** · RMSE : **0.1864** · MAE : **0.1322** · R² : **0.4015** |
| **EAD / CCF** | Régresseur CCF (`Drawn + CCF × Undrawn`) | CCF MAE : **0.0496** |
| **Portefeuille Bâle III** | Vasicek (`retail_other`, floors PD/LGD) | **RWA Total** : `486 729 327` (RW moyen **65.59 %**) · **EL** : `60 828 353` |
| **Stress Test** | Choc `PD × 1.5` & `LGD + 10 %` | RWA stressé : `591 640 010` (**+21.55 %**) · EL stressée : `109 439 726` |

---

## 📁 Structure du Projet

```text
credit-risk-irb-basel3/
├── src/
│   ├── config.py                    # Constantes Bâle III (99.9%, floors PD/LGD, PDO=20)
│   ├── data/
│   │   └── download_dataset.py      # Téléchargement auto UCI / OpenML (30k dossiers) & features
│   ├── features/
│   │   └── woe_iv.py                # Binning WoE, Information Value (IV) & Scorecard PDO
│   ├── models/
│   │   ├── gbdt_factory.py          # LightGBM avec fallback automatique HistGradientBoosting
│   │   ├── pd_model.py              # WoELogisticPDModel & CalibratedLightGBMPDModel
│   │   ├── lgd_hurdle.py            # TwoStageHurdleLGD (zéro-perte + sévérité)
│   │   └── ead_model.py             # EADModel (Credit Conversion Factor)
│   ├── regulatory/
│   │   └── basel_iii_rwa.py         # Vasicek RWA, Expected Loss & Stress Testing
│   └── pipeline.py                  # Pipeline complet : ingestion -> entraînement -> scoring -> rapport
├── app/
│   └── dashboard.py                 # Dashboard interactif Streamlit (KPIs, IV, Stress Test, Simulateur)
├── tests/
│   ├── test_woe_iv.py
│   ├── test_basel_rwa.py
│   └── test_pipeline.py
├── models/metrics_report.json       # Rapport JSON des métriques générées
└── requirements.txt
```

---

## 🚀 Installation & Utilisation

```bash
# 1. Cloner le dépôt
git clone https://github.com/Martinensai/credit-risk-irb-basel3.git
cd credit-risk-irb-basel3

# 2. Installer les dépendances
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # Linux / macOS
pip install -r requirements.txt

# 3. Télécharger les données réelles, entraîner les modèles et calculer les RWA
python -m src.pipeline

# 4. Lancer les tests unitaires
pytest -v

# 5. Lancer le dashboard interactif Streamlit
streamlit run app/dashboard.py
```

---

## 👨‍💻 Auteur

**Martin AHOUETOGNON** — Ingénieur Data Science & Risques Quantitatifs (ENSAI)  
GitHub : [Martinensai](https://github.com/Martinensai)
