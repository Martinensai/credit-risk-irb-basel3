# 🏦 Basel III IRB Credit Risk Modeling (PD, LGD, EAD & RWA)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Calibrated%20GBDT-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-GBDT-green)](https://lightgbm.readthedocs.io/)
[![Basel III](https://img.shields.io/badge/Basel%20III-IRB%20Vasicek-003366)](https://www.bis.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Chaîne complète de modélisation prudentielle du risque de crédit (Approche IRB Avancée — Bâle III)** entraînée sur **30 000 dossiers réels** (*UCI / OpenML Default of Credit Card Clients*), couvrant la **PD** (WoE Logistic & GBDT calibré), la **LGD** (Random Forest & Gradient Boosting), l'**EAD/CCF**, le calcul analytique des **RWA (Vasicek)**, le **Stress Testing macroéconomique** et un **Dashboard interactif Streamlit**.

---

## 🎯 Contexte, Périmètre & Données

### 1. Contexte Bancaire & Problématique
Dans le cadre réglementaire **Bâle III**, une banque autorisée à utiliser l'approche **IRB Avancée (*Internal Ratings-Based*)** doit estimer ses propres paramètres de risque (**PD**, **LGD**, **EAD**) plutôt que d'appliquer les pondérations forfaitaires de l'approche Standard. L'objectif est de calculer avec précision la **Perte Attendue (EL)** et l'exigence en **Fonds Propres Réglementaires (RWA)** afin d'allouer le capital au plus juste et de piloter les stress tests macroéconomiques.

### 2. Périmètre Prudentiel
- **Segment modélisé** : **Portefeuille Retail (clientèle de particuliers — lignes de crédit renouvelables / cartes de crédit)**.
- **Formule réglementaire appliquée** : courbe de corrélation **Bâle III Retail (`retail_other`)** avec corrélation d'actifs $R \in [3\,\%, 16\,\%]$ décroissante avec la PD, niveau de confiance de **99.9 %**, et planchers prudentiels (`PD >= 3 bps`, `LGD >= 5 %`). *(Le moteur implémente également les paramètres `retail_revolving` à $R=4\,\%$ et `corporate` avec ajustement de maturité).*

### 3. Jeu de Données & Hypothèses
- **Source** : jeu de données réel **UCI / OpenML *Default of Credit Card Clients*** (**30 000 emprunteurs particuliers**, split stratifié `22 500` train / `7 500` test, taux de défaut observé de **22.12 %**).
- **Variables explicatives** : plafond autorisé (`LIMIT_BAL`), profil démographique (`AGE`, `EDUCATION`, `MARRIAGE`), historique de retards sur 6 mois (`PAY_0` à `PAY_6`), encours facturés (`BILL_AMT1..6`), montants remboursés (`PAY_AMT1..6`) et ratios bancaires dérivés (`utilization_ratio`, `payment_to_bill_ratio`, `delinquency_count`, `bill_trend`).
- **Cibles PD / LGD / EAD** :
  - **PD** : entraînée sur le **défaut réel observé** (`default = 0/1`).
  - **LGD & EAD (CCF)** : le dataset UCI ne publiant pas les flux de recouvrement post-défaut, les cibles `lgd_observed` et `ccf_observed` sont **calibrées économiquement** à partir du taux d'utilisation réel, du ratio de remboursement et de la sévérité des impayés des dossiers en défaut.

### 4. Modèles Utilisés
1. **PD Scorecard (Baseline interprétable)** : binning **Weight of Evidence (WoE) / Information Value (IV)** + **Régression Logistique L2**, convertie en score bancaire (`Base = 600 pts` à `50:1`, `PDO = 20`).
2. **PD Challenger (Haute performance)** : **GBDT (`LightGBM` / `HistGradientBoosting`)** avec **calibration isotonique 5-fold** pour garantir des probabilités non biaisées.
3. **LGD (Modèles ensemblistes)** : comparaison entre **Random Forest Regressor** et **Gradient Boosting Regressor (GBDT)** sur les dossiers en défaut, avec bornage prudentiel `[0, 1]`.
4. **EAD (Modèle CCF)** : régression du *Credit Conversion Factor* sur les dossiers en défaut (`EAD = Drawn + CCF × Undrawn`).

---

## 🏗️ Architecture du Pipeline

```mermaid
flowchart TD
    A[Dataset Réel : 30 000 Emprunteurs\nUCI / OpenML Credit Default] --> B[Feature Engineering Bancaire\nUtilization, Payment Ratio, Delinquency]
    B --> C1[PD : WoE + Régression Logistique\nScorecard PDO=20, Base=600]
    B --> C2[PD : GBDT / LightGBM Calibré\nCalibration Isotonique 5-Fold]
    B --> D[LGD : Random Forest & Gradient Boosting\nComparaison RMSE / R² sur défauts]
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
| **LGD (Random Forest)** | `RandomForestRegressor` (200 arbres) | RMSE : **0.1832** · MAE : **0.1327** · R² : **0.4222** |
| **LGD (Gradient Boosting)** | `GBDT / LightGBM` Regressor | RMSE : **0.1834** · MAE : **0.1322** · R² : **0.4208** |
| **EAD / CCF** | Régresseur CCF (`Drawn + CCF × Undrawn`) | CCF MAE : **0.0496** |
| **Portefeuille Bâle III** | Vasicek (`retail_other`, floors PD/LGD) | **RWA Total** : `473 466 210` (RW moyen **63.80 %**) · **EL** : `59 154 610` |
| **Stress Test** | Choc `PD × 1.5` & `LGD + 10 %` | RWA stressé : `579 395 005` (**+22.37 %**) · EL stressée : `107 018 386` |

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
│   │   ├── lgd_model.py             # LGD Random Forest & Gradient Boosting Regressor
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
