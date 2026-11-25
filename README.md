# Demand Prediction — MLOps Pipeline

> Prévision de la demande par segment (catégorie × région) à l'aide d'un pipeline XGBoost industrialisé — exposé via une API REST FastAPI et visualisé dans un dashboard Streamlit.

**Rapport décisionnel** (direction supply chain) : [docs/rapport_decisionnel_demande.md](docs/rapport_decisionnel_demande.md)

**Démarche commentée et pièges** : [docs/parcours_apprentissage.md](docs/parcours_apprentissage.md)

---

## Table des matières

1. [Vue d'ensemble](#vue-densemble)
2. [Problème métier](#problème-métier)
3. [Architecture MLOps](#architecture-mlops)
4. [Structure du dépôt](#structure-du-dépôt)
5. [Notebooks de recherche](#notebooks-de-recherche)
6. [Modèle & Performances](#modèle--performances)
7. [Installation](#installation)
8. [Utilisation](#utilisation)
9. [API FastAPI](#api-fastapi)
10. [Dashboard Streamlit](#dashboard-streamlit)
11. [Docker & Conteneurisation](#docker--conteneurisation)
12. [Tests & CI/CD](#tests--cicd)
13. [Commandes Makefile](#commandes-makefile)

---

## Vue d'ensemble

Ce projet industrialise la prévision de la demande journalière par segment (Catégorie × Région). Il couvre l'intégralité du cycle MLOps :

- **Exploration & nettoyage** des données brutes
- **Feature engineering** : lags temporels, moyennes mobiles, écart de prix
- **Modélisation** XGBoost avec pipeline Scikit-Learn (`ColumnTransformer`)
- **Validation** par backtesting Walk-Forward (4 folds expansifs)
- **Déploiement** via API REST FastAPI + Dashboard Streamlit
- **Conteneurisation** Docker & Docker Compose
- **CI/CD** GitHub Actions (tests automatiques + rapport CML)

---

## Problème métier

La mauvaise anticipation de la demande engendre deux coûts majeurs :

| Problème | Impact |
|---|---|
| **Rupture de stock** | Ventes perdues, insatisfaction client |
| **Surstock** | Coûts de stockage, immobilisation du capital |

Les deux erreurs n'ont pas le même coût. Le projet produit donc une prévision journalière par segment, puis une **règle de commande** qui arbitre entre le coût d'une unité manquante et celui d'une unité en trop.

---

## Architecture MLOps

```
                    ┌─────────────────────┐
                    │   Données Brutes     │
                    │  demand_forecasting  │
                    │       .csv           │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │  Feature Engineering │
                    │  (lags, rolling avg, │
                    │   price gap, ...)    │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │  sklearn Pipeline    │
                    │  ColumnTransformer   │
                    │  ├─ OneHotEncoder    │
                    │  │  (catégoriels)    │
                    │  └─ Passthrough      │
                    │     (numériques)     │
                    │  XGBRegressor        │
                    └──────────┬──────────┘
                               │  Walk-Forward Validation (4 folds)
                    ┌──────────▼──────────┐
                    │  Pipeline sauvegardé │
                    │  .joblib             │
                    └──────┬──────────────┘
                           │
          ┌────────────────┼────────────────┐
          │                │                │
 ┌────────▼───────┐ ┌──────▼──────┐ ┌──────▼──────┐
 │   FastAPI       │ │  Streamlit  │ │  GitHub     │
 │   /predict      │ │  Dashboard  │ │  Actions    │
 │   /predict_batch│ │  (UI)       │ │  CI + CML   │
 │   /simulate     │ └─────────────┘ └─────────────┘
 └─────────────────┘
```

---

## Structure du dépôt

```
.
├── .github/
│   └── workflows/
│       ├── ci.yaml          # Tests automatiques (push/PR)
│       └── cml.yaml         # Rapport CML après entraînement
├── api/
│   ├── main.py              # Application FastAPI
│   └── schemas.py           # Schémas Pydantic v2
├── data/
│   ├── raw/                 # Données brutes (demand_forecasting.csv)
│   ├── interim/             # Données intermédiaires
│   └── processed/           # Données prêtes pour le modèle
├── demand_prediction/
│   ├── simulation.py        # Comparaison des règles de commande
│   └── modeling/
│       └── train_pipeline.py  # Entraînement du pipeline ML
├── models/
│   ├── xgboost_demand_forecast.joblib  # Pipeline sérialisé
│   ├── metrics.json                    # Métriques Walk-Forward
│   └── backtest_predictions.csv        # Prévisions hors échantillon (utilisées par /simulate)
├── notebooks/               # Notebooks de recherche (numérotés)
├── streamlit_app/
│   └── app.py               # Dashboard Streamlit
├── tests/
│   ├── test_api.py          # Tests endpoints FastAPI
│   ├── test_data.py         # Tests schémas Pydantic
│   ├── test_model.py        # Tests feature engineering
│   └── test_simulation.py   # Tests de la simulation des règles de commande
├── Dockerfile               # Image API
├── Dockerfile.streamlit     # Image Dashboard
├── docker-compose.yml       # Orchestration multi-conteneurs
├── Makefile                 # Commandes d'automatisation
├── pyproject.toml           # Configuration projet & pytest
└── requirements.txt         # Dépendances Python
```

---

## Notebooks de recherche

| Notebook | Contenu |
|---|---|
| `1-nettoyage.ipynb` | Nettoyage et normalisation des données brutes |
| `2-EDA.ipynb` | Analyse exploratoire (tendances, distributions, corrélations) |
| `3-Analyse_creux.ipynb` | Étude des valeurs manquantes et de la dispersion |
| `4-feature_engineering.ipynb` | Création des variables : lags (1, 7, 14j), rolling means (7, 30j), écart de prix |
| `5-baseline.ipynb` | Modèle de référence (moyenne mobile naïve) |
| `6-Modelisation.ipynb` | XGBoost + optimisation Optuna des hyperparamètres |
| `7-Backtesting.ipynb` | Validation Walk-Forward sur 4 folds temporels |
| `8-Simulation.ipynb` | Simulation de l'impact financier (ruptures, surstocks) |

---

## Modèle & Performances

### Pipeline Scikit-Learn

```
ColumnTransformer
├── OneHotEncoder   → [Category, Region, Weather Condition, Seasonality]
└── Passthrough     → [Discount, Epidemic, Price_gap,
                       Demand_lag1, Demand_lag7, Demand_lag14,
                       Demand_roll7_mean, Demand_roll30_mean]
        │
        ▼
XGBRegressor
  n_estimators=500 | learning_rate=0.03 | max_depth=6
  subsample=0.8    | colsample_bytree=0.8
```

### Métriques Walk-Forward (4 folds de 90 jours)

| Fold | Période de test | MAE | RMSE |
|------|----------------|-----|------|
| 1 | Fév → Mai 2023 | 23.64 | 31.12 |
| 2 | Mai → Août 2023 | 29.00 | 37.96 |
| 3 | Août → Nov 2023 | 25.84 | 33.86 |
| 4 | Nov 2023 → Jan 2024 | 26.59 | 34.23 |
| **Moyenne** | — | **26.27** | **34.29** |

Sur les mêmes périodes, reprendre la demande du segment la veille donne une MAE de 32,28 : le modèle réduit l'erreur de 19 %.

### Impact métier : la règle de commande

La simulation compare, sur les prévisions hors échantillon des 4 périodes de test (360 jours), la règle actuelle (commander la prévision × 1,20) à la règle qui minimise le coût total. Celle-ci commande la prévision multipliée par le quantile `Cu / (Cu + Co)` du rapport demande / prévision, calibré sur les 60 jours qui précèdent chaque période de test.

Avec les coûts de travail retenus (15 € par unité manquante, 2 € par unité en trop) :

| Règle | Coefficient | Coût total simulé | Taux de rupture |
|---|---:|---:|---:|
| Règle actuelle | × 1,20 | 4,89 M€ | 25,9 % |
| **Règle recommandée** | **× 1,39** | **4,17 M€** | **11,9 %** |

Soit **−14,6 % de coût total**, sans modifier le modèle. Ces montants dépendent entièrement des deux coûts unitaires, qui restent à valider : le simulateur (`/simulate` et la page correspondante du dashboard) recalcule la comparaison pour n'importe quels coûts. L'analyse complète et ses limites figurent dans le [rapport décisionnel](docs/rapport_decisionnel_demande.md).

---

## Installation

### Prérequis

- Python 3.11+
- `pip`
- Docker & Docker Compose (pour la conteneurisation)

### Installation locale

```bash
# 1. Cloner le dépôt
git clone <url-du-repo>
cd demand-prediction

# 2. Créer et activer l'environnement virtuel
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# 3. Installer les dépendances
pip install -r requirements.txt
```

---

## Utilisation

### 1. Entraîner le modèle

```bash
python demand_prediction/modeling/train_pipeline.py
```

Produit :
- `models/xgboost_demand_forecast.joblib` — pipeline complet sérialisé
- `models/metrics.json` — métriques Walk-Forward
- `models/backtest_predictions.csv` — prévisions hors échantillon (validation et test) de chaque période, utilisées par `/simulate`

### 2. Lancer l'API

```bash
uvicorn api.main:app --reload
```

Documentation interactive disponible sur : **http://localhost:8000/docs**

### 3. Lancer le Dashboard

```bash
streamlit run streamlit_app/app.py
```

Interface disponible sur : **http://localhost:8501**

---

## API FastAPI

### Endpoints

| Méthode | Route | Description |
|---------|-------|-------------|
| `GET` | `/health` | Statut de l'API et du modèle chargé |
| `GET` | `/model/info` | Métadonnées du modèle (features, métriques) |
| `POST` | `/predict` | Prédiction unitaire et quantité à commander selon les coûts unitaires |
| `POST` | `/predict_batch` | Prédiction en lot (liste de requêtes, coûts propres à chaque ligne) |
| `POST` | `/simulate` | Comparaison de la règle de commande actuelle et de la règle recommandée, selon les coûts saisis |

### Exemple `/predict`

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "date": "2024-06-15",
    "category": "Groceries",
    "region": "North",
    "weather": "Sunny",
    "seasonality": "Summer",
    "discount": 5,
    "epidemic": 0,
    "price_gap": -2.5,
    "demand_lag1": 120.0,
    "demand_lag7": 115.0,
    "demand_lag14": 118.0,
    "demand_roll7_mean": 117.5,
    "demand_roll30_mean": 119.2,
    "cout_rupture_par_unite": 15.0,
    "cout_stockage_par_unite": 2.0
  }'
```

Les deux coûts unitaires sont facultatifs (15 € et 2 € par défaut).

**Réponse :**
```json
{
  "demand_predicted": 136.25,
  "demand_rounded": 136,
  "quantite_a_commander": 189.08,
  "coefficient_commande": 1.388,
  "niveau_service_cible": 0.882,
  "cout_rupture_par_unite": 15.0,
  "cout_stockage_par_unite": 2.0,
  "model_version": "xgboost_demand_forecast_v1",
  "category": "Groceries",
  "region": "North",
  "date": "2024-06-15"
}
```

`quantite_a_commander` couvre la demande de la date prévue : c'est la prévision multipliée par le coefficient qui minimise le coût attendu, soit le quantile `Cu / (Cu + Co)` du rapport demande / prévision observé sur les périodes de test du backtest. Plus une rupture coûte cher par rapport à une unité en trop, plus le coefficient est élevé (× 1,21 pour un rapport de 3, × 1,39 pour 15 € / 2 €, × 1,44 pour un rapport de 10).

### Exemple `/predict_batch`

```bash
curl -X POST http://localhost:8000/predict_batch \
  -H "Content-Type: application/json" \
  -d '{"predictions": [<requête1>, <requête2>, ...]}'
```

### Exemple `/simulate`

```bash
curl -X POST http://localhost:8000/simulate \
  -H "Content-Type: application/json" \
  -d '{"marge_perdue_par_unite": 15.0, "cout_stockage_par_unite": 2.0, "safety_stock_pct": 0.20}\'
```

**Réponse (extrait) :**
```json
{
  "niveau_service_cible": 0.882,
  "coefficient_actuel": 1.2,
  "coefficient_recommande": 1.386,
  "regle_actuelle":    {"cout_total_eur": 4885620.5, "taux_rupture_pct": 25.87, "...": "..."},
  "regle_recommandee": {"cout_total_eur": 4172315.1, "taux_rupture_pct": 11.90, "...": "..."},
  "economie_pct": 14.6,
  "periode_jours": 360,
  "synthese": "Commander la prévision × 1,39 au lieu de × 1,20 réduit le coût total de 14,6 % sur 360 jours de test. ..."
}
```

`/predict`, `/predict_batch` et `/simulate` renvoient `503` si `models/backtest_predictions.csv` est absent : relancer `train_pipeline.py` pour le générer.

> **Limite connue** : le modèle est évalué sur la demande du jour prévu et utilise la demande de la veille en entrée. Pour une commande passée 3 jours à l'avance, cette entrée n'est pas encore connue : la précision à cet horizon reste à mesurer (voir le [rapport décisionnel](docs/rapport_decisionnel_demande.md)).

---

## Dashboard Streamlit

Le dashboard est organisé en 3 pages :

| Page | Contenu |
|------|---------|
| **Aperçu Business** | Règle actuelle contre règle recommandée : coût, taux de rupture, détail par période de test |
| **Prévision de Demande** | Prédiction unitaire + prédiction en lot via upload CSV |
| **Simulateur Financier** | Même comparaison, recalculée pour les coûts unitaires et la majoration saisis |

### Prédiction en lot (CSV)

Uploadez un fichier CSV avec les colonnes :

```
date, category, region, weather, seasonality, discount, epidemic,
price_gap, demand_lag1, demand_lag7, demand_lag14,
demand_roll7_mean, demand_roll30_mean
```

Colonnes facultatives : `cout_rupture_par_unite`, `cout_stockage_par_unite`.

Le dashboard appelle `/predict_batch`, affiche les résultats et propose le téléchargement.

---

## Docker & Conteneurisation

### Démarrage rapide

```bash
# Construire et démarrer les deux services
docker-compose up --build

# Arrêter
docker-compose down
```

### Services

| Service | Image | Port | Description |
|---------|-------|------|-------------|
| `api` | `Dockerfile` | `8000` | API FastAPI (entraîne le modèle au build) |
| `streamlit` | `Dockerfile.streamlit` | `8501` | Dashboard Streamlit |

> **Note** : Le service `streamlit` dépend de `api` (healthcheck sur `/health` avant démarrage). La variable `API_URL=http://api:8000` est injectée automatiquement pour la communication inter-conteneurs.

---

## Tests & CI/CD

### Tests unitaires & d'intégration

```bash
# Lancer tous les tests
make test
# ou
python -m pytest tests/ -v
```

| Suite | Fichier | Couverture |
|-------|---------|-----------|
| API | `tests/test_api.py` | `/health`, `/predict`, `/predict_batch`, `/simulate` |
| Schémas | `tests/test_data.py` | Validation Pydantic (champs requis, contraintes) |
| Modèle | `tests/test_model.py` | Feature engineering (`engineer_features`) |
| Simulation | `tests/test_simulation.py` | Coûts, fractile critique, coefficient optimal, backtest du projet |

### CI/CD GitHub Actions

| Workflow | Déclencheur | Actions |
|----------|------------|---------|
| `ci.yaml` | Push / Pull Request | Install → Lint (Ruff) → Tests (pytest) |
| `cml.yaml` | Push sur `main` | Entraînement → Rapport CML avec métriques |

---

## Commandes Makefile

```bash
make requirements   # Installation des dépendances
make lint           # Contrôle qualité du code (Ruff)
make format         # Formatage automatique du code
make test           # Exécution de la suite de tests pytest
make help           # Liste complète des commandes disponibles
```

---

## Auteur & Licence

Projet de Data Science / MLOps — Prévision de la Demande.
