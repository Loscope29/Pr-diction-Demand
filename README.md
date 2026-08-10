# 🔮 Demand Prediction — MLOps Pipeline

> Prévision de la demande par segment (catégorie × région) à l'aide d'un pipeline XGBoost industrialisé — exposé via une API REST FastAPI et visualisé dans un dashboard Streamlit.

---

## 📋 Table des matières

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

Le modèle vise à **réduire ces deux taux simultanément** en produisant une prévision journalière fiable par segment, accompagnée d'une recommandation de réapprovisionnement (safety stock 20%, lead time 3 jours).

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
│   └── worflows/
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
│   └── modeling/
│       └── train_pipeline.py  # Entraînement du pipeline ML
├── models/
│   ├── xgboost_demand_forecast.joblib  # Pipeline sérialisé
│   └── metrics.json                    # Métriques Walk-Forward
├── notebooks/               # Notebooks de recherche (numérotés)
├── streamlit_app/
│   └── app.py               # Dashboard Streamlit
├── tests/
│   ├── test_api.py          # Tests endpoints FastAPI
│   ├── test_data.py         # Tests schémas Pydantic
│   └── test_model.py        # Tests feature engineering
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

### Impact Métier (Simulation)

- Réduction du taux de rupture : **3.2% → 1.9%**
- Réduction du surstock : **15.6% → 12.1%**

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
| `POST` | `/predict` | Prédiction unitaire + recommandation de stock |
| `POST` | `/predict_batch` | Prédiction en lot (liste de requêtes) |
| `POST` | `/simulate` | Simulation de l'impact financier |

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
    "demand_roll30_mean": 119.2
  }'
```

**Réponse :**
```json
{
  "demand_predicted": 118.73,
  "demand_rounded": 119,
  "stock_recommendation": 571.4,
  "lead_time_days": 3,
  "safety_stock_pct": 0.2,
  "category": "Groceries",
  "region": "North",
  "date": "2024-06-15"
}
```

### Exemple `/predict_batch`

```bash
curl -X POST http://localhost:8000/predict_batch \
  -H "Content-Type: application/json" \
  -d '{"predictions": [<requête1>, <requête2>, ...]}'
```

---

## Dashboard Streamlit

Le dashboard est organisé en 3 pages :

| Page | Contenu |
|------|---------|
| 🏠 **Tableau de Bord** | KPIs métier (réduction ruptures/surstocks, impact financier) |
| 🔮 **Prévision de Demande** | Prédiction unitaire + prédiction en lot via upload CSV |
| 💼 **Simulateur Financier** | Simulation paramétrique de l'impact en euros |

### Prédiction en lot (CSV)

Uploadez un fichier CSV avec les colonnes :

```
date, category, region, weather, seasonality, discount, epidemic,
price_gap, demand_lag1, demand_lag7, demand_lag14,
demand_roll7_mean, demand_roll30_mean
```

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
