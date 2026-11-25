import json
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Any

import pandas as pd
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
    SimulationParameters,
    SimulationResponse,
)
from demand_prediction.simulation import (
    critical_fractile,
    load_backtest,
    production_coefficient,
    simulate_policies,
)

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "xgboost_demand_forecast.joblib"
METRICS_PATH = Path(__file__).resolve().parents[1] / "models" / "metrics.json"
BACKTEST_PATH = Path(__file__).resolve().parents[1] / "models" / "backtest_predictions.csv"

# Global dictionary to hold the loaded model
ml_models: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the machine learning model
    logger.info(f"Loading model from {MODEL_PATH}...")
    if MODEL_PATH.exists():
        try:
            with MODEL_PATH.open("rb") as f:
                ml_models["demand_pipeline"] = pickle.load(f)
            logger.info("Successfully loaded ML model pipeline.")
        except Exception as e:
            logger.error(f"Error loading model artifact: {e}")
            ml_models["demand_pipeline"] = None
    else:
        logger.error(f"Model artifact not found at {MODEL_PATH}")
        ml_models["demand_pipeline"] = None

    # Prévisions hors échantillon du backtest, utilisées par /simulate
    if BACKTEST_PATH.exists():
        try:
            ml_models["backtest"] = load_backtest(BACKTEST_PATH)
            logger.info(f"Backtest chargé depuis {BACKTEST_PATH}")
        except Exception as e:
            logger.error(f"Error loading backtest artifact: {e}")
            ml_models["backtest"] = None
    else:
        logger.error(f"Backtest artifact not found at {BACKTEST_PATH}")
        ml_models["backtest"] = None

    yield
    # Clean up the ML models and release the resources
    ml_models.clear()


app = FastAPI(
    title="Demand Prediction API",
    description="""
    ## Service MLOps de Prédiction de la Demande
    Cette API expose un modèle **XGBoost** optimisé par Optuna pour prédire la demande future d'un produit ou service.

    ### Fonctionnalités principales :
    - **Validation stricte** des données d'entrée avec Pydantic v2.
    - **Inférence à l'unité (`/predict`) et par lot (`/predict_batch`)**.
    - **Indicateurs métier** et recommandations de stock.
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Info"])
def root():
    return {
        "service": "Demand Prediction API",
        "status": "online",
        "documentation": "/docs",
        "health_check": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["Info"])
def health_check():
    """Vérifie l'état de santé de l'API et du modèle chargé."""
    model = ml_models.get("demand_pipeline")
    return HealthResponse(
        status="online",
        model_loaded=model is not None,
        model_name="xgboost_demand_forecast.joblib" if model else "N/A",
        n_features=33 if model else 0
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Info"])
def model_info():
    """Renvoie les métadonnées du modèle."""
    metrics = {"mae": 0.0, "rmse": 0.0}
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r") as f:
            metrics = json.load(f)
            
    return ModelInfoResponse(
        model_name="xgboost_demand_forecast.joblib",
        n_features=33,
        feature_names=[
            "Discount", "Epidemic", "Price_gap", 
            "Demand_lag1", "Demand_lag7", "Demand_lag14", 
            "Demand_roll7_mean", "Demand_roll30_mean",
            "Category", "Region", "Weather Condition", "Seasonality"
        ],
        metrics=metrics,
        training_period="2022-2024",
        target_variable="Demand"
    )


def _prepare_dataframe(req: PredictionRequest) -> pd.DataFrame:
    """
    Transforme une PredictionRequest en DataFrame pandas.
    Seules les colonnes attendues par le ColumnTransformer sont incluses.
    CATEGORICAL: Category, Region, Weather Condition, Seasonality
    NUMERIC: Discount, Epidemic, Price_gap, Demand_lag1..14, roll7/30
    """
    return pd.DataFrame([{
        # Catégorielles — OneHotEncoder les transforme
        "Category": req.category,
        "Region": req.region,
        "Weather Condition": req.weather,
        "Seasonality": req.seasonality,
        # Numériques — passthrough
        "Discount": float(req.discount),
        "Epidemic": float(req.epidemic),
        "Price_gap": float(req.price_gap),
        "Demand_lag1": float(req.demand_lag1),
        "Demand_lag7": float(req.demand_lag7),
        "Demand_lag14": float(req.demand_lag14),
        "Demand_roll7_mean": float(req.demand_roll7_mean),
        "Demand_roll30_mean": float(req.demand_roll30_mean),
    }])


def _order_rule(cout_rupture: float, cout_stockage: float) -> tuple[float, float]:
    """Coefficient de commande et niveau de service visé pour un couple de coûts."""
    backtest = ml_models.get("backtest")
    if backtest is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Backtest artifact is not loaded (run demand_prediction/modeling/train_pipeline.py).",
        )
    return (
        production_coefficient(backtest, cout_rupture, cout_stockage),
        critical_fractile(cout_rupture, cout_stockage),
    )


def _build_response(req: PredictionRequest, prediction: float, rule: tuple[float, float]) -> PredictionResponse:
    coefficient, niveau_service = rule
    return PredictionResponse(
        demand_predicted=float(prediction),
        demand_rounded=int(round(prediction)),
        quantite_a_commander=max(float(prediction), 0.0) * coefficient,
        coefficient_commande=coefficient,
        niveau_service_cible=niveau_service,
        cout_rupture_par_unite=req.cout_rupture_par_unite,
        cout_stockage_par_unite=req.cout_stockage_par_unite,
        category=req.category,
        region=req.region,
        date=req.date.strftime("%Y-%m-%d"),
    )


def _get_model():
    model = ml_models.get("demand_pipeline")
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded."
        )
    return model


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(request: PredictionRequest) -> PredictionResponse:
    """
    Prédiction de la demande et quantité à commander.

    La quantité à commander est la prévision multipliée par le coefficient qui
    minimise le coût attendu compte tenu des deux coûts unitaires de la requête
    (quantile ``Cu / (Cu + Co)`` des erreurs hors échantillon du backtest).
    """
    model = _get_model()
    rule = _order_rule(request.cout_rupture_par_unite, request.cout_stockage_par_unite)

    try:
        prediction = model.predict(_prepare_dataframe(request))[0]
        return _build_response(request, prediction, rule)
    except Exception as e:
        logger.error(f"Error during prediction: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred during prediction: {str(e)}"
        )


@app.post("/predict_batch", response_model=BatchPredictionResponse, tags=["Prediction"])
def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """
    Prédiction en lot. Chaque ligne peut porter ses propres coûts unitaires.
    """
    model = _get_model()
    rules = {
        costs: _order_rule(*costs)
        for costs in {
            (req.cout_rupture_par_unite, req.cout_stockage_par_unite) for req in request.predictions
        }
    }

    try:
        input_data = pd.concat(
            [_prepare_dataframe(req) for req in request.predictions], ignore_index=True
        )
        predictions = model.predict(input_data)
        responses = [
            _build_response(
                req, pred, rules[(req.cout_rupture_par_unite, req.cout_stockage_par_unite)]
            )
            for req, pred in zip(request.predictions, predictions)
        ]
        return BatchPredictionResponse(predictions=responses, count=len(responses))
    except Exception as e:
        logger.error(f"Error during batch prediction: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred during batch prediction: {str(e)}"
        )


def _fr(value: float, decimals: int) -> str:
    """Nombre au format français (virgule décimale)."""
    return f"{value:.{decimals}f}".replace(".", ",")


@app.post("/simulate", response_model=SimulationResponse, tags=["Business"])
def simulate(params: SimulationParameters) -> SimulationResponse:
    """
    Compare la règle de commande actuelle et la règle recommandée.

    Les deux règles sont appliquées aux prévisions hors échantillon du backtest
    (4 périodes de 90 jours). La règle recommandée commande la prévision
    multipliée par le quantile ``Cu / (Cu + Co)`` du rapport demande / prévision,
    calibré sur les 60 jours qui précèdent chaque période de test.
    """
    backtest = ml_models.get("backtest")
    if backtest is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Backtest artifact is not loaded (run demand_prediction/modeling/train_pipeline.py).",
        )

    result = simulate_policies(
        backtest,
        cout_rupture=params.marge_perdue_par_unite,
        cout_stockage=params.cout_stockage_par_unite,
        safety_stock_pct=params.safety_stock_pct,
    )
    actuelle, recommandee = result["regle_actuelle"], result["regle_recommandee"]

    if result["economie_eur"] > 0:
        conclusion = (
            f"Commander la prévision × {_fr(result['coefficient_recommande'], 2)} au lieu de "
            f"× {_fr(result['coefficient_actuel'], 2)} réduit le coût total de "
            f"{_fr(result['economie_pct'], 1)} %"
        )
    else:
        conclusion = (
            f"La règle actuelle (× {_fr(result['coefficient_actuel'], 2)}) est déjà proche de l'optimum "
            f"(× {_fr(result['coefficient_recommande'], 2)})"
        )
    synthese = (
        f"{conclusion} sur {result['periode_jours']} jours de test. "
        f"Taux de rupture : {_fr(actuelle['taux_rupture_pct'], 1)} % avec la règle actuelle, "
        f"{_fr(recommandee['taux_rupture_pct'], 1)} % avec la règle recommandée "
        f"(niveau de service visé : {_fr(result['niveau_service_cible'] * 100, 1)} %)."
    )
    avertissement = (
        "Simulation sur un historique passé, une période de commande à la fois. "
        "Les montants dépendent entièrement des coûts unitaires saisis : seuls les écarts "
        "relatifs entre règles sont exploitables tant que ces coûts ne sont pas validés."
    )

    return SimulationResponse(**result, params=params, synthese=synthese, avertissement=avertissement)
