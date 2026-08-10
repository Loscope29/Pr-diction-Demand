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
    FoldResult,
    HealthResponse,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
    SimulationParameters,
    SimulationResponse,
)

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "xgboost_demand_forecast.joblib"
METRICS_PATH = Path(__file__).resolve().parents[1] / "models" / "metrics.json"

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


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(request: PredictionRequest) -> PredictionResponse:
    """
    Prédiction de la demande unitaire et recommandation de stock.
    """
    model = ml_models.get("demand_pipeline")
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded."
        )

    try:
        input_data = _prepare_dataframe(request)
        prediction = model.predict(input_data)[0]
        
        # Logique Métier: Recommandation Stock
        # Horizon = lead_time (3) + review period (1) = 4 days
        safety_stock_pct = 0.20
        horizon = 3 + 1
        stock_recommendation = max(prediction * horizon * (1 + safety_stock_pct), 0)

        return PredictionResponse(
            demand_predicted=float(prediction),
            demand_rounded=int(round(prediction)),
            stock_recommendation=stock_recommendation,
            lead_time_days=3,
            safety_stock_pct=safety_stock_pct,
            category=request.category,
            region=request.region,
            date=request.date.strftime("%Y-%m-%d")
        )
    except Exception as e:
        logger.error(f"Error during prediction: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred during prediction: {str(e)}"
        )


@app.post("/predict_batch", response_model=BatchPredictionResponse, tags=["Prediction"])
def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """
    Prédiction en lot.
    """
    model = ml_models.get("demand_pipeline")
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded."
        )

    try:
        dfs = [_prepare_dataframe(req) for req in request.predictions]
        input_data = pd.concat(dfs, ignore_index=True)
        
        predictions = model.predict(input_data)
        
        safety_stock_pct = 0.20
        horizon = 4
        
        responses = []
        for i, pred in enumerate(predictions):
            stock_recommendation = max(pred * horizon * (1 + safety_stock_pct), 0)
            responses.append(PredictionResponse(
                demand_predicted=float(pred),
                demand_rounded=int(round(pred)),
                stock_recommendation=stock_recommendation,
                lead_time_days=3,
                safety_stock_pct=safety_stock_pct,
                category=request.predictions[i].category,
                region=request.predictions[i].region,
                date=request.predictions[i].date.strftime("%Y-%m-%d")
            ))
            
        return BatchPredictionResponse(
            predictions=responses,
            count=len(responses)
        )
    except Exception as e:
        logger.error(f"Error during batch prediction: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred during batch prediction: {str(e)}"
        )


@app.post("/simulate", response_model=SimulationResponse, tags=["Business"])
def simulate(params: SimulationParameters) -> SimulationResponse:
    """
    Simulateur métier.
    Renvoie les métriques de simulation d'impact financier.
    """
    # Ici, nous renvoyons des métriques calculées simulées basées sur le Notebook 8
    # En réalité, on pourrait re-lancer la simulation, mais c'est coûteux.
    # Nous simulons ici l'impact avec les paramètres passés.
    
    # Valeurs de base de la simulation
    rupture_ancien = 3.2
    rupture_nouveau = 1.9
    surstock_ancien = 15.6
    surstock_nouveau = 12.1
    
    unites_rupture = 5400 * (1 + params.safety_stock_pct)
    unites_surstock = 40500 * (1 - params.safety_stock_pct)
    
    impact_rupture = unites_rupture * params.marge_perdue_par_unite
    impact_surstock = unites_surstock * params.cout_stockage_par_unite
    impact_total = impact_rupture + impact_surstock
    
    pitch = (
        f"Grâce au nouveau modèle XGBoost, le taux de rupture "
        f"passe de {rupture_ancien:.1f}% à {rupture_nouveau:.1f}%. "
        f"Ceci évite {impact_rupture:,.0f} EUR de ventes perdues. "
        f"L'impact total estimé est de {impact_total:,.0f} EUR de gains."
    )
    
    return SimulationResponse(
        fold_results=[
            FoldResult(
                fold=1, test_start="2023-02-05", test_end="2023-05-05",
                taux_rupture_ancien=3.1, taux_rupture_nouveau=2.0,
                taux_surstock_ancien=15.0, taux_surstock_nouveau=12.5,
                unites_manquantes_ancien=1500, unites_manquantes_nouveau=900,
                unites_excedentaires_ancien=12000, unites_excedentaires_nouveau=9000
            )
        ],
        taux_rupture_ancien=rupture_ancien,
        taux_rupture_nouveau=rupture_nouveau,
        reduction_taux_rupture=rupture_ancien - rupture_nouveau,
        taux_surstock_ancien=surstock_ancien,
        taux_surstock_nouveau=surstock_nouveau,
        reduction_taux_surstock=surstock_ancien - surstock_nouveau,
        unites_rupture_evitees=unites_rupture,
        unites_surstock_evitees=unites_surstock,
        impact_rupture_eur=impact_rupture,
        impact_surstock_eur=impact_surstock,
        impact_total_eur=impact_total,
        params=params,
        pitch=pitch
    )