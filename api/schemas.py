"""
Schémas Pydantic pour la validation des données de l'API de prévision de la demande.
Modèle : xgboost_demand_forecast.joblib (notebook 7 - Backtesting)
Features : 33 colonnes (Promotion exclue)
"""

from datetime import date as dt_date
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ─────────────────────────────────────────────
# Constantes métier
# ─────────────────────────────────────────────
CATEGORIES = ["Clothing", "Electronics", "Furniture", "Groceries", "Toys"]
REGIONS = ["East", "North", "South", "West"]
WEATHER_CONDITIONS = ["Cloudy", "Rainy", "Snowy", "Sunny"]
SEASONALITIES = ["Autumn", "Spring", "Summer", "Winter"]


# ─────────────────────────────────────────────
# Schémas d'entrée
# ─────────────────────────────────────────────
class PredictionRequest(BaseModel):
    """Entrée pour une prédiction unitaire de demande."""

    # ── Identification du segment ──
    date: dt_date = Field(..., description="Date de la prévision (YYYY-MM-DD)")
    category: Literal["Clothing", "Electronics", "Furniture", "Groceries", "Toys"] = Field(
        ..., description="Catégorie de produit"
    )
    region: Literal["East", "North", "South", "West"] = Field(
        ..., description="Région géographique"
    )

    # ── Variables contextuelles ──
    weather: Literal["Cloudy", "Rainy", "Snowy", "Sunny"] = Field(
        ..., description="Conditions météo"
    )
    seasonality: Literal["Autumn", "Spring", "Summer", "Winter"] = Field(
        ..., description="Saison"
    )
    discount: int = Field(
        ..., ge=0, le=100, description="Remise en % (0-100)"
    )
    epidemic: int = Field(
        ..., ge=0, le=1, description="Indicateur épidémie (0=Non, 1=Oui)"
    )
    price_gap: float = Field(
        ..., description="Écart de prix (positif = au-dessus du marché)"
    )

    # ── Features temporelles (historique demande) ──
    demand_lag1: float = Field(
        ..., gt=0, description="Demande il y a 1 jour (doit être > 0)"
    )
    demand_lag7: float = Field(
        ..., gt=0, description="Demande il y a 7 jours (doit être > 0)"
    )
    demand_lag14: float = Field(
        ..., gt=0, description="Demande il y a 14 jours (doit être > 0)"
    )
    demand_roll7_mean: float = Field(
        ..., gt=0, description="Moyenne mobile 7 jours (doit être > 0)"
    )
    demand_roll30_mean: float = Field(
        ..., gt=0, description="Moyenne mobile 30 jours (doit être > 0)"
    )

    @field_validator("demand_lag1", "demand_lag7", "demand_lag14",
                     "demand_roll7_mean", "demand_roll30_mean", mode="before")
    @classmethod
    def check_positive(cls, v):
        if v <= 0:
            raise ValueError("Les valeurs de demande historique doivent être positives.")
        return float(v)

    model_config = {
        "json_schema_extra": {
            "example": {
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
            }
        }
    }


class BatchPredictionRequest(BaseModel):
    """Entrée pour des prédictions en lot."""
    predictions: List[PredictionRequest] = Field(
        ..., min_length=1, max_length=1000,
        description="Liste de requêtes (1-1000)"
    )


# ─────────────────────────────────────────────
# Schémas de sortie
# ─────────────────────────────────────────────
class PredictionResponse(BaseModel):
    """Résultat d'une prédiction de demande."""

    demand_predicted: float = Field(..., description="Demande prévue (unités)")
    demand_rounded: int = Field(..., description="Demande prévue arrondie")

    # Recommandation stock
    stock_recommendation: float = Field(
        ..., description="Quantité à commander (avec safety stock 20%)"
    )
    lead_time_days: int = Field(default=3, description="Lead time réapprovisionnement (jours)")
    safety_stock_pct: float = Field(default=0.20, description="Stock de sécurité (%)")

    # Métadonnées
    model_version: str = Field(default="xgboost_demand_forecast_v1")
    category: str
    region: str
    date: str


class BatchPredictionResponse(BaseModel):
    """Résultats de prédictions en lot."""
    predictions: List[PredictionResponse]
    count: int


# ─────────────────────────────────────────────
# Simulation business
# ─────────────────────────────────────────────
class SimulationParameters(BaseModel):
    """Paramètres financiers pour la simulation d'impact business."""

    marge_perdue_par_unite: float = Field(
        default=15.0, gt=0,
        description="Marge perdue par unité en rupture (EUR)"
    )
    cout_stockage_par_unite: float = Field(
        default=2.0, gt=0,
        description="Coût de stockage par unité excédentaire (EUR)"
    )
    safety_stock_pct: float = Field(
        default=0.20, ge=0.0, le=1.0,
        description="Stock de sécurité (0.0 à 1.0)"
    )
    lead_time_jours: int = Field(
        default=3, ge=1, le=30,
        description="Lead time réapprovisionnement (jours)"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "marge_perdue_par_unite": 15.0,
                "cout_stockage_par_unite": 2.0,
                "safety_stock_pct": 0.20,
                "lead_time_jours": 3,
            }
        }
    }


class FoldResult(BaseModel):
    """Résultat d'un fold de backtesting."""
    fold: int
    test_start: str
    test_end: str
    taux_rupture_ancien: float
    taux_rupture_nouveau: float
    taux_surstock_ancien: float
    taux_surstock_nouveau: float
    unites_manquantes_ancien: float
    unites_manquantes_nouveau: float
    unites_excedentaires_ancien: float
    unites_excedentaires_nouveau: float


class SimulationResponse(BaseModel):
    """Résultat de la simulation d'impact business."""

    # Résultats par fold
    fold_results: List[FoldResult]

    # Synthèse globale
    taux_rupture_ancien: float
    taux_rupture_nouveau: float
    reduction_taux_rupture: float

    taux_surstock_ancien: float
    taux_surstock_nouveau: float
    reduction_taux_surstock: float

    unites_rupture_evitees: float
    unites_surstock_evitees: float

    # Impact financier
    impact_rupture_eur: float
    impact_surstock_eur: float
    impact_total_eur: float

    # Paramètres utilisés
    params: SimulationParameters

    # Pitch auto-généré
    pitch: str


# ─────────────────────────────────────────────
# Santé / Info
# ─────────────────────────────────────────────
class HealthResponse(BaseModel):
    status: str = "ok"
    model_loaded: bool
    model_name: str
    n_features: int


class ModelInfoResponse(BaseModel):
    model_name: str
    n_features: int
    feature_names: List[str]
    metrics: dict
    training_period: str
    target_variable: str
