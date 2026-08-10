import pytest
from pydantic import ValidationError
from datetime import date
from api.schemas import PredictionRequest, SimulationParameters

def test_prediction_request_valid():
    """Test valid PredictionRequest."""
    req = PredictionRequest(
        date=date(2024, 6, 15),
        category="Groceries",
        region="North",
        weather="Sunny",
        seasonality="Summer",
        discount=5,
        epidemic=0,
        price_gap=-2.5,
        demand_lag1=120.0,
        demand_lag7=115.0,
        demand_lag14=118.0,
        demand_roll7_mean=117.5,
        demand_roll30_mean=119.2
    )
    assert req.category == "Groceries"
    assert req.demand_lag1 == 120.0

def test_prediction_request_invalid_lags():
    """Test that negative lags raise a ValidationError."""
    with pytest.raises(ValidationError):
        PredictionRequest(
            date=date(2024, 6, 15),
            category="Groceries",
            region="North",
            weather="Sunny",
            seasonality="Summer",
            discount=5,
            epidemic=0,
            price_gap=-2.5,
            demand_lag1=-10.0, # Invalid
            demand_lag7=115.0,
            demand_lag14=118.0,
            demand_roll7_mean=117.5,
            demand_roll30_mean=119.2
        )

def test_prediction_request_invalid_category():
    """Test that an invalid category is rejected."""
    with pytest.raises(ValidationError):
        PredictionRequest(
            date=date(2024, 6, 15),
            category="Cars", # Invalid category
            region="North",
            weather="Sunny",
            seasonality="Summer",
            discount=5,
            epidemic=0,
            price_gap=-2.5,
            demand_lag1=10.0,
            demand_lag7=115.0,
            demand_lag14=118.0,
            demand_roll7_mean=117.5,
            demand_roll30_mean=119.2
        )

def test_simulation_parameters_defaults():
    """Test default values for SimulationParameters."""
    params = SimulationParameters()
    assert params.marge_perdue_par_unite == 15.0
    assert params.safety_stock_pct == 0.20

def test_simulation_parameters_invalid():
    """Test constraints on SimulationParameters."""
    with pytest.raises(ValidationError):
        SimulationParameters(safety_stock_pct=1.5) # Must be <= 1.0
