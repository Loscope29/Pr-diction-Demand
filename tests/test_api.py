import pytest
from fastapi.testclient import TestClient
from api.main import app
from unittest.mock import patch, MagicMock
import numpy as np

client = TestClient(app)

def test_health_endpoint():
    """Test the health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"

@patch("api.main.ml_models")
def test_predict_endpoint(mock_ml_models):
    """Test the single prediction endpoint with a mocked model."""
    # Mocking the pipeline
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([150.5])
    mock_ml_models.get.return_value = mock_model
    
    payload = {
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
    }
    
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    
    assert data["demand_predicted"] == 150.5
    assert data["demand_rounded"] == 150
    assert data["stock_recommendation"] > 0
    assert data["category"] == "Groceries"

def test_simulate_endpoint():
    """Test the business simulation endpoint."""
    payload = {
        "marge_perdue_par_unite": 20.0,
        "cout_stockage_par_unite": 3.0,
        "safety_stock_pct": 0.20,
        "lead_time_jours": 4
    }
    
    response = client.post("/simulate", json=payload)
    assert response.status_code == 200
    data = response.json()
    
    assert "taux_rupture_nouveau" in data
    assert "impact_total_eur" in data
    assert data["params"]["marge_perdue_par_unite"] == 20.0

@patch("api.main.ml_models")
def test_predict_batch_endpoint(mock_ml_models):
    """Test the batch prediction endpoint with a mocked model."""
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([150.5, 200.0])
    mock_ml_models.get.return_value = mock_model
    
    payload = {
        "predictions": [
            {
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
            },
            {
                "date": "2024-06-16",
                "category": "Clothing",
                "region": "South",
                "weather": "Rainy",
                "seasonality": "Winter",
                "discount": 10,
                "epidemic": 1,
                "price_gap": 5.0,
                "demand_lag1": 200.0,
                "demand_lag7": 190.0,
                "demand_lag14": 195.0,
                "demand_roll7_mean": 192.5,
                "demand_roll30_mean": 193.2
            }
        ]
    }
    
    response = client.post("/predict_batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    
    assert data["count"] == 2
    assert len(data["predictions"]) == 2
    assert data["predictions"][0]["demand_predicted"] == 150.5
    assert data["predictions"][1]["demand_predicted"] == 200.0

