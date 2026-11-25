from unittest.mock import MagicMock, patch

from api.main import app
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

client = TestClient(app)

def test_health_endpoint():
    """Test the health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"

PAYLOAD = {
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


def _mock_model(predictions):
    model = MagicMock()
    model.predict.return_value = np.array(predictions)
    return model


def test_predict_endpoint():
    """La quantité à commander est la prévision × le coefficient issu des coûts."""
    models = {"demand_pipeline": _mock_model([150.5]), "backtest": _synthetic_backtest()}
    with patch.dict("api.main.ml_models", models):
        response = client.post("/predict", json=PAYLOAD)
    assert response.status_code == 200
    data = response.json()

    assert data["demand_predicted"] == 150.5
    assert data["demand_rounded"] == 150
    assert data["category"] == "Groceries"
    assert data["cout_rupture_par_unite"] == 15.0  # valeur par défaut
    assert data["niveau_service_cible"] == pytest.approx(15 / 17)
    assert data["coefficient_commande"] > 1
    assert data["quantite_a_commander"] == pytest.approx(150.5 * data["coefficient_commande"])


def test_predict_quantity_depends_on_costs():
    """Une rupture plus coûteuse doit conduire à commander davantage."""
    models = {"demand_pipeline": _mock_model([150.5]), "backtest": _synthetic_backtest()}
    with patch.dict("api.main.ml_models", models):
        cheap = client.post("/predict", json={**PAYLOAD, "cout_rupture_par_unite": 2.0}).json()
        costly = client.post("/predict", json={**PAYLOAD, "cout_rupture_par_unite": 30.0}).json()
    assert costly["quantite_a_commander"] > cheap["quantite_a_commander"]


def test_predict_rejects_invalid_costs():
    response = client.post("/predict", json={**PAYLOAD, "cout_stockage_par_unite": 0})
    assert response.status_code == 422


def test_predict_without_backtest_returns_503():
    models = {"demand_pipeline": _mock_model([150.5]), "backtest": None}
    with patch.dict("api.main.ml_models", models):
        response = client.post("/predict", json=PAYLOAD)
    assert response.status_code == 503

def _synthetic_backtest(n_per_split: int = 200) -> pd.DataFrame:
    """Backtest synthétique : demande = prévision × bruit, sur 2 périodes."""
    rng = np.random.default_rng(0)
    parts = []
    for fold, start in [(1, "2023-01-01"), (2, "2023-04-01")]:
        for split in ("validation", "test"):
            forecast = rng.uniform(80, 120, n_per_split)
            parts.append(pd.DataFrame({
                "fold": fold,
                "split": split,
                "Date": pd.date_range(start, periods=n_per_split, freq="D"),
                "Demand": forecast * rng.lognormal(0, 0.3, n_per_split),
                "forecast": forecast,
            }))
    return pd.concat(parts, ignore_index=True)


def test_simulate_endpoint():
    """La simulation est recalculée à partir du backtest et des paramètres reçus."""
    payload = {
        "marge_perdue_par_unite": 20.0,
        "cout_stockage_par_unite": 3.0,
        "safety_stock_pct": 0.20,
    }
    with patch.dict("api.main.ml_models", {"backtest": _synthetic_backtest()}):
        response = client.post("/simulate", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert data["params"]["marge_perdue_par_unite"] == 20.0
    assert data["coefficient_actuel"] == pytest.approx(1.20)
    assert data["niveau_service_cible"] == pytest.approx(20 / 23)
    assert len(data["fold_results"]) == 2
    # La règle recommandée minimise le coût attendu : elle ne doit pas faire pire ici
    assert data["regle_recommandee"]["cout_total_eur"] <= data["regle_actuelle"]["cout_total_eur"]
    assert data["economie_eur"] == pytest.approx(
        data["regle_actuelle"]["cout_total_eur"] - data["regle_recommandee"]["cout_total_eur"]
    )


def test_simulate_depends_on_costs():
    """Des coûts différents doivent produire un coefficient recommandé différent."""
    with patch.dict("api.main.ml_models", {"backtest": _synthetic_backtest()}):
        low = client.post("/simulate", json={"marge_perdue_par_unite": 2.0,
                                             "cout_stockage_par_unite": 2.0}).json()
        high = client.post("/simulate", json={"marge_perdue_par_unite": 20.0,
                                              "cout_stockage_par_unite": 2.0}).json()
    assert high["coefficient_recommande"] > low["coefficient_recommande"]
    assert high["regle_recommandee"]["taux_rupture_pct"] < low["regle_recommandee"]["taux_rupture_pct"]


def test_simulate_without_backtest_returns_503():
    """Sans artefact de backtest, l'endpoint refuse au lieu de renvoyer des valeurs fixes."""
    with patch.dict("api.main.ml_models", {"backtest": None}):
        response = client.post("/simulate", json={})
    assert response.status_code == 503


def test_predict_batch_endpoint():
    """En lot, chaque ligne utilise ses propres coûts unitaires."""
    second = {**PAYLOAD, "date": "2024-06-16", "category": "Clothing", "region": "South",
              "cout_rupture_par_unite": 40.0, "cout_stockage_par_unite": 2.0}
    models = {"demand_pipeline": _mock_model([150.5, 200.0]), "backtest": _synthetic_backtest()}
    with patch.dict("api.main.ml_models", models):
        response = client.post("/predict_batch", json={"predictions": [PAYLOAD, second]})
    assert response.status_code == 200
    data = response.json()

    assert data["count"] == 2
    first, other = data["predictions"]
    assert first["demand_predicted"] == 150.5
    assert other["demand_predicted"] == 200.0
    assert other["category"] == "Clothing"
    assert other["coefficient_commande"] > first["coefficient_commande"]
    assert other["quantite_a_commander"] == pytest.approx(200.0 * other["coefficient_commande"])
