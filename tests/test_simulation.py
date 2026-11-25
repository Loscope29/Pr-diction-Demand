from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from demand_prediction.simulation import (
    critical_fractile,
    evaluate_rule,
    load_backtest,
    optimal_coefficient,
    simulate_policies,
)

BACKTEST_PATH = Path(__file__).resolve().parents[1] / "models" / "backtest_predictions.csv"


def test_critical_fractile():
    assert critical_fractile(15, 2) == pytest.approx(15 / 17)
    with pytest.raises(ValueError):
        critical_fractile(0, 2)


def test_evaluate_rule_costs():
    demand = np.array([10.0, 10.0])
    forecast = np.array([10.0, 10.0])
    # Commande 12 : 2 unités en trop par ligne, aucune rupture
    res = evaluate_rule(demand, forecast, 1.2, cout_rupture=15, cout_stockage=2)
    assert res["unites_excedentaires"] == pytest.approx(4.0)
    assert res["unites_manquantes"] == 0
    assert res["cout_total_eur"] == pytest.approx(8.0)
    assert res["taux_rupture_pct"] == 0

    # Commande 8 : 2 unités manquantes par ligne
    res = evaluate_rule(demand, forecast, 0.8, cout_rupture=15, cout_stockage=2)
    assert res["cout_total_eur"] == pytest.approx(60.0)
    assert res["taux_rupture_pct"] == 100


def test_optimal_coefficient_is_quantile_of_ratios():
    forecast = np.full(5, 100.0)
    demand = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    # Coûts égaux -> médiane du rapport demande / prévision
    assert optimal_coefficient(demand, forecast, 1, 1) == pytest.approx(1.0)


def test_optimal_coefficient_beats_other_coefficients_in_sample():
    rng = np.random.default_rng(1)
    forecast = rng.uniform(50, 150, 5000)
    demand = forecast * rng.lognormal(0, 0.3, 5000)
    k = optimal_coefficient(demand, forecast, 15, 2)
    best = evaluate_rule(demand, forecast, k, 15, 2)["cout_total_eur"]
    for other in (k - 0.1, k + 0.1, 1.0, 1.2):
        assert best <= evaluate_rule(demand, forecast, other, 15, 2)["cout_total_eur"]


@pytest.mark.skipif(not BACKTEST_PATH.exists(), reason="artefact de backtest absent")
def test_simulation_on_project_backtest():
    """Sur le backtest du projet, la règle ×1,20 est trop prudente pour des coûts 15 € / 2 €."""
    backtest = load_backtest(BACKTEST_PATH)
    assert set(backtest["split"]) == {"validation", "test"}
    res = simulate_policies(backtest, cout_rupture=15, cout_stockage=2, safety_stock_pct=0.20)
    assert res["periode_jours"] == 360
    assert 1.3 < res["coefficient_recommande"] < 1.5
    assert res["economie_pct"] > 5
    assert res["regle_recommandee"]["taux_rupture_pct"] < res["regle_actuelle"]["taux_rupture_pct"]


def test_simulate_policies_rejects_missing_columns():
    with pytest.raises(ValueError):
        simulate_policies(pd.DataFrame({"fold": [1]}), 15, 2, 0.2)


@pytest.mark.skipif(not BACKTEST_PATH.exists(), reason="artefact de backtest absent")
def test_production_coefficient_on_project_backtest():
    """Le coefficient servi par /predict croît avec le coût relatif de la rupture."""
    from demand_prediction.simulation import production_coefficient

    backtest = load_backtest(BACKTEST_PATH)
    k_equal = production_coefficient(backtest, 1, 1)
    k_study = production_coefficient(backtest, 15, 2)
    assert 0.9 < k_equal < 1.1  # coûts égaux : la médiane, proche de la prévision
    assert 1.3 < k_study < 1.5
