"""Simulation de la règle de réapprovisionnement sur les prévisions du backtest.

Compare deux règles de commande appliquées aux mêmes prévisions hors échantillon :

- règle actuelle      : commande = prévision × (1 + stock de sécurité) ;
- règle recommandée   : commande = prévision × k, où k est le quantile
  ``Cu / (Cu + Co)`` du rapport demande / prévision observé sur la période de
  validation qui précède chaque période de test (fractile critique du modèle
  du vendeur de journaux).

Le coût est calculé sur une seule période de commande, ligne par ligne :
``Cu × unités manquantes + Co × unités en trop``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BACKTEST_COLUMNS = ["fold", "split", "Date", "Demand", "forecast"]
VALIDATION, TEST = "validation", "test"
_MIN_FORECAST = 1e-6


def critical_fractile(cout_rupture: float, cout_stockage: float) -> float:
    """Niveau de service optimal : Cu / (Cu + Co)."""
    if cout_rupture <= 0 or cout_stockage <= 0:
        raise ValueError("Les deux coûts unitaires doivent être strictement positifs.")
    return cout_rupture / (cout_rupture + cout_stockage)


def optimal_coefficient(
    demand: np.ndarray, forecast: np.ndarray, cout_rupture: float, cout_stockage: float
) -> float:
    """Coefficient k tel que commander ``prévision × k`` minimise le coût attendu."""
    demand = np.asarray(demand, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    mask = forecast > _MIN_FORECAST
    if not mask.any():
        raise ValueError("Aucune prévision strictement positive pour calibrer le coefficient.")
    ratios = demand[mask] / forecast[mask]
    return float(np.quantile(ratios, critical_fractile(cout_rupture, cout_stockage)))


def production_coefficient(
    backtest: pd.DataFrame, cout_rupture: float, cout_stockage: float
) -> float:
    """Coefficient de commande à appliquer aux prévisions du modèle déployé.

    Calibré sur les erreurs hors échantillon des périodes de test du backtest :
    chaque prévision y a été produite par un modèle entraîné sur l'historique
    antérieur uniquement, comme le sera une prévision en production.
    """
    test = backtest[backtest["split"] == TEST]
    if test.empty:
        raise ValueError("Le backtest ne contient aucune prévision de test.")
    return optimal_coefficient(test["Demand"], test["forecast"], cout_rupture, cout_stockage)


def evaluate_rule(
    demand: np.ndarray,
    forecast: np.ndarray,
    coefficient: float,
    cout_rupture: float,
    cout_stockage: float,
) -> dict:
    """Coûts et taux de rupture de la règle ``commande = prévision × coefficient``."""
    demand = np.asarray(demand, dtype=float)
    order = np.clip(np.asarray(forecast, dtype=float), 0, None) * coefficient
    manquantes = np.maximum(demand - order, 0)
    excedentaires = np.maximum(order - demand, 0)
    cout_rupture_total = float(cout_rupture * manquantes.sum())
    cout_stockage_total = float(cout_stockage * excedentaires.sum())
    return {
        "coefficient": float(coefficient),
        "cout_total_eur": cout_rupture_total + cout_stockage_total,
        "cout_rupture_eur": cout_rupture_total,
        "cout_stockage_eur": cout_stockage_total,
        "taux_rupture_pct": float((demand > order).mean() * 100) if len(demand) else 0.0,
        "unites_manquantes": float(manquantes.sum()),
        "unites_excedentaires": float(excedentaires.sum()),
    }


def _aggregate(parts: list[dict], n_rows: list[int]) -> dict:
    total = {
        key: float(sum(p[key] for p in parts))
        for key in (
            "cout_total_eur",
            "cout_rupture_eur",
            "cout_stockage_eur",
            "unites_manquantes",
            "unites_excedentaires",
        )
    }
    weights = np.asarray(n_rows, dtype=float)
    total["taux_rupture_pct"] = float(
        np.average([p["taux_rupture_pct"] for p in parts], weights=weights)
    )
    total["coefficient"] = float(np.average([p["coefficient"] for p in parts], weights=weights))
    return total


def simulate_policies(
    backtest: pd.DataFrame,
    cout_rupture: float,
    cout_stockage: float,
    safety_stock_pct: float,
) -> dict:
    """Compare la règle actuelle et la règle recommandée sur toutes les périodes de test."""
    missing = set(BACKTEST_COLUMNS) - set(backtest.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans le backtest : {sorted(missing)}")

    coefficient_actuel = 1.0 + safety_stock_pct
    folds, actuel_parts, recommande_parts, n_rows = [], [], [], []

    for fold, data in backtest.groupby("fold", sort=True):
        val = data[data["split"] == VALIDATION]
        test = data[data["split"] == TEST]
        if val.empty or test.empty:
            continue

        k = optimal_coefficient(val["Demand"], val["forecast"], cout_rupture, cout_stockage)
        actuel = evaluate_rule(
            test["Demand"], test["forecast"], coefficient_actuel, cout_rupture, cout_stockage
        )
        recommande = evaluate_rule(
            test["Demand"], test["forecast"], k, cout_rupture, cout_stockage
        )

        dates = pd.to_datetime(test["Date"])
        folds.append(
            {
                "fold": int(fold),
                "test_start": dates.min().strftime("%Y-%m-%d"),
                "test_end": dates.max().strftime("%Y-%m-%d"),
                "coefficient_recommande": k,
                "taux_rupture_actuel_pct": actuel["taux_rupture_pct"],
                "taux_rupture_recommande_pct": recommande["taux_rupture_pct"],
                "cout_actuel_eur": actuel["cout_total_eur"],
                "cout_recommande_eur": recommande["cout_total_eur"],
            }
        )
        actuel_parts.append(actuel)
        recommande_parts.append(recommande)
        n_rows.append(len(test))

    if not folds:
        raise ValueError("Le backtest ne contient aucune période exploitable.")

    actuel_total = _aggregate(actuel_parts, n_rows)
    recommande_total = _aggregate(recommande_parts, n_rows)
    economie = actuel_total["cout_total_eur"] - recommande_total["cout_total_eur"]
    test_dates = pd.to_datetime(backtest.loc[backtest["split"] == TEST, "Date"])

    return {
        "niveau_service_cible": critical_fractile(cout_rupture, cout_stockage),
        "coefficient_actuel": coefficient_actuel,
        "coefficient_recommande": recommande_total["coefficient"],
        "regle_actuelle": actuel_total,
        "regle_recommandee": recommande_total,
        "economie_eur": economie,
        "economie_pct": economie / actuel_total["cout_total_eur"] * 100
        if actuel_total["cout_total_eur"] > 0
        else 0.0,
        "fold_results": folds,
        "periode_jours": int(test_dates.dt.normalize().nunique()),
        "nombre_lignes": int(sum(n_rows)),
    }


def load_backtest(path: Path) -> pd.DataFrame:
    """Charge les prévisions du backtest exportées par ``train_pipeline.py``."""
    df = pd.read_csv(path, parse_dates=["Date"])
    missing = set(BACKTEST_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans {path} : {sorted(missing)}")
    return df
