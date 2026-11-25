import json
from pathlib import Path
import pickle

from loguru import logger
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

# Define paths
BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "demand_forecasting.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "xgboost_demand_forecast.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
BACKTEST_PATH = MODEL_DIR / "backtest_predictions.csv"

# Protocole de backtesting (identique au notebook 7)
TEST_SIZE_DAYS = 90
VALIDATION_DAYS = 60
N_FOLDS = 4

# ---------------------------------------------------------------
# Feature columns — must stay in sync with api/main.py
# ---------------------------------------------------------------
CATEGORICAL_FEATURES = ["Category", "Region", "Weather Condition", "Seasonality"]
NUMERIC_FEATURES = [
    "Discount",
    "Epidemic",
    "Price_gap",
    "Demand_lag1",
    "Demand_lag7",
    "Demand_lag14",
    "Demand_roll7_mean",
    "Demand_roll30_mean",
]
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COLUMN = "Demand"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calcule les lags et moyennes mobiles sur les données brutes."""
    logger.info("Ingénierie des features (lags, moyennes mobiles, etc.)")
    df = df.copy()

    df["Date"] = pd.to_datetime(df["Date"])
    df["segment_id"] = df["Category"] + "_" + df["Region"]
    df = df.sort_values(["segment_id", "Date"])

    # Price gap — calculé si les deux colonnes sources sont présentes
    if "Price" in df.columns and "Competitor Pricing" in df.columns:
        df["Price_gap"] = df["Price"] - df["Competitor Pricing"]

    # Lags temporels
    for lag in [1, 7, 14]:
        df[f"Demand_lag{lag}"] = df.groupby("segment_id")["Demand"].shift(lag)

    # Rolling means (basées sur les valeurs passées uniquement)
    df["Demand_roll7_mean"] = df.groupby("segment_id")["Demand"].transform(
        lambda x: x.shift(1).rolling(7).mean()
    )
    df["Demand_roll30_mean"] = df.groupby("segment_id")["Demand"].transform(
        lambda x: x.shift(1).rolling(30).mean()
    )

    # Suppression des lignes avec NaN (dues aux shifts / rolling)
    df = df.dropna(subset=[f"Demand_lag{lag}" for lag in [1, 7, 14]] + ["Demand_roll30_mean"])
    return df


def build_pipeline() -> Pipeline:
    """Construit le pipeline Scikit-Learn (preprocessor + XGBoost)."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("num", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",  # Ignore Date, Demand, segment_id, etc.
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                XGBRegressor(
                    n_estimators=500,
                    learning_rate=0.03,
                    max_depth=6,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    tree_method="hist",  # rapide sur CPU
                ),
            ),
        ]
    )
    return pipeline


def run_walk_forward(df: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
    """Évaluation Walk-Forward (fenêtre expansive, comme le notebook 7).

    Pour chaque période de test, deux modèles sont entraînés :

    - le modèle du fold, sur tout l'historique antérieur à la période de test,
      qui fournit les métriques et les prévisions de test ;
    - un modèle de validation, sur l'historique antérieur aux ``VALIDATION_DAYS``
      jours qui précèdent la période de test. Ses prévisions sur ces jours servent
      à calibrer la règle de commande sans regarder la période de test.

    Retourne les métriques par fold et les prévisions hors échantillon
    (colonnes ``fold, split, Date, Demand, forecast``).
    """
    logger.info("Début de l'évaluation Walk-Forward (expansive window)")

    max_date = df["Date"].max()
    fold_test_starts = [
        max_date - pd.Timedelta(days=TEST_SIZE_DAYS * (i + 1) - 1)
        for i in reversed(range(N_FOLDS))
    ]

    fold_metrics: list[dict] = []
    backtest_parts: list[pd.DataFrame] = []

    for i, test_start in enumerate(fold_test_starts, start=1):
        test_end = test_start + pd.Timedelta(days=TEST_SIZE_DAYS - 1)
        val_start = test_start - pd.Timedelta(days=VALIDATION_DAYS)

        train_fold = df[df["Date"] < test_start]
        test_fold = df[(df["Date"] >= test_start) & (df["Date"] <= test_end)]
        val_train = df[df["Date"] < val_start]
        val_fold = df[(df["Date"] >= val_start) & (df["Date"] < test_start)]

        if len(train_fold) < 200 or len(test_fold) == 0:
            logger.warning(f"Fold {i} ignoré (données insuffisantes).")
            continue

        logger.info(
            f"Fold {i} | Train jusqu'au {test_start.date() - pd.Timedelta(days=1)} | "
            f"Test: {test_start.date()} → {test_end.date()}"
        )

        y_test = test_fold[TARGET_COLUMN]

        # Un pipeline frais par fold pour ne pas contaminer les splits
        fold_pipeline = build_pipeline()
        fold_pipeline.fit(train_fold[ALL_FEATURES], train_fold[TARGET_COLUMN])

        preds = fold_pipeline.predict(test_fold[ALL_FEATURES])
        mae = mean_absolute_error(y_test, preds)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mape = float(np.mean(np.abs((y_test - preds) / (y_test + 1e-9))) * 100)

        logger.info(f"  MAE={mae:.2f} | RMSE={rmse:.2f} | MAPE={mape:.2f}%")
        fold_metrics.append({"fold": i, "mae": mae, "rmse": rmse, "mape": mape})

        backtest_parts.append(
            pd.DataFrame(
                {
                    "fold": i,
                    "split": "test",
                    "Date": test_fold["Date"].values,
                    "Demand": y_test.values,
                    "forecast": preds,
                }
            )
        )

        if len(val_train) >= 200 and len(val_fold) > 0:
            val_pipeline = build_pipeline()
            val_pipeline.fit(val_train[ALL_FEATURES], val_train[TARGET_COLUMN])
            backtest_parts.append(
                pd.DataFrame(
                    {
                        "fold": i,
                        "split": "validation",
                        "Date": val_fold["Date"].values,
                        "Demand": val_fold[TARGET_COLUMN].values,
                        "forecast": val_pipeline.predict(val_fold[ALL_FEATURES]),
                    }
                )
            )

    backtest = (
        pd.concat(backtest_parts, ignore_index=True)
        if backtest_parts
        else pd.DataFrame(columns=["fold", "split", "Date", "Demand", "forecast"])
    )
    return fold_metrics, backtest


def save_backtest(backtest: pd.DataFrame) -> None:
    """Sauvegarde les prévisions hors échantillon utilisées par l'endpoint /simulate."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out = backtest.copy()
    out["Date"] = pd.to_datetime(out["Date"]).dt.strftime("%Y-%m-%d")
    out["forecast"] = out["forecast"].round(3)
    out.to_csv(BACKTEST_PATH, index=False)
    logger.success(f"Prévisions du backtest sauvegardées dans {BACKTEST_PATH}")


def train_and_save_pipeline():
    """Entraîne et sauvegarde le pipeline MLOps complet avec évaluation Walk-Forward."""
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {RAW_DATA_PATH}")

    logger.info(f"Chargement des données brutes depuis {RAW_DATA_PATH}")
    df = pd.read_csv(RAW_DATA_PATH)

    # Feature Engineering
    df = engineer_features(df)

    fold_metrics, backtest = run_walk_forward(df)
    save_backtest(backtest)

    # Résumé des métriques Walk-Forward
    if fold_metrics:
        avg_mae = float(np.mean([m["mae"] for m in fold_metrics]))
        avg_rmse = float(np.mean([m["rmse"] for m in fold_metrics]))
        avg_mape = float(np.mean([m["mape"] for m in fold_metrics]))
        logger.info(
            f"Walk-Forward moyen → MAE={avg_mae:.2f} | RMSE={avg_rmse:.2f} | MAPE={avg_mape:.2f}%"
        )
    else:
        avg_mae, avg_rmse, avg_mape = 0.0, 0.0, 0.0

    # ---------------------------------------------------------------
    # Entraînement final sur TOUTES les données
    # ---------------------------------------------------------------
    logger.info("Entraînement final sur l'ensemble des données")
    final_pipeline = build_pipeline()
    X_full = df[ALL_FEATURES]
    y_full = df[TARGET_COLUMN]
    final_pipeline.fit(X_full, y_full)

    # Sauvegarde du modèle
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as fh:
        pickle.dump(final_pipeline, fh)
    logger.success(f"Pipeline sauvegardé dans {MODEL_PATH}")

    # Sauvegarde des métriques
    metrics_out = {
        "mae": avg_mae,
        "rmse": avg_rmse,
        "mape": avg_mape,
        "folds": fold_metrics,
    }
    with METRICS_PATH.open("w") as fh:
        json.dump(metrics_out, fh, indent=2)
    logger.success(f"Métriques sauvegardées dans {METRICS_PATH}")

    return final_pipeline


if __name__ == "__main__":
    train_and_save_pipeline()
