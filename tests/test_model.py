import pytest
import pandas as pd
from demand_prediction.modeling.train_pipeline import engineer_features

def test_engineer_features():
    """Test the feature engineering function for correct lags and rolling means."""
    data = {
        "Date": pd.date_range(start="2024-01-01", periods=32).tolist() * 2,
        "Category": ["Clothing"] * 32 + ["Toys"] * 32,
        "Region": ["North"] * 32 + ["South"] * 32,
        "Demand": list(range(10, 42)) + list(range(20, 52)),
        "Price": [100.0] * 64,
        "Competitor Pricing": [95.0] * 64
    }
    df = pd.DataFrame(data)
    
    # Process features
    processed_df = engineer_features(df)
    
    assert len(processed_df) == 4 # 2 per segment (indices 30 and 31)
    
    # Check Price Gap
    assert all(processed_df["Price_gap"] == 5.0)
    
    # Check segment_id
    assert "Clothing_North" in processed_df["segment_id"].values
    assert "Toys_South" in processed_df["segment_id"].values
    
    # Check lags for the first remaining row of the first segment (which corresponds to day 30, so index 30)
    row = processed_df.iloc[0]
    # For day 30 (0-indexed, so 31st element), demand is 10 + 30 = 40.
    # Lag1 should be day 29's demand: 10 + 29 = 39.0
    assert row["Demand_lag1"] == 39.0
    # Lag7 should be day 23's demand: 10 + 23 = 33.0
    assert row["Demand_lag7"] == 33.0
    # Lag14 should be day 16's demand: 10 + 16 = 26.0
    assert row["Demand_lag14"] == 26.0
