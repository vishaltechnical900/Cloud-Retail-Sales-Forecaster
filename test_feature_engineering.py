
import pandas as pd

def test_required_features():
    df = pd.read_csv("data/retail_sales_features.csv")

    required = [
        "lag_1", "lag_7", "lag_14",
        "moving_avg_7", "moving_avg_14"
    ]

    assert all(col in df.columns for col in required)
