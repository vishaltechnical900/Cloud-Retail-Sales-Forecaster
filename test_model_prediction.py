
import joblib
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def test_random_forest_model_prediction():
    model_path = ROOT / "models" / "random_forest_pipeline.pkl"
    data_path = ROOT / "data" / "retail_sales_features.csv"

    model = joblib.load(model_path)
    df = pd.read_csv(data_path)

    X = df.drop(columns=["sales_qty"]).tail(1)

    prediction = model.predict(X)

    assert len(prediction) == 1
    assert pd.notna(prediction[0])
    assert prediction[0] >= 0
