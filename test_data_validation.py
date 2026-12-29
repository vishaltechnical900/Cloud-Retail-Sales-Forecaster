
import pandas as pd

def test_dataset_columns():
    df = pd.read_csv("data/retail_sales.csv")
    required = ["date", "product_id", "store_id", "sales_qty"]
    assert all(col in df.columns for col in required)

def test_dataset_not_empty():
    df = pd.read_csv("data/retail_sales.csv")
    assert len(df) > 0

def test_dataset_has_no_missing_values():
    df = pd.read_csv("data/retail_sales.csv")
    assert not df.isnull().any().any()
