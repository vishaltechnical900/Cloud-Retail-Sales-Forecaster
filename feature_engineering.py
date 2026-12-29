
import pandas as pd

# Load dataset
df = pd.read_csv("data/retail_sales.csv")

# Convert date column
df["date"] = pd.to_datetime(df["date"])

# Sort data properly
df = df.sort_values(
    by=["product_id", "store_id", "date"]
).reset_index(drop=True)

# Create date-based features
df["day_of_week"] = df["date"].dt.dayofweek
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
df["month"] = df["date"].dt.month

# Create lag features separately for each product and store
grouped = df.groupby(["product_id", "store_id"])["sales_qty"]

df["lag_1"] = grouped.shift(1)
df["lag_7"] = grouped.shift(7)
df["lag_14"] = grouped.shift(14)

# Create rolling average features
df["moving_avg_7"] = grouped.transform(
    lambda x: x.shift(1).rolling(window=7).mean()
)

df["moving_avg_14"] = grouped.transform(
    lambda x: x.shift(1).rolling(window=14).mean()
)

# Remove rows with missing feature values
df = df.dropna().reset_index(drop=True)

# Save feature-engineered dataset
df.to_csv("data/retail_sales_features.csv", index=False)

# Display results
print("Feature Engineering Completed!")
print("\nDataset Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())
print("\nFirst 5 Rows:")
print(df.head())
