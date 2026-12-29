
import pandas as pd

# Load dataset
df = pd.read_csv("data/retail_sales.csv")
df["date"] = pd.to_datetime(df["date"])

print("========== DATA VALIDATION ==========")

# 1. Check missing values
print("\n1. Missing Values:")
print(df.isnull().sum())

# 2. Check duplicate records
print("\n2. Duplicate Records:")
print(df.duplicated().sum())

# 3. Check duplicate product-store-date combinations
print("\n3. Duplicate Product-Store-Date:")
print(
    df.duplicated(
        subset=["date", "product_id", "store_id"]
    ).sum()
)

# 4. Check unique products and stores
print("\n4. Unique Products:", df["product_id"].nunique())
print("Unique Stores:", df["store_id"].nunique())

# 5. Check records per product-store combination
print("\n5. Records per Product-Store:")
print(
    df.groupby(["product_id", "store_id"])
    .size()
)

# 6. Check date range
print("\n6. Date Range:")
print("Start:", df["date"].min())
print("End:", df["date"].max())

# 7. Check missing dates in each combination
print("\n7. Missing Dates:")

for (product, store), group in df.groupby(
    ["product_id", "store_id"]
):
    expected_dates = pd.date_range(
        start=df["date"].min(),
        end=df["date"].max(),
        freq="D"
    )

    actual_dates = pd.DatetimeIndex(group["date"].unique())
    missing_dates = expected_dates.difference(actual_dates)

    print(
        product,
        store,
        "Missing Dates:",
        len(missing_dates)
    )

# 8. Check invalid sales quantity
print("\n8. Invalid Sales:")
print("Zero or negative sales:", (df["sales_qty"] <= 0).sum())
print("Non-integer sales:", (df["sales_qty"] % 1 != 0).sum())

print("\n========== VALIDATION COMPLETED ==========")
