
import pandas as pd

# Load dataset
df = pd.read_csv("data/retail_sales.csv")

df['date'] = pd.to_datetime(df['date'])

print("========== DATASET PREVIEW ==========")
print(df.head(10))

print("\n========== DATASET SHAPE ==========")
print("Rows and Columns:", df.shape)

print("\n========== DATA TYPES ==========")
print(df.dtypes)

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATE RECORDS ==========")
print(df.duplicated().sum())

print("\n========== NEGATIVE SALES ==========")
print((df["sales_qty"] < 0).sum())

print("\n========== UNIQUE PRODUCTS ==========")
print(df["product_id"].unique())

print("\n========== UNIQUE STORES ==========")
print(df["store_id"].unique())

print("\n========== DATE RANGE ==========")
df["date"] = pd.to_datetime(df["date"])
print("Start Date:", df["date"].min())
print("End Date:", df["date"].max())

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())
