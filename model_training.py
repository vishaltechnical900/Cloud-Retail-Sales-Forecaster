
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error
)

# ==========================================
# 1. LOAD AND PREPARE DATA
# ==========================================

df = pd.read_csv("data/retail_sales_features.csv")

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(
    ["date", "product_id", "store_id"]
).reset_index(drop=True)

# ==========================================
# 2. DATE-BASED 70/15/15 SPLIT
# ==========================================

unique_dates = sorted(df["date"].unique())

total_dates = len(unique_dates)

train_end = int(total_dates * 0.70)
val_end = int(total_dates * 0.85)

train_dates = unique_dates[:train_end]
val_dates = unique_dates[train_end:val_end]
test_dates = unique_dates[val_end:]

train_df = df[df["date"].isin(train_dates)].copy()
val_df = df[df["date"].isin(val_dates)].copy()
test_df = df[df["date"].isin(test_dates)].copy()

print("\n===== DATE-BASED DATA SPLIT =====")

for name, part in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df)
]:
    print(
        f"{name}: {len(part)} rows | "
        f"{part['date'].min().date()} to "
        f"{part['date'].max().date()}"
    )

# ==========================================
# 3. SELECT FEATURES AND TARGET
# ==========================================

categorical_features = ["product_id", "store_id"]

numerical_features = [
    "day_of_week",
    "is_weekend",
    "month",
    "lag_1",
    "lag_7",
    "lag_14",
    "moving_avg_7",
    "moving_avg_14"
]

feature_columns = categorical_features + numerical_features

X_train = train_df[feature_columns]
X_val = val_df[feature_columns]
X_test = test_df[feature_columns]

y_train = train_df["sales_qty"]
y_val = val_df["sales_qty"]
y_test = test_df["sales_qty"]

# ==========================================
# 4. PREPROCESSING PIPELINE
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            SimpleImputer(strategy="median"),
            numerical_features
        )
    ]
)

# ==========================================
# 5. LINEAR REGRESSION PIPELINE
# ==========================================

lr_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

lr_pipeline.fit(X_train, y_train)

lr_val_predictions = lr_pipeline.predict(X_val)
lr_test_predictions = lr_pipeline.predict(X_test)

lr_val_mae = mean_absolute_error(
    y_val, lr_val_predictions
)

lr_val_mape = mean_absolute_percentage_error(
    y_val, lr_val_predictions
) * 100

lr_test_mae = mean_absolute_error(
    y_test, lr_test_predictions
)

lr_test_mape = mean_absolute_percentage_error(
    y_test, lr_test_predictions
) * 100

print("\n===== LINEAR REGRESSION RESULTS =====")
print("Validation MAE:", round(lr_val_mae, 2))
print("Validation MAPE:", round(lr_val_mape, 2), "%")
print("Test MAE:", round(lr_test_mae, 2))
print("Test MAPE:", round(lr_test_mape, 2), "%")

# ==========================================
# 6. RANDOM FOREST PIPELINE
# ==========================================

rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1
    ))
])

rf_pipeline.fit(X_train, y_train)

rf_val_predictions = rf_pipeline.predict(X_val)
rf_test_predictions = rf_pipeline.predict(X_test)

rf_val_mae = mean_absolute_error(
    y_val, rf_val_predictions
)

rf_val_mape = mean_absolute_percentage_error(
    y_val, rf_val_predictions
) * 100

rf_test_mae = mean_absolute_error(
    y_test, rf_test_predictions
)

rf_test_mape = mean_absolute_percentage_error(
    y_test, rf_test_predictions
) * 100

print("\n===== RANDOM FOREST RESULTS =====")
print("Validation MAE:", round(rf_val_mae, 2))
print("Validation MAPE:", round(rf_val_mape, 2), "%")
print("Test MAE:", round(rf_test_mae, 2))
print("Test MAPE:", round(rf_test_mape, 2), "%")

# ==========================================
# 7. PRODUCT AND STORE ERROR ANALYSIS
# ==========================================

analysis_df = test_df[
    ["date", "product_id", "store_id", "sales_qty"]
].copy()

analysis_df["predicted_sales"] = rf_test_predictions
analysis_df["absolute_error"] = abs(
    analysis_df["sales_qty"] -
    analysis_df["predicted_sales"]
)

print("\n===== PRODUCT-WISE MAE =====")
print(
    analysis_df.groupby("product_id")[
        "absolute_error"
    ].mean().round(2)
)

print("\n===== STORE-WISE MAE =====")
print(
    analysis_df.groupby("store_id")[
        "absolute_error"
    ].mean().round(2)
)

# ==========================================
# 8. SAVE MODELS
# ==========================================

os.makedirs("models", exist_ok=True)
os.makedirs("reports/graphs", exist_ok=True)

joblib.dump(
    lr_pipeline,
    "models/linear_regression_pipeline.pkl"
)

joblib.dump(
    rf_pipeline,
    "models/random_forest_pipeline.pkl"
)

print("\nBoth model pipelines saved successfully!")

# ==========================================
# 9. ACTUAL VS PREDICTED GRAPH
# ==========================================

plt.figure(figsize=(12, 6))

plt.plot(
    y_test.values,
    label="Actual Sales",
    marker="o"
)

plt.plot(
    rf_test_predictions,
    label="Random Forest Predictions",
    marker="x"
)

plt.title("Random Forest - Actual vs Predicted Sales")
plt.xlabel("Test Records")
plt.ylabel("Sales Quantity")
plt.legend()
plt.grid(True)

plt.savefig(
    "reports/graphs/random_forest_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ==========================================
# 10. MODEL COMPARISON GRAPH
# ==========================================

models = ["Linear Regression", "Random Forest"]

mae_values = [lr_test_mae, rf_test_mae]
mape_values = [lr_test_mape, rf_test_mape]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].bar(models, mae_values)
axes[0].set_title("Test MAE Comparison")
axes[0].set_ylabel("MAE")

axes[1].bar(models, mape_values)
axes[1].set_title("Test MAPE Comparison")
axes[1].set_ylabel("MAPE (%)")

plt.tight_layout()

plt.savefig(
    "reports/graphs/model_comparison_updated.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("\nMODEL TRAINING AND EVALUATION COMPLETED!")
