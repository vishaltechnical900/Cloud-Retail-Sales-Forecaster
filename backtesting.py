
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error


# ==========================================
# 1. LOAD RAW DATA
# ==========================================

df = pd.read_csv("data/retail_sales.csv")

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(
    ["product_id", "store_id", "date"]
).reset_index(drop=True)

print("Dataset loaded successfully!")
print("Total records:", len(df))


# ==========================================
# 2. DEFINE FEATURES
# ==========================================

categorical_features = [
    "product_id",
    "store_id"
]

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


# ==========================================
# 3. CREATE TRAINING FEATURES
# ==========================================

def prepare_training_data(data):

    data = data.sort_values(
        ["product_id", "store_id", "date"]
    ).copy()

    data["day_of_week"] = data["date"].dt.dayofweek

    data["is_weekend"] = (
        data["day_of_week"] >= 5
    ).astype(int)

    data["month"] = data["date"].dt.month

    grouped = data.groupby(
        ["product_id", "store_id"]
    )["sales_qty"]

    data["lag_1"] = grouped.shift(1)
    data["lag_7"] = grouped.shift(7)
    data["lag_14"] = grouped.shift(14)

    data["moving_avg_7"] = grouped.transform(
        lambda x: x.shift(1).rolling(7).mean()
    )

    data["moving_avg_14"] = grouped.transform(
        lambda x: x.shift(1).rolling(14).mean()
    )

    data = data.dropna().reset_index(drop=True)

    return data


def prepare_training_data(data):

    data = data.sort_values(
        ["product_id", "store_id", "date"]
    ).copy()

    data["day_of_week"] = data["date"].dt.dayofweek

    data["is_weekend"] = (
        data["day_of_week"] >= 5
    ).astype(int)

    data["month"] = data["date"].dt.month

    grouped = data.groupby(
        ["product_id", "store_id"]
    )["sales_qty"]

    data["lag_1"] = grouped.shift(1)
    data["lag_7"] = grouped.shift(7)
    data["lag_14"] = grouped.shift(14)

    data["moving_avg_7"] = grouped.transform(
        lambda x: x.shift(1).rolling(7).mean()
    )

    data["moving_avg_14"] = grouped.transform(
        lambda x: x.shift(1).rolling(14).mean()
    )

    return data.dropna().reset_index(drop=True)



# ==========================================
# 4. CREATE RECURSIVE FORECAST FEATURES
# ==========================================

def create_features(history, forecast_date):

    values = list(history)

    return {
        "product_id": None,
        "store_id": None,
        "day_of_week": forecast_date.dayofweek,
        "is_weekend": int(forecast_date.dayofweek >= 5),
        "month": forecast_date.month,
        "lag_1": values[-1],
        "lag_7": values[-7],
        "lag_14": values[-14],
        "moving_avg_7": np.mean(values[-7:]),
        "moving_avg_14": np.mean(values[-14:])
    }


# ==========================================
# 5. THREE EXPANDING-WINDOW FOLDS
# ==========================================

unique_dates = sorted(df["date"].unique())

# Three continuous 30-day test windows
horizon = 30

fold_train_sizes = [90, 120, 150]

results = []

all_predictions = []

for fold_number, train_end in enumerate(fold_train_sizes, 1):

    train_dates = unique_dates[:train_end]

    test_dates = unique_dates[
        train_end:train_end + horizon
    ]

    
    if len(test_dates) != horizon:
        raise ValueError("Not enough dates for 25-day forecast.")

    train_raw = df[
        df["date"].isin(train_dates)
    ].copy()

    test_df = df[
        df["date"].isin(test_dates)
    ].copy()

    # Generate features using training history only
    train_df = prepare_training_data(train_raw)

    X_train = train_df[feature_columns]
    y_train = train_df["sales_qty"]

    # ======================================
    # 6. TRAIN RANDOM FOREST MODEL
    # ======================================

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

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)

    # ======================================
    # 6. TRAIN RANDOM FOREST MODEL
    # ======================================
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

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)

    # ======================================
    # 7. INITIALIZE HISTORICAL SALES
    # ======================================

    histories = {}

    for (product, store), group in train_raw.groupby(
        ["product_id", "store_id"]
    ):

        histories[(product, store)] = list(
            group.sort_values("date")["sales_qty"].astype(float)
        )

    predictions = []

    # ======================================
    # 8. RECURSIVE FORECASTING
    # ======================================

    for forecast_date in pd.to_datetime(test_dates):

        daily_rows = []
        daily_keys = []

        for key, history in histories.items():

            product, store = key

            row = create_features(
                history,
                forecast_date
            )

            row["product_id"] = product
            row["store_id"] = store

            daily_rows.append(row)
            daily_keys.append(key)

        daily_features = pd.DataFrame(daily_rows)

        daily_features = daily_features[feature_columns]

        daily_predictions = model.predict(daily_features)

        # Update histories after predicting all combinations
        for index, key in enumerate(daily_keys):

            predicted_sales = max(
                0,
                float(daily_predictions[index])
            )

            predictions.append({
                "date": forecast_date,
                "product_id": key[0],
                "store_id": key[1],
                "predicted_sales": predicted_sales
            })

            histories[key].append(predicted_sales)

    # ======================================
    # 9. EVALUATE FORECAST
    # ======================================

    prediction_df = pd.DataFrame(predictions)

    actual_df = test_df[
        ["date", "product_id", "store_id", "sales_qty"]
    ]

    comparison = actual_df.merge(
        prediction_df,
        on=["date", "product_id", "store_id"],
        how="inner",
        validate="one_to_one"
    )

    mae = mean_absolute_error(
        comparison["sales_qty"],
        comparison["predicted_sales"]
    )

    mape = mean_absolute_percentage_error(
        comparison["sales_qty"],
        comparison["predicted_sales"]
    ) * 100

    results.append({
        "Fold": fold_number,
        "Training Rows": len(train_df),
        "Testing Rows": len(comparison),
        "Train End": train_dates[-1],
        "Test Start": test_dates[0],
        "Test End": test_dates[-1],
        "MAE": round(mae, 2),
        "MAPE": round(mape, 2)
    })

    all_predictions.append(comparison)

    print("Fold MAE:", round(mae, 2))
    print("Fold MAPE:", round(mape, 2), "%")


# ==========================================
# 10. DISPLAY FINAL RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\n================================")
print("RECURSIVE BACKTESTING RESULTS")
print("================================")

print(results_df.to_string(index=False))

print("\nAverage MAE:",
      round(results_df["MAE"].mean(), 2))

print("Average MAPE:",
      round(results_df["MAPE"].mean(), 2), "%")


# ==========================================
# 11. SAVE RESULTS
# ==========================================

os.makedirs("reports/graphs", exist_ok=True)

final_predictions = pd.concat(
    all_predictions,
    ignore_index=True
)

results_df.to_csv(
    "reports/backtesting_results.csv",
    index=False
)

final_predictions.to_csv(
    "reports/backtesting_predictions.csv",
    index=False
)


# ==========================================
# 12. CREATE BACKTESTING GRAPH
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].bar(
    results_df["Fold"].astype(str),
    results_df["MAE"]
)

axes[0].set_title("Backtesting MAE")
axes[0].set_xlabel("Fold")
axes[0].set_ylabel("MAE")

axes[1].bar(
    results_df["Fold"].astype(str),
    results_df["MAPE"]
)

axes[1].set_title("Backtesting MAPE")
axes[1].set_xlabel("Fold")
axes[1].set_ylabel("MAPE (%)")

plt.tight_layout()

plt.savefig(
    "reports/graphs/recursive_backtesting.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()

print("\nBacktesting completed successfully!")
print("Results saved in reports folder.")


# ==========================================
# FOLD 2: DAILY TOTAL ACTUAL VS PREDICTED
# ==========================================

fold2 = final_predictions[
    final_predictions["date"].between(
        "2025-05-01", "2025-05-30"
    )
].copy()

daily_comparison = fold2.groupby("date").agg(
    actual_sales=("sales_qty", "sum"),
    predicted_sales=("predicted_sales", "sum")
).reset_index()

plt.figure(figsize=(12, 6))

plt.plot(
    daily_comparison["date"],
    daily_comparison["actual_sales"],
    label="Actual Total Sales",
    marker="o"
)

plt.plot(
    daily_comparison["date"],
    daily_comparison["predicted_sales"],
    label="Predicted Total Sales",
    marker="o"
)

plt.title("Fold 2: Daily Total Actual vs Predicted Sales")
plt.xlabel("Date")
plt.ylabel("Total Sales Quantity")
plt.legend()
plt.xticks(rotation=45)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/graphs/fold2_daily_total_comparison.png",
    dpi=300
)

plt.show()
plt.close()



# ==========================================
# PRODUCT-WISE ERROR ANALYSIS
# ==========================================

final_predictions["absolute_error"] = abs(
    final_predictions["sales_qty"] -
    final_predictions["predicted_sales"]
)

final_predictions["percentage_error"] = (
    final_predictions["absolute_error"] /
    final_predictions["sales_qty"]
) * 100

product_analysis = final_predictions.groupby(
    "product_id"
).agg(
    Actual_Average=("sales_qty", "mean"),
    Predicted_Average=("predicted_sales", "mean"),
    MAE=("absolute_error", "mean"),
    MAPE=("percentage_error", "mean")
).round(2)

print("\n===== PRODUCT-WISE ERROR ANALYSIS =====")
print(product_analysis)

# Store-wise analysis
store_analysis = final_predictions.groupby(
    "store_id"
).agg(
    MAE=("absolute_error", "mean"),
    MAPE=("percentage_error", "mean")
).round(2)

print("\n===== STORE-WISE ERROR ANALYSIS =====")
print(store_analysis)


# ==========================================
# PRODUCT-WISE AND STORE-WISE ERROR GRAPHS
# ==========================================

# Product-wise graph
plt.figure(figsize=(9, 5))

product_analysis["MAPE"].plot(
    kind="bar",
    title="Product-wise Prediction Error (MAPE)"
)

plt.ylabel("MAPE (%)")
plt.xlabel("Product ID")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    "reports/graphs/product_wise_error.png",
    dpi=300
)

plt.show()
plt.close()


# Store-wise graph
plt.figure(figsize=(8, 5))

store_analysis["MAPE"].plot(
    kind="bar",
    title="Store-wise Prediction Error (MAPE)"
)

plt.ylabel("MAPE (%)")
plt.xlabel("Store ID")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    "reports/graphs/store_wise_error.png",
    dpi=300
)

plt.show()
plt.close()

print("Product-wise and Store-wise graphs saved successfully!")
