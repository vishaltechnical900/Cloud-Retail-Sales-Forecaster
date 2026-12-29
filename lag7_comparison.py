import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error


# 1. Load feature dataset
df = pd.read_csv("data/retail_sales_features.csv")

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(
    ["date", "product_id", "store_id"]
).reset_index(drop=True)


# 2. Date-based split
unique_dates = sorted(df["date"].unique())

total_dates = len(unique_dates)

train_end = int(total_dates * 0.70)
val_end = int(total_dates * 0.85)

train_dates = unique_dates[:train_end]
test_dates = unique_dates[val_end:]

train_df = df[df["date"].isin(train_dates)].copy()
test_df = df[df["date"].isin(test_dates)].copy()


# 3. Compare two feature sets
categorical_features = ["product_id", "store_id"]

numerical_features = [
    "day_of_week",
    "is_weekend",
    "month",
    "lag_1",
    "lag_14",
    "moving_avg_7",
    "moving_avg_14"
]

features_with_lag7 = (
    categorical_features +
    numerical_features +
    ["lag_7"]
)

features_without_lag7 = (
    categorical_features +
    numerical_features
)


# 4. Function to train and evaluate
def evaluate_model(feature_columns):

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
                [
                    col for col in feature_columns
                    if col not in categorical_features
                ]
            )
        ]
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        ))
    ])

    X_train = train_df[feature_columns]
    y_train = train_df["sales_qty"]

    X_test = test_df[feature_columns]
    y_test = test_df["sales_qty"]

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    mape = (
        mean_absolute_percentage_error(y_test, predictions)
        * 100
    )

    return mae, mape


# 5. Evaluate both models
mae_with, mape_with = evaluate_model(features_with_lag7)

mae_without, mape_without = evaluate_model(features_without_lag7)


# 6. Display comparison
print("\n===== LAG_7 FEATURE COMPARISON =====")

print("\nModel WITH lag_7")
print("MAE:", round(mae_with, 2))
print("MAPE:", round(mape_with, 2), "%")

print("\nModel WITHOUT lag_7")
print("MAE:", round(mae_without, 2))
print("MAPE:", round(mape_without, 2), "%")

print("\n===== FINAL RESULT =====")

if mae_with < mae_without:
    print("PASS: lag_7 improved the MAE.")
elif mae_with == mae_without:
    print("NO CHANGE: lag_7 made no difference to MAE.")
else:
    print("NEEDS IMPROVEMENT: lag_7 did not improve MAE.")