
import json
import logging
import os
from io import BytesIO, StringIO
from datetime import datetime, timezone
import urllib.parse

import boto3
import joblib
import pandas as pd

logger = logging.getLogger()
logger.setLevel(logging.INFO)

s3 = boto3.client("s3")

MODEL_KEY = "models/retail_forecaster/v1/random_forest_pipeline.pkl"
DATA_KEY = "retail_sales.csv"
OUTPUT_PREFIX = "forecasts/"


def create_features(history, product, store, forecast_date):
    values = history

    return pd.DataFrame([{
        "product_id": product,
        "store_id": store,
        "day_of_week": forecast_date.dayofweek,
        "is_weekend": int(forecast_date.dayofweek >= 5),
        "month": forecast_date.month,
        "lag_1": values[-1],
        "lag_7": values[-7],
        "lag_14": values[-14],
        "moving_avg_7": sum(values[-7:]) / 7,
        "moving_avg_14": sum(values[-14:]) / 14
    }])


def lambda_handler(event, context):
    try:
        bucket = os.environ.get(
            "BUCKET_NAME",
            "cloud-retail-sales-forecaster-vishal-2026"
        )

        logger.info("Loading model from S3")
        model_obj = s3.get_object(
            Bucket=bucket,
            Key=MODEL_KEY
        )
        model = joblib.load(BytesIO(model_obj["Body"].read()))

        logger.info("Loading latest sales CSV from S3")
        data_obj = s3.get_object(
            Bucket=bucket,
            Key=DATA_KEY
        )
        df = pd.read_csv(data_obj["Body"])

        required = ["date", "product_id", "store_id", "sales_qty"]
        if not all(col in df.columns for col in required):
            raise ValueError("Sales CSV is missing required columns")

        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["sales_qty"] = pd.to_numeric(
            df["sales_qty"], errors="coerce"
        )
        df = df.dropna(subset=required)
        df = df.sort_values(
            ["product_id", "store_id", "date"]
        )

        results = []

        for (product, store), group in df.groupby(
            ["product_id", "store_id"]
        ):
            history = group["sales_qty"].astype(float).tolist()

            if len(history) < 14:
                logger.warning(
                    "Skipping product=%s store=%s: insufficient history",
                    product, store
                )
                continue

            last_date = group["date"].max()
            forecast_date = last_date + pd.Timedelta(days=1)

            features = create_features(
                history, product, store, forecast_date
            )

            prediction = max(
                0.0, float(model.predict(features)[0])
            )

            results.append({
                "date": forecast_date.strftime("%Y-%m-%d"),
                "product_id": product,
                "store_id": store,
                "predicted_sales": round(prediction, 2)
            })

        if not results:
            raise ValueError("No forecasts generated")

        forecast_df = pd.DataFrame(results)

        timestamp = datetime.now(timezone.utc).strftime(
            "%Y%m%d_%H%M%S"
        )
        output_key = f"{OUTPUT_PREFIX}next_day_forecast_{timestamp}.csv"

        csv_buffer = StringIO()
        forecast_df.to_csv(csv_buffer, index=False)

        s3.put_object(
            Bucket=bucket,
            Key=output_key,
            Body=csv_buffer.getvalue(),
            ContentType="text/csv"
        )

        logger.info("Forecast saved to s3://%s/%s", bucket, output_key)

        return {
            "statusCode": 200,
            "body": json.dumps({
                "message": "Next-day forecast generated successfully",
                "output_key": output_key,
                "records": len(forecast_df)
            })
        }

    except Exception:
        logger.exception("Forecast generation failed")
        raise
