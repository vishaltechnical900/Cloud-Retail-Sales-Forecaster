import boto3
import os

BUCKET_NAME = "cloud-retail-sales-forecaster-vishal-2026"

def upload_forecast(file_path):
    s3 = boto3.client("s3", region_name="ap-south-1")

    file_name = os.path.basename(file_path)

    s3.upload_file(
        file_path,
        BUCKET_NAME,
        f"forecasts/{file_name}"
    )

    print("Forecast uploaded successfully to AWS S3!")

if __name__ == "__main__":
    upload_forecast("reports/retail_30_day_forecast.csv")