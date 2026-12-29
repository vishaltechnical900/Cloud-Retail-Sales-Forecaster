import boto3

BUCKET_NAME = "cloud-retail-sales-forecaster-vishal-2026"

s3 = boto3.client("s3", region_name="ap-south-1")

try:
    response = s3.list_objects_v2(Bucket=BUCKET_NAME)

    print("AWS S3 connection successful!")

    for obj in response.get("Contents", []):
        print("File:", obj["Key"])
        print("Size:", obj["Size"], "bytes")

except Exception as e:
    print("S3 connection failed:", e)