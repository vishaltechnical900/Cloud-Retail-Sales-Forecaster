
# Cloud Retail Sales Forecaster

## Project Overview
A machine learning-based retail demand forecasting system that predicts future product-wise and store-wise sales using historical sales data.

## Dataset
- Source: retail_sales.csv
- Records: 1,080
- Historical period: 180 days
- Products: 3
- Stores: 2

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Streamlit
- AWS EC2, S3, Lambda
- EventBridge and CloudWatch

## Machine Learning Models
- Linear Regression
- Random Forest

## Model Evaluation
- Random Forest Test MAE: 3.41
- Random Forest Test MAPE: 12.94%
- Recursive Backtesting Average MAE: 3.64
- Recursive Backtesting Average MAPE: 14.21%

## Application
Live Dashboard: http://15.207.100.161:8501

## Project Structure
- app.py: Streamlit dashboard
- data/: Dataset files
- models/: Trained model files
- src/: Source code
- tests/: Automated test scripts
- notebooks/: Analysis notebooks
- reports/: Project reports

## Run Locally
Install dependencies:

pip install -r requirements.txt

Run application:

streamlit run app.py

## Run Tests
python -m pytest tests/ -v

## AWS Deployment
The project uses AWS EC2 for dashboard hosting and AWS Lambda with EventBridge for scheduled next-day forecasting. Forecast outputs are stored in Amazon S3.
