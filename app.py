import logging
import os
from pathlib import Path
import boto3

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ------------------------------------------------------------
# Configuration and logging
# ------------------------------------------------------------
st.set_page_config(
    page_title="Cloud Retail Sales Forecaster",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    filename="logs/app.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    force=True,
)
logger = logging.getLogger(__name__)
logger.info("Cloud Retail Sales Forecaster application started")

MODEL_PATH = Path("models/random_forest_pipeline.pkl")
BACKTEST_PATH = Path("reports/backtesting_predictions.csv")
REQUIRED_COLUMNS = ["date", "product_id", "store_id", "sales_qty"]

# ------------------------------------------------------------
# Professional UI styling
# ------------------------------------------------------------
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
      html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
      .stApp { background: #f4f7fb; color: #17243a; }
      [data-testid="stHeader"] { background: rgba(244,247,251,0.92); }
      [data-testid="stSidebar"] { background: #101d33; }
      [data-testid="stSidebar"] * { color: #edf3ff !important; }
      [data-testid="stSidebar"] [data-testid="stFileUploader"] section { background: #1b2b45; }
      .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1450px; }
      .hero { background: linear-gradient(120deg,#12233f 0%,#1e4775 100%); padding: 28px 32px;
              border-radius: 18px; color: white; margin-bottom: 24px; box-shadow: 0 8px 24px rgba(20,45,78,.12); }
      .hero h1 { color: white; font-size: 30px; margin: 0 0 7px 0; font-weight: 700; }
      .hero p { color: #d8e6f8; margin: 0; font-size: 14px; }
      .section-label { color: #53647c; font-size: 12px; font-weight: 700; letter-spacing: .09em; text-transform: uppercase; margin: 22px 0 10px; }
      div[data-testid="stMetric"] { background: white; border: 1px solid #e5ebf3; padding: 17px 18px;
          border-radius: 13px; box-shadow: 0 3px 12px rgba(30,55,90,.045); }
      div[data-testid="stMetricLabel"] { color: #66758b; font-weight: 600; }
      div[data-testid="stMetricValue"] { color: #172b49; font-weight: 700; }
      div[data-testid="stMetricDelta"] { font-size: 12px; }
      .status-pill { display:inline-block; padding:5px 10px; border-radius:20px; background:#e7f6ef;
          color:#14764a; font-size:12px; font-weight:700; }
      div[data-testid="stDataFrame"], div[data-testid="stTable"] { border: 1px solid #e5ebf3; border-radius: 12px; overflow: hidden; }
      .stButton > button, .stDownloadButton > button { border-radius: 9px; font-weight: 600; min-height: 42px; }
      .stButton > button[kind="primary"] { background: #245b9e; border-color: #245b9e; }
      div[data-testid="stAlert"] { border-radius: 10px; }
      h2, h3 { color: #1b2d49; }
      hr { border-color: #e4eaf2; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# Model loading
# ------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error(f"Trained model not found: {MODEL_PATH}. Please check the models folder.")
    st.stop()

try:
    model = load_model()
except Exception as exc:
    logger.exception("Model loading failed")
    st.error(f"Model loading failed: {exc}")
    st.stop()

# ------------------------------------------------------------
# Header and sidebar
# ------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <h1>Cloud Retail Sales Forecaster</h1>
      <p>Retail intelligence · Machine learning · 30-day demand forecasting</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 📈 Retail Forecaster")
    st.caption("ANALYTICS WORKSPACE")
   
    uploaded_file = st.file_uploader("Upload retail sales CSV", type=["csv"], help="Required columns: date, product_id, store_id, sales_qty")
    st.caption("Expected fields: date · product_id · store_id · sales_qty")
    st.markdown("---")
    st.markdown("**Project modules**")
    st.markdown("📊  Sales overview")
    st.markdown("🧾  Dataset validation")
    st.markdown("🧠  Model evaluation")
    st.markdown("🔮  30-day forecast")
    st.markdown("☁️  Cloud-ready outputs")
    st.markdown("---")
    st.markdown("**Model**")
    st.markdown("Random Forest Regressor")
    st.markdown("**Forecast horizon**")
    st.markdown("Next 30 days")
    st.markdown("---")
    
if uploaded_file is None:
    st.info("Upload your retail sales CSV from the sidebar to open the analytics dashboard.")
    st.markdown("### Getting started")
    st.write("The application validates the uploaded data, summarizes sales performance, and generates recursive 30-day forecasts for a selected product and store.")
    st.stop()

# ------------------------------------------------------------
# Dataset loading and validation
# ------------------------------------------------------------
try:
    uploaded_file.seek(0)
    df = pd.read_csv(uploaded_file)
except Exception as exc:
    logger.exception("CSV file reading failed")
    st.error(f"Unable to read CSV file: {exc}")
    st.stop()

missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
if missing_columns:
    st.error("CSV is missing required columns: " + ", ".join(missing_columns))
    st.stop()

original_rows = len(df)
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["sales_qty"] = pd.to_numeric(df["sales_qty"], errors="coerce")
df = df.dropna(subset=REQUIRED_COLUMNS).copy()
invalid_rows = original_rows - len(df)
if df.empty:
    st.error("No valid sales records were found in the uploaded file.")
    st.stop()
if (df["sales_qty"] < 0).any():
    st.error("Sales quantity cannot be negative. Please correct the CSV and upload it again.")
    st.stop()
if df.duplicated(subset=["date", "product_id", "store_id"]).any():
    st.error("Duplicate product-store-date records were found. Please remove duplicates and upload again.")
    st.stop()

df["product_id"] = df["product_id"].astype(str)
df["store_id"] = df["store_id"].astype(str)
df = df.sort_values(["product_id", "store_id", "date"]).reset_index(drop=True)
logger.info("Dataset loaded | rows=%s | products=%s | stores=%s", len(df), df.product_id.nunique(), df.store_id.nunique())
st.markdown('<span class="status-pill">● Dataset validated successfully</span>', unsafe_allow_html=True)
if invalid_rows:
    st.caption(f"Note: {invalid_rows} rows with invalid or missing required values were excluded during validation.")

# ------------------------------------------------------------
# Global sales overview
# ------------------------------------------------------------
st.markdown('<div class="section-label">Business overview</div>', unsafe_allow_html=True)
metric_cols = st.columns(4)
metric_cols[0].metric("Total sales quantity", f"{df.sales_qty.sum():,.0f}")
metric_cols[1].metric("Sales records", f"{len(df):,}")
metric_cols[2].metric("Products", f"{df.product_id.nunique():,}")
metric_cols[3].metric("Stores", f"{df.store_id.nunique():,}")

# Sales overview charts
left, right = st.columns([1.55, 1])
with left:
    st.markdown("### Daily sales trend")
    daily_sales = df.groupby("date", as_index=False)["sales_qty"].sum().sort_values("date")
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(daily_sales["date"], daily_sales["sales_qty"], linewidth=2, color="#2867a8")
    ax.fill_between(daily_sales["date"], daily_sales["sales_qty"], alpha=0.10, color="#2867a8")
    ax.set_ylabel("Sales quantity")
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
with right:
    st.markdown("### Sales by product")
    product_sales = df.groupby("product_id")["sales_qty"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(product_sales.index, product_sales.values, color="#3978b8", width=.62)
    ax.set_ylabel("Sales quantity")
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with st.expander("View dataset preview"):
    st.dataframe(df.head(15), use_container_width=True, hide_index=True)

# ------------------------------------------------------------
# Product/store selection and historical data preparation
# ------------------------------------------------------------
st.markdown('<div class="section-label">Forecast configuration</div>', unsafe_allow_html=True)
st.markdown("### Select product and store")
sel1, sel2 = st.columns(2)
with sel1:
    product = st.selectbox("Product", sorted(df["product_id"].unique()))
with sel2:
    available_stores = sorted(df.loc[df["product_id"] == product, "store_id"].unique())
    store = st.selectbox("Store", available_stores)

selected_df = df[(df["product_id"] == product) & (df["store_id"] == store)].sort_values("date").copy()
selected_df = selected_df.set_index("date")
full_dates = pd.date_range(selected_df.index.min(), selected_df.index.max(), freq="D")
selected_df = selected_df.reindex(full_dates)
selected_df.index.name = "date"
selected_df["sales_qty"] = selected_df["sales_qty"].fillna(0).astype(float)

if len(selected_df) < 14:
    st.error("At least 14 historical days are required to calculate lag features and generate a forecast.")
    st.stop()
if len(selected_df) < 30:
    st.warning("Limited historical data: fewer than 30 days are available. The system will still generate a 30-day forecast, but predictions may be less reliable.")

hist1, hist2, hist3 = st.columns(3)
hist1.metric("Selected product", product)
hist2.metric("Selected store", store)
hist3.metric("Historical days", f"{len(selected_df):,}")

st.markdown("### Selected product-store sales history")
fig, ax = plt.subplots(figsize=(12, 3.6))
ax.plot(selected_df.index, selected_df["sales_qty"], color="#2867a8", linewidth=2)
ax.fill_between(selected_df.index, selected_df["sales_qty"].values, alpha=.10, color="#2867a8")
ax.set_ylabel("Sales quantity")
ax.grid(axis="y", alpha=.2)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
st.pyplot(fig, use_container_width=True)
plt.close(fig)

# ------------------------------------------------------------
# Model evaluation
# ------------------------------------------------------------
st.markdown('<div class="section-label">Model quality</div>', unsafe_allow_html=True)
st.markdown("### Random Forest model evaluation")
eval1, eval2, eval3 = st.columns(3)
eval1.metric("Average MAE", "3.64 units", help="Mean Absolute Error from three-fold recursive backtesting.")
eval2.metric("Average MAPE", "14.21%", help="Mean Absolute Percentage Error from three-fold recursive backtesting.")
eval3.metric("Approx. indicator", "85.79%", help="Calculated as 100% minus MAPE; this is an approximate indicator, not a formal accuracy score.")
st.caption("Metrics are overall results from three-fold recursive backtesting and are not calculated separately for the selected product-store pair.")

# ------------------------------------------------------------
# Recursive forecast
# ------------------------------------------------------------
st.markdown('<div class="section-label">Demand forecast</div>', unsafe_allow_html=True)
st.markdown("### Next 30 days sales forecast")
st.write("Generate a recursive forecast using the saved Random Forest pipeline and the selected product-store sales history.")
if st.button("Generate 30-day forecast", type="primary", use_container_width=False):
    history = selected_df["sales_qty"].astype(float).tolist()
    last_date = selected_df.index.max()
    forecast_results = []

    for day in range(1, 31):
        forecast_date = last_date + pd.Timedelta(days=day)
        values = history
        features = pd.DataFrame([{
            "product_id": product,
            "store_id": store,
            "day_of_week": forecast_date.dayofweek,
            "is_weekend": int(forecast_date.dayofweek >= 5),
            "month": forecast_date.month,
            "lag_1": values[-1],
            "lag_7": values[-7],
            "lag_14": values[-14],
            "moving_avg_7": float(np.mean(values[-7:])),
            "moving_avg_14": float(np.mean(values[-14:])),
        }])
        prediction = max(0.0, float(model.predict(features)[0]))
        forecast_results.append({
            "date": forecast_date,
            "product_id": product,
            "store_id": store,
            "predicted_sales": round(prediction, 2),
        })
        history.append(prediction)

    forecast_df = pd.DataFrame(forecast_results)
    
       # Save forecast locally
    os.makedirs("reports", exist_ok=True)

    forecast_path = os.path.join(
        "reports",
        "retail_30_day_forecast.csv"
    )

    forecast_df.to_csv(forecast_path, index=False)

    logger.info("Forecast CSV saved locally: %s", forecast_path)

    # Upload forecast CSV to AWS S3
    try:
        s3 = boto3.client("s3", region_name="ap-south-1")

        s3.upload_file(
            forecast_path,
            "cloud-retail-sales-forecaster-vishal-2026",
            "forecasts/retail_30_day_forecast.csv"
        )

        logger.info("Forecast uploaded to AWS S3 successfully")
        st.success("Forecast successfully uploaded to AWS S3!")

    except Exception as e:
        logger.exception("AWS S3 upload failed")
        st.error(f"S3 upload failed: {e}")

    logger.info(
        "30-day forecast generated | product=%s | store=%s | records=%s",
        product, store, len(forecast_df)
    )

    st.session_state["latest_forecast"] = forecast_df
    st.session_state["latest_forecast_product"] = product
    st.session_state["latest_forecast_store"] = store
# Display the most recently generated forecast
forecast_df = st.session_state.get("latest_forecast")
if forecast_df is not None:
    if st.session_state.get("latest_forecast_product") != product or st.session_state.get("latest_forecast_store") != store:
        st.info("The saved forecast belongs to a different product/store selection. Generate a new forecast for the current selection.")
    else:
        st.success("30-day forecast generated successfully.")
        fc1, fc2, fc3 = st.columns(3)
        fc1.metric("Forecast total", f"{forecast_df.predicted_sales.sum():,.2f}")
        fc2.metric("Average daily forecast", f"{forecast_df.predicted_sales.mean():,.2f}")
        fc3.metric("Forecast horizon", "30 days")

        # Empirical absolute-error band from recursive backtesting residuals
        forecast_error = 3.64
        band_description = "Fallback illustrative band ±3.64 units; backtesting residuals were unavailable."
        if BACKTEST_PATH.exists():
            try:
                backtest_df = pd.read_csv(BACKTEST_PATH)
                needed = {"product_id", "store_id", "sales_qty", "predicted_sales"}
                if needed.issubset(backtest_df.columns):
                    matched = backtest_df[(backtest_df.product_id.astype(str) == str(product)) & (backtest_df.store_id.astype(str) == str(store))]
                    error_data = matched if len(matched) >= 10 else backtest_df
                    if len(error_data) >= 10:
                        errors = np.abs(pd.to_numeric(error_data.sales_qty, errors="coerce") - pd.to_numeric(error_data.predicted_sales, errors="coerce")).dropna().to_numpy()
                        if len(errors):
                            forecast_error = float(np.quantile(errors, .90))
                            band_description = f"Empirical error band: ±{forecast_error:.2f} units (90th percentile of historical absolute errors). This is not a calibrated statistical confidence interval."
            except Exception:
                logger.exception("Could not read backtesting residuals")
                st.warning("Backtesting residuals could not be read; using the fallback illustrative band.")
        st.caption(band_description)
        upper_band = forecast_df.predicted_sales + forecast_error
        lower_band = np.maximum(0, forecast_df.predicted_sales - forecast_error)

        st.markdown("### Historical sales vs forecast")
        fig, ax = plt.subplots(figsize=(12, 4.6))
        historical_plot = selected_df["sales_qty"].tail(30)
        ax.plot(historical_plot.index, historical_plot.values, label="Historical sales", color="#244f7d", linewidth=2)
        ax.plot(forecast_df.date, forecast_df.predicted_sales, label="30-day forecast", color="#e07a32", linewidth=2)
        ax.fill_between(forecast_df.date, lower_band, upper_band, color="#e07a32", alpha=.16, label="Empirical prediction band")
        ax.axvline(forecast_df.date.iloc[0], color="#8997a9", linestyle="--", linewidth=1)
        ax.set_ylabel("Sales quantity")
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False, ncol=3, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.markdown("### Forecast details")
        display_forecast = forecast_df.copy()
        display_forecast["date"] = pd.to_datetime(display_forecast["date"]).dt.strftime("%Y-%m-%d")
        st.dataframe(display_forecast, use_container_width=True, hide_index=True)

        csv_data = forecast_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download forecast CSV",
            data=csv_data,
            file_name=f"forecast_{product}_{store}_30_days.csv",
            mime="text/csv",
        )
else:
    st.info("Select a product and store, then click **Generate 30-day forecast** to view the prediction results.")

st.markdown("---")
st.caption("Cloud Retail Sales Forecaster | Random Forest pipeline | Recursive 30-day demand forecasting")
