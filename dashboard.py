import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import timedelta
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import plotly.graph_objects as go

st.set_page_config(page_title="🌊 Water Quality Dashboard", layout="wide")
INVERSE_LOG_PREDICTIONS = False 

@st.cache_data
def load_data():
    df = pd.read_csv("output/fused_data.csv", parse_dates=['date'])
    df = df.sort_values('date').reset_index(drop=True)
    for lag in [1, 2, 3]:
        df[f'fecal_lag{lag}'] = df['fecal_mean'].shift(lag)
    df.dropna(inplace=True)
    return df

@st.cache_resource
def load_model():
    return joblib.load("output/water_quality_model.pkl")

df = load_data()
model = load_model()

feature_cols = ['pH_mean', 'DO_mean', 'rainfall_mean', 'sat_index',
                'fecal_lag1', 'fecal_lag2', 'fecal_lag3']

forecast_results = []
lag_values = df.iloc[0][['fecal_lag1', 'fecal_lag2', 'fecal_lag3']].tolist()

for i in range(len(df)):
    row = df.iloc[i]
    X_new_df = pd.DataFrame([[
        row['pH_mean'], row['DO_mean'], row['rainfall_mean'], row['sat_index'],
        lag_values[-1], lag_values[-2], lag_values[-3]
    ]], columns=feature_cols)
    pred_raw = model.predict(X_new_df)[0]
    pred = np.expm1(pred_raw) if INVERSE_LOG_PREDICTIONS else float(pred_raw)
    forecast_results.append((row['date'], pred))
    lag_values = [lag_values[-1], lag_values[-2], pred]

future_days = st.sidebar.slider("Forecast Days", 3, 14, 7)
last_row = df.iloc[-1]
future_forecast = []
future_lag_values = lag_values.copy()

for i in range(future_days):
    next_date = last_row['date'] + timedelta(days=i+1)
    X_future_df = pd.DataFrame([[
        last_row['pH_mean'], last_row['DO_mean'], last_row['rainfall_mean'], last_row['sat_index'],
        future_lag_values[-1], future_lag_values[-2], future_lag_values[-3]
    ]], columns=feature_cols)
    pred_raw = model.predict(X_future_df)[0]
    pred = np.expm1(pred_raw) if INVERSE_LOG_PREDICTIONS else float(pred_raw)
    future_forecast.append((next_date, pred))
    future_lag_values = [future_lag_values[-1], future_lag_values[-2], pred]

all_dates, all_preds = zip(*(forecast_results + future_forecast))

THRESHOLD = st.sidebar.number_input("Unsafe Threshold (cfu/100mL)", value=250)
alerts = [(d, p) for d, p in zip(all_dates, all_preds) if p > THRESHOLD]

predicted_vals = np.array([p for _, p in forecast_results], dtype=float)
actual_vals = df['fecal_mean'].to_numpy(dtype=float)

min_len = min(len(predicted_vals), len(actual_vals))
if len(predicted_vals) != len(actual_vals):
    st.sidebar.warning("Note: prediction/actual length mismatch — slicing to smallest length for metrics.")
predicted_vals = predicted_vals[:min_len]
actual_vals = actual_vals[:min_len]

rmse = float(np.sqrt(mean_squared_error(actual_vals, predicted_vals)))
mae = float(mean_absolute_error(actual_vals, predicted_vals))
r2 = float(r2_score(actual_vals, predicted_vals))

st.title("🌊 Water Quality Forecast Dashboard")
tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "📈 Forecast Chart", "⚠️ Alerts", "📌 Model Performance"])

with tab1:
    st.subheader("Key Indicators")
    col1, col2, col3 = st.columns(3)
    col1.metric("Latest Actual", f"{df['fecal_mean'].iloc[-1]:.2f} cfu/100mL")
    col2.metric("Latest Forecast", f"{all_preds[len(forecast_results)-1]:.2f} cfu/100mL")
    col3.metric(f"{future_days}-Day Avg Forecast", f"{np.mean([f for _, f in future_forecast]):.2f} cfu/100mL")

with tab2:
    st.subheader("Fecal Coliform Forecast (cfu/100mL)")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df['date'], y=df['fecal_mean'], mode='lines+markers',
                             name='Historical', line=dict(color='blue')))
    fig.add_trace(go.Scatter(x=all_dates, y=all_preds, mode='lines+markers',
                             name='Forecast', line=dict(color='red', dash='dash')))
    fig.add_hline(y=THRESHOLD, line_dash="dot", line_color="orange",
                  annotation_text=f"Unsafe Threshold ({THRESHOLD})", annotation_position="top right")
    fig.update_layout(title="Water Quality Forecast: Historical + Future",
                      xaxis_title="Date", yaxis_title="Fecal Coliform (cfu/100mL)",
                      template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.subheader(" Alerts")
    if alerts:
        alert_df = pd.DataFrame(alerts, columns=["Date", "Forecasted Value"])
        st.dataframe(alert_df.style.background_gradient(cmap="Reds"))
    else:
        st.success(" No unsafe levels detected in the forecast.")

with tab4:
    st.subheader("Model Performance Metrics")
    col1, col2, col3 = st.columns(3)
    col1.metric("RMSE", f"{rmse:.2f}")
    col2.metric("MAE", f"{mae:.2f}")
    col3.metric("R² Score", f"{r2:.2f}")

st.subheader("📈 Upcoming Forecast")
for d, f in future_forecast:
    status = "⚠️ Unsafe" if f > THRESHOLD else " Safe"
    st.write(f"{d.date()}: {round(f,2)} cfu/100mL - {status}")






