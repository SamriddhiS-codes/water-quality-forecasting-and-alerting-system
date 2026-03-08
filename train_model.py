import numpy as np
import pandas as pd
import datetime
import os
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_squared_error

df = pd.read_csv("output/fused_data.csv", parse_dates=['date'])
df = df.sort_values('date').reset_index(drop=True)

q_low = df['fecal_mean'].quantile(0.01)
q_high = df['fecal_mean'].quantile(0.99)
df = df[(df['fecal_mean'] >= q_low) & (df['fecal_mean'] <= q_high)].reset_index(drop=True)

for lag in range(1, 8): 
    df[f'fecal_lag{lag}'] = df['fecal_mean'].shift(lag)

for window in [3, 5, 7]:
    df[f'fecal_rollmean{window}'] = df['fecal_mean'].rolling(window).mean()

df['rain_sat'] = df['rainfall_mean'] * df['sat_index']

df['day_of_year'] = df['date'].dt.dayofyear
df['sin_day'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
df['cos_day'] = np.cos(2 * np.pi * df['day_of_year'] / 365)

df.dropna(inplace=True)

feature_cols = [c for c in df.columns if c not in ['date', 'fecal_mean', 'sat_image']]
X = df[feature_cols]
y = np.log1p(df['fecal_mean'])  

train_size = int(len(df) * 0.8)
X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]

tscv = TimeSeriesSplit(n_splits=5)

param_grid = {
    'n_estimators': [200, 500],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'max_features': ['sqrt', 0.7]
}

grid = GridSearchCV(
    RandomForestRegressor(random_state=42, n_jobs=-1),
    param_grid,
    cv=tscv,
    scoring='neg_root_mean_squared_error',
    verbose=1
)
grid.fit(X_train, y_train)

model = grid.best_estimator_
print("✅ Best Parameters:", grid.best_params_)

y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(np.expm1(y_test), np.expm1(y_pred)))
print(f"✅ Improved Model RMSE: {rmse:.2f}")

forecast_results = []
lag_values = df.iloc[train_size][[f'fecal_lag{i}' for i in range(1, 8)]].tolist()

for i in range(len(df)):
    row = df.iloc[i]
    X_new = row[feature_cols].values.reshape(1, -1)
    pred_log = model.predict(X_new)[0]
    pred = np.expm1(pred_log) 
    forecast_results.append((row['date'], pred))

future_days = 7
last_row = df.iloc[-1]
future_forecast = []
future_lag_values = lag_values.copy()

for i in range(future_days):
    next_date = last_row['date'] + pd.Timedelta(days=i+1)

    X_future = np.array([[last_row['pH_mean'], last_row['DO_mean'], last_row['rainfall_mean'],
                          last_row['sat_index'], *future_lag_values[-7:], last_row['rainfall_mean']*last_row['sat_index'],
                          last_row['day_of_year'], np.sin(2*np.pi*last_row['day_of_year']/365),
                          np.cos(2*np.pi*last_row['day_of_year']/365)]])

    pred_log = model.predict(X_future)[0]
    pred = np.expm1(pred_log)
    future_forecast.append((next_date, pred))

    future_lag_values = future_lag_values[1:] + [pred]

all_dates, all_preds = zip(*(forecast_results + future_forecast))
plt.figure(figsize=(12, 6))
plt.plot(df['date'], df['fecal_mean'], label='Historical', marker='o')
plt.plot(all_dates, all_preds, label='Forecast', color='red', linestyle='--', marker='x')
plt.xlabel("Date")
plt.ylabel("Fecal Coliform (cfu/100mL)")
plt.title("Water Quality Forecast (Improved Model)")
plt.legend()
plt.grid(True)
plt.show()

joblib.dump(model, "output/water_quality_model_improved.pkl")
print("✅ Improved model saved to output/water_quality_model_improved.pkl")

print("📈 Upcoming 7-day forecast:")
for d, f in future_forecast:
    print(f"{d.date()}: {round(f, 2)} cfu/100mL")

from sklearn.metrics import mean_squared_error

predicted_vals = [p for _, p in forecast_results]
actual_vals = df['fecal_mean'].values

rmse = mean_squared_error(actual_vals, predicted_vals, squared=False)

st.sidebar.subheader("📊 Model Performance")
st.sidebar.write(f"**RMSE:** {rmse:.2f} cfu/100mL")

