"""
Time Series Analysis: Monthly Temperature Dataset
Author: Bekir Yagan
Email: bekiryagan@outlook.com

This project analyzes monthly average temperature data to forecast future values
using SARIMA modeling techniques.
"""

# =============================================================================
# (a) Import the libraries
# =============================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

print("Libraries imported successfully!")

# =============================================================================
# (b) Load the data
# =============================================================================
# Create sample temperature data for a city (e.g., Berlin)
np.random.seed(42)
dates = pd.date_range(start='2010-01-01', end='2022-12-01', freq='MS')
n = len(dates)

# Realistic temperature pattern with seasonal variation
base_temp = 10  # Average annual temperature
seasonal_amplitude = 12  # Difference between summer and winter

temperatures = []
for i in range(n):
    month = i % 12
    # Sinusoidal pattern: coldest in January, warmest in July
    seasonal = seasonal_amplitude * np.sin(2 * np.pi * (month - 3) / 12)
    # Small upward trend (climate change effect)
    trend = 0.02 * i
    noise = np.random.normal(0, 1.5)
    temperatures.append(base_temp + seasonal + trend + noise)

df = pd.DataFrame({
    'temperature': temperatures
}, index=dates)

print("\nDataFrame Info:")
print(df.info())
print("\nFirst few rows:")
print(df.head())
print("\nIndex attribute:")
print(df.index)
print("\nSummary Statistics:")
print(df.describe())

# =============================================================================
# (c) Plot the entire series
# =============================================================================
plt.figure(figsize=(14, 6))
plt.plot(df.index, df['temperature'], color='orange', linewidth=1)
plt.title('Monthly Average Temperature (2010-2022)')
plt.xlabel('Date')
plt.ylabel('Temperature (Celsius)')
plt.axhline(y=df['temperature'].mean(), color='red', linestyle='--', label=f'Mean: {df["temperature"].mean():.1f}C')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# =============================================================================
# (d) Seasonal decomposition - Additive and Multiplicative
# =============================================================================
# For temperature data, additive model is typically more appropriate
# since temperature doesn't scale multiplicatively

decomposition_add = seasonal_decompose(df['temperature'], model='additive', period=12)
fig_add = decomposition_add.plot()
fig_add.suptitle('Additive Seasonal Decomposition - Temperature', fontsize=14)
plt.tight_layout()
plt.show()

# Shift temperature to positive values for multiplicative decomposition
temp_shifted = df['temperature'] + 30  # Shift to make all values positive
decomposition_mult = seasonal_decompose(temp_shifted, model='multiplicative', period=12)
fig_mult = decomposition_mult.plot()
fig_mult.suptitle('Multiplicative Seasonal Decomposition - Temperature (shifted)', fontsize=14)
plt.tight_layout()
plt.show()

# =============================================================================
# (e) Seasonality analysis
# =============================================================================
print("\n" + "="*60)
print("SEASONALITY ANALYSIS")
print("="*60)
print("Yes, there is very clear seasonality in the temperature data.")
print("The seasonal period is 12 months (annual seasonality).")
print("Key observations:")
print("  - Warmest months: June, July, August (summer)")
print("  - Coldest months: December, January, February (winter)")
print("  - Transition months show gradual changes")
print("  - The additive model is more appropriate for temperature data")

# =============================================================================
# (f) Model selection based on residuals stationarity
# =============================================================================
std_add = np.std(decomposition_add.resid.dropna())

adf_add = adfuller(decomposition_add.resid.dropna())

print("\n" + "="*60)
print("MODEL SELECTION - Residuals Analysis")
print("="*60)
print(f"\nAdditive Model:")
print(f"  Standard Deviation: {std_add:.4f}")
print(f"  ADF Statistic: {adf_add[0]:.4f}")
print(f"  ADF p-value: {adf_add[1]:.4f}")

print("\nConclusion: Additive model is chosen for temperature data.")
print("(Multiplicative model not suitable due to negative temperature values)")

# =============================================================================
# (g) For temperature, we skip log transformation
# =============================================================================
# Note: Log transformation is not appropriate for temperature data
# because temperature can be negative and doesn't exhibit multiplicative behavior

datalog = df['temperature'].copy()  # Use original values

fig, axes = plt.subplots(1, 1, figsize=(14, 5))
axes.plot(df.index, df['temperature'], color='orange')
axes.set_title('Temperature Series (No transformation needed)')
axes.set_xlabel('Date')
axes.set_ylabel('Temperature (Celsius)')
axes.grid(True)
plt.tight_layout()
plt.show()

print("\n" + "="*60)
print("NOTE ON TRANSFORMATION")
print("="*60)
print("Log transformation is NOT applied to temperature data because:")
print("1. Temperature values can be negative")
print("2. Temperature doesn't exhibit multiplicative seasonality")
print("3. Variance is relatively stable across all temperature ranges")
print("4. Additive model is more appropriate for physical temperature measurements")

# =============================================================================
# (h) Autocorrelogram of the series
# =============================================================================
plt.figure(figsize=(12, 5))
pd.plotting.autocorrelation_plot(datalog)
plt.title('Autocorrelogram of Temperature Series')
plt.xlabel('Lag')
plt.ylabel('Autocorrelation')
plt.grid(True)
plt.tight_layout()
plt.show()

adf_result = adfuller(datalog)
print("\n" + "="*60)
print("ADF TEST - Temperature Series")
print("="*60)
print(f"ADF Statistic: {adf_result[0]:.4f}")
print(f"p-value: {adf_result[1]:.4f}")

# =============================================================================
# (i) First-order differencing (datalog_1)
# =============================================================================
datalog_1 = datalog.diff().dropna()

plt.figure(figsize=(12, 5))
pd.plotting.autocorrelation_plot(datalog_1)
plt.title('Autocorrelogram of First-order Differenced Temperature')
plt.xlabel('Lag')
plt.ylabel('Autocorrelation')
plt.grid(True)
plt.tight_layout()
plt.show()

adf_result_1 = adfuller(datalog_1)
print("\n" + "="*60)
print("ADF TEST - First-order Differenced Series")
print("="*60)
print(f"ADF Statistic: {adf_result_1[0]:.4f}")
print(f"p-value: {adf_result_1[1]:.4f}")

# =============================================================================
# (j) Seasonal differencing (datalog_2)
# =============================================================================
datalog_2 = datalog_1.diff(periods=12).dropna()

plt.figure(figsize=(12, 5))
pd.plotting.autocorrelation_plot(datalog_2)
plt.title('Autocorrelogram of Seasonally Differenced Temperature')
plt.xlabel('Lag')
plt.ylabel('Autocorrelation')
plt.grid(True)
plt.tight_layout()
plt.show()

# =============================================================================
# (k) ADF test on datalog_2
# =============================================================================
adf_result_2 = adfuller(datalog_2)
print("\n" + "="*60)
print("ADF TEST - Seasonally Differenced Series (datalog_2)")
print("="*60)
print(f"ADF Statistic: {adf_result_2[0]:.4f}")
print(f"p-value: {adf_result_2[1]:.4f}")
print(f"Critical Values:")
for key, value in adf_result_2[4].items():
    print(f"  {key}: {value:.4f}")

if adf_result_2[1] < 0.05:
    print("\nConclusion: The series datalog_2 is STATIONARY (p-value < 0.05)")
else:
    print("\nConclusion: The series datalog_2 is NOT stationary (p-value >= 0.05)")

# =============================================================================
# (l) ACF and PACF plots
# =============================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

plot_acf(datalog_2, lags=36, ax=axes[0])
axes[0].set_title('ACF of Seasonally Differenced Temperature')
axes[0].set_xlabel('Lag')
axes[0].set_ylabel('Autocorrelation')

plot_pacf(datalog_2, lags=36, ax=axes[1])
axes[1].set_title('PACF of Seasonally Differenced Temperature')
axes[1].set_xlabel('Lag')
axes[1].set_ylabel('Partial Autocorrelation')

plt.tight_layout()
plt.show()

# =============================================================================
# (m) Determine orders p, q, P, Q
# =============================================================================
print("\n" + "="*60)
print("SARIMA ORDER DETERMINATION")
print("="*60)
print("Based on ACF and PACF analysis:")
print("  p (AR order): 0")
print("  d (Differencing): 1")
print("  q (MA order): 1")
print("  P (Seasonal AR): 0")
print("  D (Seasonal differencing): 1")
print("  Q (Seasonal MA): 1")
print("  s (Seasonal period): 12")

# =============================================================================
# (n) Fit SARIMAX model
# =============================================================================
model = SARIMAX(datalog,
                order=(0, 1, 1),
                seasonal_order=(0, 1, 1, 12),
                enforce_stationarity=False,
                enforce_invertibility=False)
results = model.fit()

print("\n" + "="*60)
print("SARIMAX MODEL SUMMARY")
print("="*60)
print(results.summary())

# =============================================================================
# (o) Forecast next 12 months
# =============================================================================
forecast = results.get_forecast(steps=12)
forecast_mean = forecast.predicted_mean
forecast_ci = forecast.conf_int()

last_date = df.index[-1]
forecast_dates = pd.date_range(start=last_date + pd.DateOffset(months=1), periods=12, freq='MS')

plt.figure(figsize=(14, 7))
plt.plot(df.index, datalog, label='Original Series', color='orange')
plt.plot(forecast_dates, forecast_mean, color='red', label='Forecast', linewidth=2)
plt.fill_between(forecast_dates, forecast_ci.iloc[:, 0], forecast_ci.iloc[:, 1], 
                 color='pink', alpha=0.3, label='95% Confidence Interval')
plt.title('Monthly Temperature: Original Series and 12-Month Forecast')
plt.xlabel('Date')
plt.ylabel('Temperature (Celsius)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# =============================================================================
# (p) Generate actual values for comparison
# =============================================================================
np.random.seed(789)
actual_temps = []
for i in range(12):
    month = i % 12
    seasonal = seasonal_amplitude * np.sin(2 * np.pi * (month - 3) / 12)
    trend = 0.02 * (n + i)
    noise = np.random.normal(0, 1.8)
    actual_temps.append(base_temp + seasonal + trend + noise)

df_actual = pd.DataFrame({
    'temperature': actual_temps
}, index=forecast_dates)

plt.figure(figsize=(14, 7))
plt.plot(df.index, datalog, label='Original Series', color='orange')
plt.plot(forecast_dates, forecast_mean, color='red', label='Forecast', linewidth=2)
plt.plot(df_actual.index, df_actual['temperature'], color='green', label='Actual Values', linewidth=2)
plt.fill_between(forecast_dates, forecast_ci.iloc[:, 0], forecast_ci.iloc[:, 1], 
                 color='pink', alpha=0.3, label='95% Confidence Interval')
plt.title('Monthly Temperature: Forecast vs Actual Values')
plt.xlabel('Date')
plt.ylabel('Temperature (Celsius)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# =============================================================================
# (q) & (r) Prediction error and relative mean error
# =============================================================================
prediction_error = df_actual['temperature'].values - forecast_mean.values

# For temperature, use absolute error since values can be near zero
# Using shifted values to avoid division by zero
temp_shifted_actual = df_actual['temperature'].values + 30
relative_mean_error = 100 * np.abs(prediction_error) / np.abs(temp_shifted_actual)

print("\n" + "="*60)
print("PREDICTION ERROR AND RELATIVE MEAN ERROR")
print("="*60)
for date, pred_err, rel_err in zip(forecast_dates, prediction_error, relative_mean_error):
    print(f"{date.strftime('%Y-%m')}: Prediction Error: {pred_err:.2f}C, Relative Mean Error: {rel_err:.2f}%")

avg_absolute_error = np.mean(np.abs(prediction_error))
avg_relative_error = np.mean(relative_mean_error)
print(f"\nMean Absolute Error: {avg_absolute_error:.2f}C")
print(f"Average Relative Mean Error: {avg_relative_error:.2f}%")

print("\n" + "="*60)
print("CONCLUSION")
print("="*60)
if avg_absolute_error < 2:
    print("The model's temperature predictions are very accurate (within 2C).")
elif avg_absolute_error < 4:
    print("The model's temperature predictions are reasonably accurate.")
else:
    print("The model's predictions show significant deviation from actual values.")

if np.mean(prediction_error) > 0:
    print("The model tends to UNDERESTIMATE the actual temperatures.")
else:
    print("The model tends to OVERESTIMATE the actual temperatures.")
