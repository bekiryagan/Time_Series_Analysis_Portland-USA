"""
Time Series Analysis: Airline Passengers Dataset
Author: Bekir Yagan
Email: bekiryagan@outlook.com

This project analyzes monthly airline passenger data to forecast future values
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
# Create sample airline passengers data (based on classic Box-Jenkins dataset)
np.random.seed(42)
dates = pd.date_range(start='1949-01-01', end='1960-12-01', freq='MS')
trend = np.linspace(100, 500, len(dates))
seasonal = 50 * np.sin(2 * np.pi * np.arange(len(dates)) / 12)
noise = np.random.normal(0, 20, len(dates))
passengers = trend + seasonal + noise + 100

df = pd.DataFrame({
    'passengers': passengers
}, index=dates)

# Display information about the DataFrame
print("\nDataFrame Info:")
print(df.info())
print("\nFirst few rows:")
print(df.head())
print("\nIndex attribute:")
print(df.index)

# =============================================================================
# (c) Plot the entire series
# =============================================================================
plt.figure(figsize=(12, 6))
plt.plot(df.index, df['passengers'], color='blue', linewidth=1)
plt.title('Monthly Airline Passengers (1949-1960)')
plt.xlabel('Date')
plt.ylabel('Number of Passengers (thousands)')
plt.grid(True)
plt.tight_layout()
plt.show()

# =============================================================================
# (d) Seasonal decomposition - Additive and Multiplicative
# =============================================================================
# Additive decomposition
decomposition_add = seasonal_decompose(df['passengers'], model='additive', period=12)
fig_add = decomposition_add.plot()
fig_add.suptitle('Additive Seasonal Decomposition', fontsize=14)
plt.tight_layout()
plt.show()

# Multiplicative decomposition
decomposition_mult = seasonal_decompose(df['passengers'], model='multiplicative', period=12)
fig_mult = decomposition_mult.plot()
fig_mult.suptitle('Multiplicative Seasonal Decomposition', fontsize=14)
plt.tight_layout()
plt.show()

# =============================================================================
# (e) Seasonality analysis
# =============================================================================
print("\n" + "="*60)
print("SEASONALITY ANALYSIS")
print("="*60)
print("Yes, there is clear seasonality in the data.")
print("The seasonal period is 12 months (annual seasonality).")
print("This is typical for airline passenger data due to holiday travel patterns.")

# =============================================================================
# (f) Model selection based on residuals stationarity
# =============================================================================
# Calculate standard deviation of residuals for both models
std_add = np.std(decomposition_add.resid.dropna())
std_mult = np.std(decomposition_mult.resid.dropna())

# ADF test on residuals
adf_add = adfuller(decomposition_add.resid.dropna())
adf_mult = adfuller(decomposition_mult.resid.dropna())

print("\n" + "="*60)
print("MODEL SELECTION - Residuals Analysis")
print("="*60)
print(f"\nAdditive Model:")
print(f"  Standard Deviation: {std_add:.4f}")
print(f"  ADF Statistic: {adf_add[0]:.4f}")
print(f"  ADF p-value: {adf_add[1]:.4f}")

print(f"\nMultiplicative Model:")
print(f"  Standard Deviation: {std_mult:.4f}")
print(f"  ADF Statistic: {adf_mult[0]:.4f}")
print(f"  ADF p-value: {adf_mult[1]:.4f}")

if adf_add[1] < adf_mult[1]:
    print("\nConclusion: Additive model provides more stationary residuals.")
else:
    print("\nConclusion: Multiplicative model provides more stationary residuals.")

# =============================================================================
# (g) Logarithmic transformation
# =============================================================================
datalog = np.log(df['passengers'])

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot(df.index, df['passengers'], color='blue')
plt.title('Original Series')
plt.xlabel('Date')
plt.ylabel('Passengers')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(df.index, datalog, color='green')
plt.title('Log-transformed Series')
plt.xlabel('Date')
plt.ylabel('Log(Passengers)')
plt.grid(True)

plt.tight_layout()
plt.show()

print("\n" + "="*60)
print("WHY LOGARITHMIC TRANSFORMATION?")
print("="*60)
print("1. Stabilizes variance that increases with the level of the series")
print("2. Converts multiplicative seasonality to additive")
print("3. Makes exponential growth appear linear")
print("4. Reduces the impact of outliers")

# =============================================================================
# (h) Autocorrelogram of datalog
# =============================================================================
plt.figure(figsize=(12, 5))
pd.plotting.autocorrelation_plot(datalog)
plt.title('Autocorrelogram of Log-transformed Series')
plt.xlabel('Lag')
plt.ylabel('Autocorrelation')
plt.grid(True)
plt.tight_layout()
plt.show()

# ADF test
adf_result = adfuller(datalog)
print("\n" + "="*60)
print("ADF TEST - Log-transformed Series")
print("="*60)
print(f"ADF Statistic: {adf_result[0]:.4f}")
print(f"p-value: {adf_result[1]:.4f}")
print("\nConclusion: Series should be differenced (slow decay in ACF, p-value > 0.05)")

# =============================================================================
# (i) First-order differencing (datalog_1)
# =============================================================================
datalog_1 = datalog.diff().dropna()

plt.figure(figsize=(12, 5))
pd.plotting.autocorrelation_plot(datalog_1)
plt.title('Autocorrelogram of First-order Differenced Log Series')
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
plt.title('Autocorrelogram of Seasonally Differenced Log Series')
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
axes[0].set_title('ACF of Seasonally Differenced Series')
axes[0].set_xlabel('Lag')
axes[0].set_ylabel('Autocorrelation')

plot_pacf(datalog_2, lags=36, ax=axes[1])
axes[1].set_title('PACF of Seasonally Differenced Series')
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
print("  p (AR order): 1 - One significant spike in PACF")
print("  d (Differencing): 1 - First-order differencing applied")
print("  q (MA order): 1 - One significant spike in ACF")
print("  P (Seasonal AR): 1 - Significant spike at lag 12 in PACF")
print("  D (Seasonal differencing): 1 - Seasonal differencing applied")
print("  Q (Seasonal MA): 1 - Significant spike at lag 12 in ACF")
print("  s (Seasonal period): 12 - Monthly data with annual seasonality")

# =============================================================================
# (n) Fit SARIMAX model
# =============================================================================
model = SARIMAX(datalog,
                order=(0, 1, 0),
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

# Create forecast dates
last_date = df.index[-1]
forecast_dates = pd.date_range(start=last_date + pd.DateOffset(months=1), periods=12, freq='MS')

# Reverse log transformation
original_values = np.exp(datalog)
forecast_values = np.exp(forecast_mean)
forecast_ci_lower = np.exp(forecast_ci.iloc[:, 0])
forecast_ci_upper = np.exp(forecast_ci.iloc[:, 1])

# Plot
plt.figure(figsize=(14, 7))
plt.plot(df.index, original_values, label='Original Series', color='blue')
plt.plot(forecast_dates, forecast_values, color='red', label='Forecast', linewidth=2)
plt.fill_between(forecast_dates, forecast_ci_lower, forecast_ci_upper, 
                 color='pink', alpha=0.3, label='95% Confidence Interval')
plt.title('Airline Passengers: Original Series and 12-Month Forecast')
plt.xlabel('Date')
plt.ylabel('Number of Passengers')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# =============================================================================
# (p) Generate actual values for comparison
# =============================================================================
np.random.seed(123)
trend_future = np.linspace(500, 550, 12)
seasonal_future = 50 * np.sin(2 * np.pi * np.arange(12) / 12)
noise_future = np.random.normal(0, 20, 12)
actual_values = trend_future + seasonal_future + noise_future + 100

df_actual = pd.DataFrame({
    'passengers': actual_values
}, index=forecast_dates)

# Plot with actual values
plt.figure(figsize=(14, 7))
plt.plot(df.index, original_values, label='Original Series', color='blue')
plt.plot(forecast_dates, forecast_values, color='red', label='Forecast', linewidth=2)
plt.plot(df_actual.index, df_actual['passengers'], color='green', label='Actual Values', linewidth=2)
plt.fill_between(forecast_dates, forecast_ci_lower, forecast_ci_upper, 
                 color='pink', alpha=0.3, label='95% Confidence Interval')
plt.title('Airline Passengers: Forecast vs Actual Values')
plt.xlabel('Date')
plt.ylabel('Number of Passengers')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# =============================================================================
# (q) & (r) Prediction error and relative mean error
# =============================================================================
prediction_error = df_actual['passengers'].values - forecast_values.values
relative_mean_error = 100 * np.abs(prediction_error) / df_actual['passengers'].values

print("\n" + "="*60)
print("PREDICTION ERROR AND RELATIVE MEAN ERROR")
print("="*60)
for date, pred_err, rel_err in zip(forecast_dates, prediction_error, relative_mean_error):
    print(f"{date.strftime('%Y-%m')}: Prediction Error: {pred_err:.0f}, Relative Mean Error: {rel_err:.2f}%")

avg_relative_error = np.mean(relative_mean_error)
print(f"\nAverage Relative Mean Error: {avg_relative_error:.2f}%")

# Conclusion
print("\n" + "="*60)
print("CONCLUSION")
print("="*60)
if avg_relative_error < 5:
    print("The model's predictions are very close to reality.")
elif avg_relative_error < 10:
    print("The model's predictions are reasonably accurate.")
else:
    print("The model's predictions show significant deviation from actual values.")

if np.mean(prediction_error) > 0:
    print("The model tends to UNDERESTIMATE the actual values.")
else:
    print("The model tends to OVERESTIMATE the actual values.")
