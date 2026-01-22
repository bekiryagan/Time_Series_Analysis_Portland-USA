# Time Series Analysis Projects

**Author:** Bekir Yagan  
**Email:** bekiryagan@outlook.com

## Overview

This repository contains 8 comprehensive time series analysis projects using SARIMA (Seasonal AutoRegressive Integrated Moving Average) modeling techniques. Each project follows a consistent methodology for analyzing and forecasting time series data.

## Projects

### Original Project
1. **Portland Public Transportation** - Analysis of monthly ridership data for Portland's public transportation network (1973-1982)

### Additional Examples
2. **Airline Passengers** - Monthly airline passenger data analysis (1949-1960)
3. **Monthly Retail Sales** - Retail sales forecasting with holiday patterns (2015-2022)
4. **Temperature Data** - Monthly average temperature analysis for climate modeling (2010-2022)
5. **Electricity Consumption** - Energy demand forecasting with seasonal patterns (2012-2022)
6. **Website Traffic** - Web analytics and visitor prediction (2018-2023)
7. **Unemployment Rate** - Economic indicator forecasting with cyclical patterns (2010-2022)
8. **Hotel Bookings** - Tourism industry demand forecasting (2015-2023)

## Methodology

Each project follows these steps:

### Data Exploration
- (a) Import libraries (pandas, numpy, matplotlib, statsmodels)
- (b) Load and prepare data with proper datetime indexing
- (c) Plot the entire time series

### Model Selection
- (d) Perform additive and multiplicative seasonal decomposition
- (e) Analyze seasonality and determine the period
- (f) Select the model with most stationary residuals

### Data Transformation
- (g) Apply logarithmic transformation (when appropriate)

### Stationarity Testing
- (h) Display autocorrelogram of the transformed series
- (i) Apply first-order differencing (d=1)
- (j) Apply seasonal differencing (D=1)
- (k) Perform Augmented Dickey-Fuller (ADF) test

### Model Identification
- (l) Plot ACF and PACF with 36 lags
- (m) Determine SARIMA orders (p, d, q, P, D, Q, s)

### Forecasting
- (n) Fit SARIMAX model and display summary
- (o) Generate 12-month forecast with confidence intervals
- (p) Compare forecast with actual values

### Model Evaluation
- (q) Calculate prediction error and relative mean error
- (r) Conclude on model quality and bias

## Requirements

\`\`\`
pandas
numpy
matplotlib
statsmodels
\`\`\`

## Installation

\`\`\`bash
pip install pandas numpy matplotlib statsmodels
\`\`\`

## Usage

Run any of the analysis scripts:

\`\`\`bash
python examples/01_airline_passengers/airline_passengers_analysis.py
python examples/02_monthly_sales/monthly_sales_analysis.py
python examples/03_temperature_data/temperature_analysis.py
python examples/04_electricity_consumption/electricity_analysis.py
python examples/05_website_traffic/website_traffic_analysis.py
python examples/06_unemployment_rate/unemployment_analysis.py
python examples/07_hotel_bookings/hotel_bookings_analysis.py
\`\`\`

## Key Concepts Covered

- **Seasonal Decomposition**: Additive vs Multiplicative models
- **Stationarity Testing**: Augmented Dickey-Fuller (ADF) test
- **Differencing**: First-order (d) and seasonal (D) differencing
- **ACF/PACF Analysis**: Identifying AR and MA orders
- **SARIMA Modeling**: Parameter selection and model fitting
- **Forecasting**: Predictions with confidence intervals
- **Model Evaluation**: Prediction error and relative mean error

## License

This project is open source and available for educational purposes.

## Contact

For questions or collaboration, contact:
- **Email:** bekiryagan@outlook.com
- **Author:** Bekir Yagan
\`\`\`
