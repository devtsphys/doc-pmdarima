# Python pmdarima Complete Reference Guide

## Overview

pmdarima is a statistical library designed to fill the void in Python’s time series analysis capabilities. It brings R’s `auto.arima` functionality to Python, providing automated ARIMA modeling and various time series utilities.

## Installation

```bash
pip install pmdarima
```

-----

## Core Functions & Classes

### 1. Auto ARIMA - Main Function

#### `auto_arima()`

Automatically discovers optimal ARIMA model orders.

**Key Parameters:**

- `y`: Time series data (array-like)
- `X`: Exogenous variables (optional)
- `start_p`, `start_q`: Starting values for p and q
- `max_p`, `max_q`: Maximum values for p and q
- `d`: Order of first-differencing (None for auto-detection)
- `start_P`, `start_Q`: Seasonal starting values
- `max_P`, `max_Q`: Seasonal maximum values
- `D`: Seasonal differencing order
- `m`: Seasonal period (12 for monthly, 4 for quarterly, etc.)
- `seasonal`: Boolean to enable seasonal components
- `stationary`: Force stationarity
- `information_criterion`: ‘aic’, ‘aicc’, ‘bic’, ‘hqic’, ‘oob’
- `trace`: Print status updates
- `error_action`: ‘ignore’, ‘raise’, ‘warn’
- `stepwise`: Use stepwise algorithm (faster)
- `n_jobs`: Number of parallel jobs
- `suppress_warnings`: Suppress convergence warnings

-----

## Complete Methods Table

|Method                    |Class        |Description                          |
|--------------------------|-------------|-------------------------------------|
|`fit()`                   |ARIMA        |Fit the ARIMA model to training data |
|`predict()`               |ARIMA        |Generate forecasts for n periods     |
|`predict_in_sample()`     |ARIMA        |Generate in-sample predictions       |
|`update()`                |ARIMA        |Update model with new observations   |
|`summary()`               |ARIMA        |Get statistical summary of model     |
|`plot_diagnostics()`      |ARIMA        |Generate diagnostic plots            |
|`aic()`                   |ARIMA        |Return Akaike Information Criterion  |
|`aicc()`                  |ARIMA        |Return corrected AIC                 |
|`bic()`                   |ARIMA        |Return Bayesian Information Criterion|
|`arima_res_`              |ARIMA        |Access underlying statsmodels result |
|`order`                   |ARIMA        |Get (p,d,q) order                    |
|`seasonal_order`          |ARIMA        |Get seasonal (P,D,Q,m) order         |
|`ndiffs()`                |arima        |Estimate number of differences needed|
|`nsdiffs()`               |arima        |Estimate seasonal differences needed |
|`is_constant()`           |arima        |Check if series is constant          |
|`ADFTest()`               |stationarity |Augmented Dickey-Fuller test         |
|`PPTest()`                |stationarity |Phillips-Perron test                 |
|`KPSSTest()`              |stationarity |KPSS stationarity test               |
|`CHTest()`                |seasonal     |Canova-Hansen seasonality test       |
|`OCSBTest()`              |seasonal     |OCSB seasonality test                |
|`acf()`                   |utils        |Compute autocorrelation function     |
|`pacf()`                  |utils        |Compute partial autocorrelation      |
|`decompose()`             |preprocessing|Seasonal decomposition               |
|`BoxCoxEndogTransformer()`|preprocessing|Box-Cox transformation               |
|`FourierFeaturizer()`     |preprocessing|Generate Fourier terms               |
|`DateFeaturizer()`        |preprocessing|Extract date features                |

-----

## Extensive Examples

### Example 1: Basic Auto ARIMA

```python
import pmdarima as pm
from pmdarima.datasets import load_airpassengers

# Load data
data = load_airpassengers()

# Fit auto ARIMA
model = pm.auto_arima(data, 
                      seasonal=True, 
                      m=12,
                      trace=True,
                      error_action='ignore',
                      suppress_warnings=True,
                      stepwise=True)

print(model.summary())

# Forecast
forecast, conf_int = model.predict(n_periods=24, return_conf_int=True)
print(forecast)
```

### Example 2: Train-Test Split with Evaluation

```python
import pmdarima as pm
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Load data
data = pm.datasets.load_airpassengers()

# Split data
train, test = data[:120], data[120:]

# Fit model
model = pm.auto_arima(train,
                      seasonal=True,
                      m=12,
                      start_p=1, start_q=1,
                      max_p=3, max_q=3,
                      d=None,  # Let auto_arima determine
                      start_P=1, start_Q=1,
                      max_P=2, max_Q=2,
                      information_criterion='aic',
                      trace=True,
                      error_action='ignore',
                      suppress_warnings=True)

# Forecast
forecast = model.predict(n_periods=len(test))

# Evaluate
mse = mean_squared_error(test, forecast)
mae = mean_absolute_error(test, forecast)
print(f"MSE: {mse:.2f}, MAE: {mae:.2f}")
```

### Example 3: Using Exogenous Variables

```python
import pmdarima as pm
import numpy as np
import pandas as pd

# Create sample data
np.random.seed(42)
n = 200
dates = pd.date_range('2020-01-01', periods=n, freq='D')
exog = np.random.randn(n, 2)  # Two exogenous variables
y = 10 + 0.5*exog[:, 0] - 0.3*exog[:, 1] + np.random.randn(n)

# Split data
train_y, test_y = y[:180], y[180:]
train_exog, test_exog = exog[:180], exog[180:]

# Fit model with exogenous variables
model = pm.auto_arima(train_y,
                      X=train_exog,
                      seasonal=False,
                      trace=True)

# Forecast with exogenous variables
forecast = model.predict(n_periods=len(test_y), X=test_exog)
```

### Example 4: Stepwise vs Grid Search

```python
import pmdarima as pm
import time

data = pm.datasets.load_airpassengers()

# Stepwise (faster)
start = time.time()
model_step = pm.auto_arima(data, seasonal=True, m=12, 
                           stepwise=True, trace=False)
stepwise_time = time.time() - start

# Grid search (more thorough)
start = time.time()
model_grid = pm.auto_arima(data, seasonal=True, m=12, 
                           stepwise=False, trace=False)
grid_time = time.time() - start

print(f"Stepwise: {model_step.order}, Time: {stepwise_time:.2f}s")
print(f"Grid: {model_grid.order}, Time: {grid_time:.2f}s")
```

### Example 5: Model Diagnostics

```python
import pmdarima as pm
import matplotlib.pyplot as plt

# Fit model
data = pm.datasets.load_airpassengers()
model = pm.auto_arima(data, seasonal=True, m=12)

# Plot diagnostics
model.plot_diagnostics(figsize=(12, 8))
plt.tight_layout()
plt.show()

# Statistical summary
print(model.summary())

# Information criteria
print(f"AIC: {model.aic()}")
print(f"BIC: {model.bic()}")
print(f"AICC: {model.aicc()}")
```

### Example 6: In-Sample Predictions

```python
import pmdarima as pm
import matplotlib.pyplot as plt

data = pm.datasets.load_airpassengers()
model = pm.auto_arima(data[:120], seasonal=True, m=12)

# In-sample predictions
in_sample_preds = model.predict_in_sample()

# Plot
plt.figure(figsize=(12, 6))
plt.plot(data[:120], label='Actual')
plt.plot(in_sample_preds, label='In-sample predictions', alpha=0.7)
plt.legend()
plt.title('In-Sample Predictions')
plt.show()
```

### Example 7: Model Updating

```python
import pmdarima as pm

data = pm.datasets.load_airpassengers()

# Initial fit
model = pm.auto_arima(data[:100], seasonal=True, m=12)

# Update model with new observations
for new_obs in data[100:110]:
    model.update(new_obs)
    
# Make forecast after updates
forecast = model.predict(n_periods=12)
```

### Example 8: Testing for Differencing

```python
from pmdarima.arima import ndiffs, nsdiffs
import pmdarima as pm

data = pm.datasets.load_airpassengers()

# Estimate number of differences needed
n_adf = ndiffs(data, test='adf')
n_kpss = ndiffs(data, test='kpss')
n_pp = ndiffs(data, test='pp')

print(f"ADF test suggests d={n_adf}")
print(f"KPSS test suggests d={n_kpss}")
print(f"PP test suggests d={n_pp}")

# Seasonal differences
n_seas = nsdiffs(data, m=12, test='ocsb')
print(f"Seasonal differences D={n_seas}")
```

### Example 9: Stationarity Tests

```python
from pmdarima.arima.stationarity import ADFTest, KPSSTest, PPTest
import pmdarima as pm

data = pm.datasets.load_airpassengers()

# ADF Test
adf = ADFTest(alpha=0.05)
p_val, should_diff = adf.should_diff(data)
print(f"ADF p-value: {p_val:.4f}, Should difference: {should_diff}")

# KPSS Test
kpss = KPSSTest(alpha=0.05)
p_val, should_diff = kpss.should_diff(data)
print(f"KPSS p-value: {p_val:.4f}, Should difference: {should_diff}")

# PP Test
pp = PPTest(alpha=0.05)
p_val, should_diff = pp.should_diff(data)
print(f"PP p-value: {p_val:.4f}, Should difference: {should_diff}")
```

### Example 10: Seasonality Tests

```python
from pmdarima.arima.seasonality import CHTest, OCSBTest
import pmdarima as pm

data = pm.datasets.load_airpassengers()

# Canova-Hansen Test
ch = CHTest(m=12)
p_val, should_diff = ch.estimate_seasonal_differencing_term(data)
print(f"CH Test p-value: {p_val:.4f}, Seasonal: {should_diff}")

# OCSB Test
ocsb = OCSBTest(m=12)
p_val, should_diff = ocsb.estimate_seasonal_differencing_term(data)
print(f"OCSB Test p-value: {p_val:.4f}, Seasonal: {should_diff}")
```

### Example 11: Pipeline with Preprocessing

```python
from pmdarima.pipeline import Pipeline
from pmdarima.preprocessing import BoxCoxEndogTransformer
import pmdarima as pm

data = pm.datasets.load_airpassengers()

# Create pipeline
pipeline = Pipeline([
    ('boxcox', BoxCoxEndogTransformer()),
    ('arima', pm.AutoARIMA(seasonal=True, m=12, 
                           suppress_warnings=True, 
                           stepwise=True))
])

# Fit pipeline
pipeline.fit(data)

# Forecast (automatically applies inverse transform)
forecast = pipeline.predict(n_periods=24)
```

### Example 12: Fourier Features for Complex Seasonality

```python
from pmdarima.preprocessing import FourierFeaturizer
import pmdarima as pm
import numpy as np

# Create data with complex seasonality
np.random.seed(42)
t = np.arange(365*3)
data = 100 + 10*np.sin(2*np.pi*t/365) + 5*np.sin(2*np.pi*t/7) + np.random.randn(len(t))*5

# Create Fourier features
fourier = FourierFeaturizer(m=365, k=4)
exog = fourier.fit_transform(data)

# Fit model
model = pm.auto_arima(data, 
                      X=exog,
                      seasonal=False,  # Seasonality handled by Fourier
                      suppress_warnings=True)

# Forecast
future_exog = fourier.transform(np.zeros(30))  # Future periods
forecast = model.predict(n_periods=30, X=future_exog)
```

### Example 13: Cross-Validation for Time Series

```python
from pmdarima.model_selection import SlidingWindowForecastCV
import pmdarima as pm
import numpy as np

data = pm.datasets.load_airpassengers()

# Define cross-validator
cv = SlidingWindowForecastCV(h=12, step=6, window_size=100)

# Perform cross-validation
scores = []
for train_idx, test_idx in cv.split(data):
    train = data[train_idx]
    test = data[test_idx]
    
    model = pm.auto_arima(train, seasonal=True, m=12, 
                          suppress_warnings=True, stepwise=True)
    forecast = model.predict(n_periods=len(test))
    
    mse = np.mean((test - forecast)**2)
    scores.append(mse)

print(f"Average MSE: {np.mean(scores):.2f} (+/- {np.std(scores):.2f})")
```

### Example 14: Manual ARIMA Model

```python
from pmdarima.arima import ARIMA
import pmdarima as pm

data = pm.datasets.load_airpassengers()

# Specify exact order
model = ARIMA(order=(2, 1, 2), 
              seasonal_order=(1, 1, 1, 12),
              suppress_warnings=True)

model.fit(data)

# Forecast
forecast, conf_int = model.predict(n_periods=24, return_conf_int=True)

print(f"Order: {model.order}")
print(f"Seasonal order: {model.seasonal_order}")
```

### Example 15: Handling Missing Values

```python
import pmdarima as pm
import numpy as np

# Create data with missing values
data = pm.datasets.load_airpassengers()
data_with_na = data.copy()
data_with_na[10:15] = np.nan
data_with_na[50] = np.nan

# pmdarima handles NaN automatically
model = pm.auto_arima(data_with_na,
                      seasonal=True,
                      m=12,
                      suppress_warnings=True,
                      error_action='ignore')

forecast = model.predict(n_periods=12)
```

### Example 16: Model Comparison

```python
import pmdarima as pm

data = pm.datasets.load_airpassengers()

# Different model configurations
models = {
    'AIC': pm.auto_arima(data, seasonal=True, m=12, 
                         information_criterion='aic', trace=False),
    'BIC': pm.auto_arima(data, seasonal=True, m=12, 
                         information_criterion='bic', trace=False),
    'AICC': pm.auto_arima(data, seasonal=True, m=12, 
                          information_criterion='aicc', trace=False)
}

# Compare
for name, model in models.items():
    print(f"{name}: Order={model.order}, "
          f"Seasonal={model.seasonal_order}, "
          f"AIC={model.aic():.2f}")
```

### Example 17: Multiple Step-Ahead Forecasts

```python
import pmdarima as pm
import numpy as np

data = pm.datasets.load_airpassengers()
train = data[:120]
test = data[120:]

model = pm.auto_arima(train, seasonal=True, m=12)

# Different forecast horizons
horizons = [6, 12, 24]
for h in horizons:
    forecast = model.predict(n_periods=h)
    actual = test[:h] if len(test) >= h else test
    
    if len(actual) == h:
        mse = np.mean((actual - forecast)**2)
        print(f"Horizon {h}: MSE = {mse:.2f}")
```

### Example 18: Confidence Intervals

```python
import pmdarima as pm
import matplotlib.pyplot as plt

data = pm.datasets.load_airpassengers()
model = pm.auto_arima(data, seasonal=True, m=12)

# Forecast with confidence intervals
n_periods = 24
forecast, conf_int = model.predict(n_periods=n_periods, 
                                   return_conf_int=True,
                                   alpha=0.05)  # 95% confidence

# Plot
plt.figure(figsize=(12, 6))
x_forecast = range(len(data), len(data) + n_periods)
plt.plot(data, label='Historical')
plt.plot(x_forecast, forecast, label='Forecast', color='red')
plt.fill_between(x_forecast, 
                 conf_int[:, 0], 
                 conf_int[:, 1], 
                 alpha=0.3, color='red',
                 label='95% Confidence Interval')
plt.legend()
plt.show()
```

### Example 19: ACF and PACF Analysis

```python
from pmdarima.utils import acf, pacf
import pmdarima as pm
import matplotlib.pyplot as plt

data = pm.datasets.load_airpassengers()

# Compute ACF and PACF
acf_vals = acf(data, nlags=40)
pacf_vals = pacf(data, nlags=40)

# Plot
fig, axes = plt.subplots(2, 1, figsize=(12, 8))
axes[0].stem(range(len(acf_vals)), acf_vals)
axes[0].set_title('Autocorrelation Function')
axes[1].stem(range(len(pacf_vals)), pacf_vals)
axes[1].set_title('Partial Autocorrelation Function')
plt.tight_layout()
plt.show()
```

### Example 20: Custom Seasonal Periods

```python
import pmdarima as pm
import numpy as np

# Hourly data with daily and weekly seasonality
np.random.seed(42)
hours = 24 * 7 * 10  # 10 weeks
t = np.arange(hours)
data = (100 + 
        10*np.sin(2*np.pi*t/24) +  # Daily pattern
        5*np.sin(2*np.pi*t/(24*7)) +  # Weekly pattern
        np.random.randn(hours)*3)

# For multiple seasonality, use Fourier features
from pmdarima.preprocessing import FourierFeaturizer

# Daily seasonality
fourier_daily = FourierFeaturizer(m=24, k=3)
exog_daily = fourier_daily.fit_transform(data)

# Weekly seasonality
fourier_weekly = FourierFeaturizer(m=24*7, k=2)
exog_weekly = fourier_weekly.fit_transform(data)

# Combine
exog = np.column_stack([exog_daily, exog_weekly])

# Fit model
model = pm.auto_arima(data, X=exog, seasonal=False)
```

-----

## Key Techniques & Tips

### 1. **Choosing Information Criterion**

- **AIC**: General purpose, balances fit and complexity
- **BIC**: Stronger penalty for complexity, prefers simpler models
- **AICC**: Better for small sample sizes

### 2. **Stepwise vs Grid Search**

- **Stepwise**: Faster, good for large datasets
- **Grid Search**: More thorough, better for critical applications

### 3. **Seasonal Period Selection**

- Monthly data: m=12
- Quarterly data: m=4
- Weekly data: m=52
- Daily data: m=7 (weekly) or m=365 (yearly)
- Hourly data: m=24 (daily) or m=168 (weekly)

### 4. **Handling Non-Stationarity**

- Let `auto_arima` detect differencing (d=None)
- Use stationarity tests to validate
- Consider transformation (BoxCox) for variance stabilization

### 5. **Performance Optimization**

- Use `stepwise=True` for faster search
- Set `n_jobs=-1` for parallel processing
- Limit max_p and max_q for large datasets
- Use `trace=True` to monitor progress

### 6. **Model Validation**

- Always use train-test split
- Consider cross-validation for robust evaluation
- Check diagnostic plots for residuals
- Validate assumptions (normality, independence)

-----

## Common Datasets

```python
from pmdarima import datasets

# Available datasets
datasets.load_airpassengers()  # Monthly airline passengers
datasets.load_heartrate()      # Heart rate data
datasets.load_lynx()           # Annual lynx trappings
datasets.load_sunspots()       # Monthly sunspot numbers
datasets.load_wineind()        # Australian wine sales
datasets.load_woolyrnq()       # Quarterly wool yarn production
```

-----

## Error Handling

```python
import pmdarima as pm

try:
    model = pm.auto_arima(data,
                          seasonal=True,
                          m=12,
                          error_action='raise',  # Raise errors
                          suppress_warnings=False)
except ValueError as e:
    print(f"Model fitting failed: {e}")
```

-----

## Resources

- **Documentation**: http://alkaline-ml.com/pmdarima/
- **GitHub**: https://github.com/alkaline-ml/pmdarima
- **PyPI**: https://pypi.org/project/pmdarima/