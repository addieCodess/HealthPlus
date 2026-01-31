
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

def perform_decomposition(series, period=12, model='additive'):
    """
    Splits the time series into three parts:
    1. Trend: Is the workload going up or down long-term?
    2. Seasonality: The repeating yearly patterns (like flu season).
    3. Residuals: The random noise or unexpected spikes.
    """
    # Safety check: Can't look for a 12-month pattern if we have less than 2 years of data
    if len(series) < 2 * period:
        period = len(series) // 2
        
    result = seasonal_decompose(series, model=model, period=period)
    return result

def check_stationarity(series):
    """
    Performs Augmented Dickey-Fuller test.
    Returns True if stationary (p-value < 0.05), else False.
    """
    result = adfuller(series.dropna())
    return result[1] < 0.05

def detect_anomalies_zscore(series, threshold=3):
    """
    Detects anomalies based on Z-Score.
    Returns a boolean series where True indicates anomaly.
    """
    mean = series.mean()
    std = series.std()
    z_scores = (series - mean) / std
    return abs(z_scores) > threshold
