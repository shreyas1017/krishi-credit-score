# app/feature_engineering.py
import pandas as pd

MIN_HISTORICAL_PEAK_NDVI = 0.3

def create_historical_features(ndvi_timeseries: list) -> dict:
    if not ndvi_timeseries:
        return {"has_history": False, "is_valid_farmland": False}

    df = pd.DataFrame(ndvi_timeseries).dropna()
    if df.empty:
        return {"has_history": False, "is_valid_farmland": False}

    yearly_peaks = df.groupby('year')['avg_ndvi'].max()
    avg_peak_ndvi = yearly_peaks.mean()
    
    is_valid = avg_peak_ndvi >= MIN_HISTORICAL_PEAK_NDVI
    if not is_valid:
        return {"has_history": True, "is_valid_farmland": False}

    return {
        "has_history": True,
        "is_valid_farmland": True,
        "avg_peak_ndvi_last_3y": yearly_peaks.tail(3).mean(),
        "years_of_low_peak_ndvi": (yearly_peaks < 0.5).sum()
    }