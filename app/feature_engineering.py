# app/feature_engineering.py
def create_snapshot_features(weather_data: dict, satellite_data: dict, land_acres: float) -> dict:
    """
    Creates a simple feature dictionary from snapshot data.
    """
    feature_dict = {
        "total_rainfall_last_12m": weather_data.get("total_rainfall_mm", 0),
        "avg_temp_last_12m": weather_data.get("avg_temperature_celsius", 0),
        "avg_ndvi_last_12m": satellite_data.get("avg_ndvi", 0),
        "farm_size_acres": land_acres
    }
    return feature_dict