# app/data_pipelines/weather_connector.py
import requests
import numpy as np

def get_weather_data(lat: float, lon: float, start_date: str, end_date: str) -> dict:
    API_URL = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat, "longitude": lon, "start_date": start_date,
        "end_date": end_date, "daily": "temperature_2m_mean,precipitation_sum",
        "timezone": "auto"
    }
    try:
        response = requests.get(API_URL, params=params)
        response.raise_for_status()
        data = response.json().get('daily', {})
        precipitation = [p if p is not None else np.nan for p in data.get('precipitation_sum', [])]
        temperatures = [t if t is not None else np.nan for t in data.get('temperature_2m_mean', [])]
        if not precipitation or not temperatures: return {"error": "Weather data not available."}
        return {
            "total_rainfall_mm": round(np.nansum(precipitation), 2),
            "avg_temperature_celsius": round(np.nanmean(temperatures), 2)
        }
    except Exception as e:
        print(f"Error fetching weather data: {e}")
        return {"error": str(e)}