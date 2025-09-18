# app/data_pipelines/weather_connector.py
import requests
import numpy as np

def get_weather_data(lat: float, lon: float, start_date: str, end_date: str) -> dict:
    """
    Fetches historical weather data for a given location and date range.

    Args:
        lat: Latitude of the location.
        lon: Longitude of the location.
        start_date: Start date in 'YYYY-MM-DD' format.
        end_date: End date in 'YYYY-MM-DD' format.

    Returns:
        A dictionary with aggregated weather metrics or an error message.
    """
    API_URL = "https://archive-api.open-meteo.com/v1/archive"

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": "temperature_2m_mean,precipitation_sum",
        "timezone": "auto"
    }

    try:
        response = requests.get(API_URL, params=params)
        response.raise_for_status()  # Raises an HTTPError for bad responses (4xx or 5xx)

        data = response.json()
        daily_data = data.get('daily', {})

        # Replace None with NaN for safe calculations
        precipitation = [p if p is not None else np.nan for p in daily_data.get('precipitation_sum', [])]
        temperatures = [t if t is not None else np.nan for t in daily_data.get('temperature_2m_mean', [])]

        if not precipitation or not temperatures:
            return {"error": "Weather data not available for the given range."}

        # Calculate summary statistics, ignoring NaN values
        total_rainfall_mm = np.nansum(precipitation)
        avg_temperature_celsius = np.nanmean(temperatures)

        return {
            "total_rainfall_mm": round(total_rainfall_mm, 2),
            "avg_temperature_celsius": round(avg_temperature_celsius, 2)
        }

    except requests.exceptions.RequestException as e:
        print(f"Error fetching weather data: {e}")
        return {"error": f"Failed to retrieve weather data: {e}"}
    except Exception as e:
        print(f"An unexpected error occurred in weather connector: {e}")
        return {"error": "An unexpected error occurred while processing weather data."}