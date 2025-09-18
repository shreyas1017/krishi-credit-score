# app/data_pipelines/polygon_generator.py
from shapely.geometry import Point

def generate_farm_polygon(lat: float, lon: float, acres: float) -> list:
    """
    Creates a circular polygon from a point and area.
    """
    if acres <= 0:
        # We can still raise a simple error for invalid input
        raise ValueError("Land area must be greater than zero.")

    ACRES_TO_SQ_METERS = 4046.86
    area_sq_meters = acres * ACRES_TO_SQ_METERS
    radius_meters = (area_sq_meters / 3.14159) ** 0.5
    
    deg_per_meter = 1 / 111320
    radius_deg = radius_meters * deg_per_meter
    farm_point = Point(lon, lat)
    farm_polygon = farm_point.buffer(radius_deg)

    return [list(farm_polygon.exterior.coords)]