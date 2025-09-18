# app/data_pipelines/land_use_checker.py
import os
import numpy as np
from shapely.geometry import Polygon
from sentinelhub import SHConfig, SentinelHubRequest, DataCollection, MimeType, BBox, bbox_to_dimensions

LAND_USE_CLASSES = {
    10: "Trees", 20: "Shrubland", 30: "Grassland", 40: "Cropland",
    50: "Built-up", 60: "Bare / sparse vegetation", 80: "Permanent water bodies",
}

def get_dominant_land_use(polygon: Polygon) -> str:
    try:
        config = SHConfig()
        config.sh_client_id = os.getenv("SH_CLIENT_ID")
        config.sh_client_secret = os.getenv("SH_CLIENT_SECRET")
        bbox = BBox(bbox=polygon.bounds, crs="EPSG:4326")
        size = bbox_to_dimensions(bbox, resolution=10)

        evalscript = """//VERSION=3
        function setup() { return { input: ["Map"], output: { bands: 1, sampleType: "UINT8" }}; }
        function evaluatePixel(sample) { return [sample.Map]; }
        """
        request = SentinelHubRequest(
            evalscript=evalscript,
            input_data=[
                SentinelHubRequest.input_data(
                    data_collection=DataCollection.ESA_WORLDCOVER_10M_2021,
                    time_interval=("2021-01-01", "2021-12-31"),
                )
            ],
            responses=[SentinelHubRequest.output_response("default", MimeType.TIFF)],
            bbox=bbox, size=size, config=config,
        )
        lulc_data = request.get_data()[0]
        if lulc_data.size == 0: return "Unknown"
        
        unique_codes, counts = np.unique(lulc_data[lulc_data > 0], return_counts=True)
        if len(counts) == 0: return "Unknown"
        
        dominant_code = unique_codes[np.argmax(counts)]
        return LAND_USE_CLASSES.get(dominant_code, "Unknown")

    except Exception as e:
        print(f"Error checking dominant land use: {e}")
        return "Error"