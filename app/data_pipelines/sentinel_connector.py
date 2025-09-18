# app/data_pipelines/sentinel_connector.py
import os
import numpy as np
from datetime import datetime, timedelta
from shapely.geometry import Polygon
from sentinelhub import SHConfig, SentinelHubRequest, DataCollection, MimeType, BBox, bbox_to_dimensions

def get_snapshot_ndvi(polygon: list) -> dict:
    """
    Fetches the average NDVI for a given polygon over the last 12 months.
    """
    try:
        config = SHConfig()
        config.sh_client_id = os.getenv("SH_CLIENT_ID")
        config.sh_client_secret = os.getenv("SH_CLIENT_SECRET")
        
        aoi_polygon = Polygon(polygon)
        aoi_bbox = BBox(bbox=aoi_polygon.bounds, crs="EPSG:4326")
        aoi_size = bbox_to_dimensions(aoi_bbox, resolution=30)

        evalscript = """
            //VERSION=3
            function setup() { return { input: ["B04", "B08", "CLM"], output: { bands: 1, sampleType: "FLOAT32" }}; }
            function evaluatePixel(sample) {
                if (sample.CLM > 20) { return [NaN]; }
                return [(sample.B08 - sample.B04) / (sample.B08 + sample.B04)];
            }
        """
        end_date = datetime.now()
        start_date = end_date - timedelta(days=365)

        request = SentinelHubRequest(
            evalscript=evalscript,
            input_data=[SentinelHubRequest.input_data(data_collection=DataCollection.SENTINEL2_L2A, time_interval=(start_date, end_date))],
            responses=[SentinelHubRequest.output_response("default", MimeType.TIFF)],
            bbox=aoi_bbox, size=aoi_size, config=config,
        )
        image_data = request.get_data()[0]
        avg_ndvi = np.nanmean(image_data) if np.any(~np.isnan(image_data)) else 0.0
        return {"avg_ndvi": round(float(avg_ndvi), 4)}
    except Exception as e:
        print(f"Error fetching snapshot NDVI: {e}")
        return {"avg_ndvi": 0.0, "error": str(e)}