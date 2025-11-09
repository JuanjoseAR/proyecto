# src/api/main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from shapely.geometry import Point
from src.core import copernicus_client, processing, storage
from src.openai_agent.agent_prompt import analyze_with_openai
import os, uuid
from datetime import datetime, timedelta

app = FastAPI()

class AnalyzeRequest(BaseModel):
    lat: float | None = None
    lon: float | None = None
    bbox: list | None = None  # [minx,miny,maxx,maxy]
    buffer_m: int = 500
    date_from: str | None = None
    date_to: str | None = None
    analysis_type: str = "ndvi"
    message: str | None = ""

def bbox_from_point(lat, lon, buffer_m=500):
    # crude buffer: convert meters to degrees ~ (for prototype)
    d = buffer_m / 111320.0
    return [lon - d, lat - d, lon + d, lat + d]

@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    if req.bbox is None:
        if req.lat is None or req.lon is None:
            raise HTTPException(400, "Provide lat/lon or bbox")
        bbox = bbox_from_point(req.lat, req.lon, req.buffer_m)
    else:
        bbox = req.bbox

    # set date window default (last 10 days)
    if req.date_from is None:
        date_to = datetime.utcnow().date()
        date_from = date_to - timedelta(days=10)
    else:
        date_from = datetime.strptime(req.date_from, "%Y-%m-%d").date()
        date_to = datetime.strptime(req.date_to, "%Y-%m-%d").date()

    # Search/download scenes
    target_dir = "assets/raw"
    downloads = copernicus_client.search_and_download(
        bbox=bbox,
        date_from=date_from.strftime("%Y%m%d"),
        date_to=date_to.strftime("%Y%m%d"),
        target_dir=target_dir,
        max_cloud_cover=30
    )
    if not downloads:
        raise HTTPException(404, "No scenes found for AOI/date range")

    # For prototype: take first download and extract bands paths (you'll implement extraction)
    # Assume we have extracted red_path and nir_path for that scene cropped to bbox
    # placeholder:
    red_path = "assets/raw/sample_B04.tif"
    nir_path = "assets/raw/sample_B08.tif"

    red_arr, red_profile = processing.crop_to_bbox(red_path, bbox)
    nir_arr, nir_profile = processing.crop_to_bbox(nir_path, bbox)

    ndvi = processing.compute_ndvi(nir_arr, red_arr)
    out_name = f"assets/ndvi/ndvi_{uuid.uuid4().hex}.tif"
    os.makedirs(os.path.dirname(out_name), exist_ok=True)
    processing.save_ndvi_geotiff(ndvi, red_profile, out_name)

    # create thumbnail PNG for quick display
    import matplotlib.pyplot as plt
    png_path = out_name.replace(".tif", ".png")
    plt.figure(figsize=(6,4))
    plt.imshow(ndvi, vmin=-1, vmax=1)
    plt.colorbar()
    plt.title("NDVI")
    plt.axis('off')
    plt.savefig(png_path, bbox_inches='tight', dpi=150)
    plt.close()

    # compute stats
    import numpy as np
    mean_ndvi = float(np.nanmean(ndvi))
    std_ndvi = float(np.nanstd(ndvi))

    # update metadata
    storage.add_scene_record({
        "id": uuid.uuid4().hex,
        "created_at": datetime.utcnow().isoformat(),
        "ndvi_tif": out_name,
        "ndvi_png": png_path,
        "bbox": bbox,
        "mean_ndvi": mean_ndvi
    })

    # call OpenAI to interpret results
    agent_response = analyze_with_openai({
        "mean_ndvi": mean_ndvi,
        "std_ndvi": std_ndvi,
        "bbox": bbox,
        "message": req.message or ""
    })

    return {
        "ndvi_png": png_path,
        "ndvi_tif": out_name,
        "mean_ndvi": mean_ndvi,
        "std_ndvi": std_ndvi,
        "agent_analysis": agent_response
    }
