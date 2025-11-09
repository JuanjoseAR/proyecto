# src/core/copernicus_client.py
import os
from sentinelsat import SentinelAPI, read_geojson, geojson_to_wkt
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()

USER = os.getenv("COPERNICUS_USER")
PASSWORD = os.getenv("COPERNICUS_PASSWORD")
API_URL = "https://scihub.copernicus.eu/dhus"

def api():
    return SentinelAPI(USER, PASSWORD, API_URL)

def search_and_download(bbox, date_from, date_to, target_dir, max_cloud_cover=30):
    """
    bbox: (min_lon, min_lat, max_lon, max_lat)
    date_from/date_to: 'YYYYMMDD' strings or datetime
    """
    api_client = api()
    # create WKT polygon from bbox
    from shapely.geometry import box
    poly = box(*bbox)
    footprint = poly.wkt

    products = api_client.query(footprint,
                                date=(date_from, date_to),
                                platformname='Sentinel-2',
                                processinglevel='Level-2A',
                                cloudcoverpercentage=(0, max_cloud_cover))
    if not products:
        return []

    products_df = api_client.to_dataframe(products)
    downloaded = []
    os.makedirs(target_dir, exist_ok=True)

    # Iterate products - download just selected product
    for product_id, row in products_df.iterrows():
        title = row['title']
        out_path = os.path.join(target_dir, f"{title}.zip")
        if os.path.exists(out_path):
            downloaded.append(out_path)
            continue
        api_client.download(product_id, directory_path=target_dir)
        downloaded.append(out_path)
    return downloaded
