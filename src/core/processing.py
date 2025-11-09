# src/core/processing.py
import rasterio
import numpy as np
from rasterio.mask import mask
from rasterio.enums import Resampling
import os
from shapely.geometry import box, mapping

def read_band_as_array(path):
    with rasterio.open(path) as src:
        arr = src.read(1).astype('float32')
        profile = src.profile
    return arr, profile

def compute_ndvi(nir_array, red_array):
    np.seterr(divide='ignore', invalid='ignore')
    ndvi = (nir_array - red_array) / (nir_array + red_array)
    ndvi = np.nan_to_num(ndvi, nan=-1.0)
    ndvi = np.clip(ndvi, -1, 1)
    return ndvi

def save_ndvi_geotiff(ndvi_array, profile, out_path):
    profile.update(dtype=rasterio.float32, count=1)
    with rasterio.open(out_path, 'w', **profile) as dst:
        dst.write(ndvi_array.astype(rasterio.float32), 1)

def crop_to_bbox(band_path, bbox):
    """Return array clipped to bbox (minx,miny,maxx,maxy)"""
    with rasterio.open(band_path) as src:
        geom = [mapping(box(*bbox))]
        out_image, out_transform = mask(src, geom, crop=True)
        out_meta = src.meta.copy()
        out_meta.update({
            "height": out_image.shape[1],
            "width": out_image.shape[2],
            "transform": out_transform
        })
    return out_image[0].astype('float32'), out_meta
