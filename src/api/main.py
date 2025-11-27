# src/api/main.py
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Optional, List
from pathlib import Path
import os
import uuid
from datetime import datetime, timedelta
import logging
from fastapi.middleware.cors import CORSMiddleware 

from src.core import processing, storage
from src.core.tile_manager import get_tile_manager
from src.openai_agent.agent_prompt import analyze_with_openai

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AlunaIA - Monitoreo de Cultivos",
    description="API para análisis de cultivos usando Sentinel-2 pre-descargado y IA",
    version="2.0.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:4200",
        "http://127.0.0.1:4200",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
class AnalyzeRequest(BaseModel):
    lat: Optional[float] = Field(None, description="Latitud del punto central")
    lon: Optional[float] = Field(None, description="Longitud del punto central")
    bbox: Optional[List[float]] = Field(None, description="BoundingBox [minx,miny,maxx,maxy]")
    buffer_m: int = Field(500, description="Buffer en metros (si se usa lat/lon)")
    month: str = Field(..., description="Mes a analizar (formato: YYYY-MM)")
    message: str = Field("", description="Pregunta o contexto adicional")

    class Config:
        json_schema_extra = {
            "example": {
                "lat": 10.7194,
                "lon": -74.2333,
                "buffer_m": 1000,
                "month": "2024-10",
                "message": "Análisis de zona bananera"
            }
        }

def bbox_from_point(lat: float, lon: float, buffer_m: int = 500) -> List[float]:
    """Convierte punto + buffer a bbox (aproximación simple)"""
    # 1 grado ~ 111.32 km
    d = buffer_m / 111320.0
    return [lon - d, lat - d, lon + d, lat + d]

@app.get("/")
def root():
    """Información del servicio"""
    tile_manager = get_tile_manager()
    coverage = tile_manager.get_tile_coverage_summary()
    
    return {
        "service": "AlunaIA - Monitoreo de Cultivos",
        "version": "2.0.0",
        "status": "active",
        "coverage": {
            "tiles_available": list(coverage.keys()),
            "months_available": sorted(set(
                month for tile in coverage.values() 
                for month in tile["months_available"]
            ))
        },
        "endpoints": {
            "analyze": "/analyze (POST)",
            "coverage": "/coverage (GET)",
            "health": "/health (GET)"
        }
    }

@app.get("/health")
def health_check():
    """Verifica el estado del servicio"""
    try:
        tile_manager = get_tile_manager()
        coverage = tile_manager.get_tile_coverage_summary()
        
        return {
            "status": "healthy",
            "tiles_loaded": len(coverage),
            "total_products": sum(t["total_products"] for t in coverage.values()),
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat()
        }

@app.get("/coverage")
def get_coverage():
    """Retorna información de cobertura de tiles disponibles"""
    try:
        tile_manager = get_tile_manager()
        return {
            "success": True,
            "coverage": tile_manager.get_tile_coverage_summary()
        }
    except Exception as e:
        raise HTTPException(500, f"Error obteniendo cobertura: {str(e)}")

@app.post("/analyze")
async def analyze(req: AnalyzeRequest, background_tasks: BackgroundTasks):
    """
    Analiza un área de interés (AOI) usando tiles Sentinel-2 pre-descargados
    
    Retorna:
        - Imágenes NDVI
        - Estadísticas
        - Análisis interpretativo con IA
    """
    try:
        tile_manager = get_tile_manager()
        
        # 1. Determinar BBox
        if req.bbox is None:
            if req.lat is None or req.lon is None:
                raise HTTPException(400, "Proporciona lat/lon o bbox")
            bbox = bbox_from_point(req.lat, req.lon, req.buffer_m)
            logger.info(f"📍 Punto: ({req.lat}, {req.lon}) → BBox: {bbox}")
        else:
            bbox = req.bbox
            logger.info(f"📦 BBox proporcionado: {bbox}")

        # 2. Encontrar tile(s) que cubren el área
        if req.lat and req.lon:
            matching_tiles = tile_manager.find_tiles_for_point(req.lat, req.lon)
        else:
            matching_tiles = tile_manager.find_tiles_for_bbox(bbox)
        
        if not matching_tiles:
            raise HTTPException(
                404, 
                f"No hay tiles disponibles para el área especificada. "
                f"Tiles disponibles: {list(tile_manager.index['tiles'].keys())}"
            )
        
        logger.info(f"🗺️  Tiles que cubren el área: {matching_tiles}")
        
        # 3. Seleccionar tile (usar el primero si hay múltiples)
        tile_id = matching_tiles[0]
        if len(matching_tiles) > 1:
            logger.warning(f"⚠️  Múltiples tiles encontrados, usando: {tile_id}")
        
        # 4. Buscar producto para el mes solicitado
        product = tile_manager.find_best_product(tile_id, req.month)
        
        if not product:
            available_months = tile_manager.get_available_months(tile_id)
            raise HTTPException(
                404,
                f"No hay productos para {tile_id} en {req.month}. "
                f"Meses disponibles: {available_months}"
            )
        
        logger.info(f"📡 Producto seleccionado: {product['product_name']}")
        logger.info(f"   Fecha: {product['date']}")
        
        # 5. Extraer bandas si no existen
        bands = tile_manager.extract_bands_if_needed(product)
        
        if not bands or 'B04' not in bands or 'B08' not in bands:
            raise HTTPException(
                500,
                f"No se pudieron extraer las bandas necesarias (B04, B08) del producto"
            )
        
        red_path = bands['B04']
        nir_path = bands['B08']
        
        logger.info(f"🎨 Procesando bandas...")
        logger.info(f"   Red: {red_path}")
        logger.info(f"   NIR: {nir_path}")

        # 6. Recortar a BBox y calcular NDVI
        try:
            red_arr, red_profile = processing.crop_to_bbox(red_path, bbox)
            nir_arr, nir_profile = processing.crop_to_bbox(nir_path, bbox)
        except Exception as e:
            logger.error(f"❌ Error recortando bandas: {e}", exc_info=True)
            raise HTTPException(500, f"Error procesando bandas: {str(e)}")

        ndvi = processing.compute_ndvi(nir_arr, red_arr)
        
        # 7. Guardar resultados
        result_id = uuid.uuid4().hex[:12]
        
        # Usar directorios organizados por mes
        month_dir = Path("assets") / req.month
        ndvi_dir = month_dir / "ndvi"
        thumbs_dir = month_dir / "thumbs"
        
        ndvi_dir.mkdir(parents=True, exist_ok=True)
        thumbs_dir.mkdir(parents=True, exist_ok=True)
        
        ndvi_tif = str(ndvi_dir / f"ndvi_{result_id}.tif")
        ndvi_png = str(thumbs_dir / f"ndvi_{result_id}.png")
        
        processing.save_ndvi_geotiff(ndvi, red_profile, ndvi_tif)
        processing.create_ndvi_visualization(ndvi, ndvi_png)

        logger.info(f"💾 Resultados guardados:")
        logger.info(f"   TIF: {ndvi_tif}")
        logger.info(f"   PNG: {ndvi_png}")

        # 8. Calcular estadísticas
        import numpy as np
        
        valid_pixels = ndvi[~np.isnan(ndvi)]
        mean_ndvi = float(np.mean(valid_pixels))
        std_ndvi = float(np.std(valid_pixels))
        min_ndvi = float(np.min(valid_pixels))
        max_ndvi = float(np.max(valid_pixels))
        
        histogram = {
            "muy_bajo": int(np.sum(valid_pixels < 0.2)),
            "bajo": int(np.sum((valid_pixels >= 0.2) & (valid_pixels < 0.4))),
            "moderado": int(np.sum((valid_pixels >= 0.4) & (valid_pixels < 0.6))),
            "bueno": int(np.sum((valid_pixels >= 0.6) & (valid_pixels < 0.8))),
            "excelente": int(np.sum(valid_pixels >= 0.8))
        }

        # 9. Análisis con IA
        logger.info(f"🤖 Generando análisis con IA...")
        
        agent_payload = {
            "mean_ndvi": mean_ndvi,
            "std_ndvi": std_ndvi,
            "min_ndvi": min_ndvi,
            "max_ndvi": max_ndvi,
            "histogram": histogram,
            "bbox": bbox,
            "date": product['date'],
            "cloud_cover": None,  # No tenemos este dato en el índice
            "message": req.message
        }
        
        agent_response = analyze_with_openai(agent_payload)

        # 10. Guardar metadata
        scene_record = {
            "id": result_id,
            "created_at": datetime.utcnow().isoformat(),
            "tile_id": tile_id,
            "product_name": product['product_name'],
            "acquisition_date": product['date'],
            "month": req.month,
            "bbox": bbox,
            "ndvi_tif": ndvi_tif,
            "ndvi_png": ndvi_png,
            "statistics": {
                "mean": mean_ndvi,
                "std": std_ndvi,
                "min": min_ndvi,
                "max": max_ndvi,
                "histogram": histogram
            },
            "agent_analysis": agent_response
        }
        
        storage.add_scene_record(scene_record)

        # 11. Preparar respuesta
        return {
            "success": True,
            "result_id": result_id,
            "tile_id": tile_id,
            "acquisition_date": product['date'],
            "month": req.month,
            "images": {
                "ndvi_png": f"/{req.month}/thumbs/ndvi_{result_id}.png",
                "ndvi_tif": f"/{req.month}/ndvi/ndvi_{result_id}.tif"
            },
            "statistics": {
                "mean_ndvi": round(mean_ndvi, 3),
                "std_ndvi": round(std_ndvi, 3),
                "min_ndvi": round(min_ndvi, 3),
                "max_ndvi": round(max_ndvi, 3),
                "histogram": histogram
            },
            "analysis": agent_response,
            "metadata": {
                "bbox": bbox,
                "product_name": product['product_name']
            }
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error en análisis: {e}", exc_info=True)
        raise HTTPException(500, f"Error procesando análisis: {str(e)}")

@app.get("/{month}/thumbs/{filename}")
async def get_thumbnail(month: str, filename: str):
    """Descarga thumbnails (imágenes PNG) organizados por mes"""
    file_path = f"assets/{month}/thumbs/{filename}"
    
    if not os.path.exists(file_path):
        raise HTTPException(404, "Thumbnail no encontrado")
    
    return FileResponse(file_path, media_type="image/png")

@app.get("/{month}/ndvi/{filename}")
async def get_ndvi_geotiff(month: str, filename: str):
    """Descarga archivos NDVI GeoTIFF organizados por mes"""
    file_path = f"assets/{month}/ndvi/{filename}"
    
    if not os.path.exists(file_path):
        raise HTTPException(404, "Archivo NDVI no encontrado")
     
    return FileResponse(file_path, media_type="image/tiff")
 
@app.get("/history")
def get_history(limit: int = 10):
    """Obtiene historial de análisis"""
    metadata = storage.load_metadata()
    scenes = metadata.get("scenes", [])
    
    # Retornar los últimos N análisis
    return {
        "total": len(scenes),
        "scenes": scenes[-limit:][::-1]  # Más recientes primero
    }