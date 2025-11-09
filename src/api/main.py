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

from src.core import copernicus_client, processing, storage
from src.openai_agent.agent_prompt import analyze_with_openai

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AlunaIA - Monitoreo de Cultivos",
    description="API para análisis de cultivos usando Sentinel-2 y IA",
    version="1.0.0"
)

class AnalyzeRequest(BaseModel):
    lat: Optional[float] = Field(None, description="Latitud del punto central")
    lon: Optional[float] = Field(None, description="Longitud del punto central")
    bbox: Optional[List[float]] = Field(None, description="BoundingBox [minx,miny,maxx,maxy]")
    buffer_m: int = Field(500, description="Buffer en metros (si se usa lat/lon)")
    date_from: Optional[str] = Field(None, description="Fecha inicio YYYY-MM-DD")
    date_to: Optional[str] = Field(None, description="Fecha fin YYYY-MM-DD")
    max_cloud_cover: int = Field(30, description="Cobertura nubosa máxima (%)")
    analysis_type: str = Field("ndvi", description="Tipo de análisis")
    message: str = Field("", description="Pregunta o contexto adicional")

    class Config:
        json_schema_extra = {
            "example": {
                "lat": 10.4631,
                "lon": -73.2532,
                "buffer_m": 1000,
                "date_from": "2024-10-01",
                "date_to": "2024-10-31",
                "max_cloud_cover": 20,
                "message": "¿Hay signos de estrés hídrico?"
            }
        }

def bbox_from_point(lat: float, lon: float, buffer_m: int = 500) -> List[float]:
    """Convierte punto + buffer a bbox (aproximación simple)"""
    # 1 grado ~ 111.32 km
    d = buffer_m / 111320.0
    return [lon - d, lat - d, lon + d, lat + d]

@app.get("/")
def root():
    return {
        "service": "AlunaIA - Monitoreo de Cultivos",
        "status": "active",
        "endpoints": {
            "analyze": "/analyze (POST)",
            "health": "/health (GET)"
        }
    }

@app.get("/health")
def health_check():
    """Verifica el estado del servicio y credenciales"""
    try:
        # Verificar credenciales
        token = copernicus_client.get_token()
        return {
            "status": "healthy",
            "copernicus": "connected",
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "copernicus": "disconnected",
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat()
        }

@app.post("/analyze")
async def analyze(req: AnalyzeRequest, background_tasks: BackgroundTasks):
    """
    Analiza un área de interés (AOI) usando imágenes Sentinel-2
    
    Retorna:
        - Imágenes NDVI
        - Estadísticas
        - Análisis interpretativo con IA
    """
    try:
        # 1. Determinar BBox
        if req.bbox is None:
            if req.lat is None or req.lon is None:
                raise HTTPException(400, "Proporciona lat/lon o bbox")
            bbox = bbox_from_point(req.lat, req.lon, req.buffer_m)
            logger.info(f"📍 Punto: ({req.lat}, {req.lon}) → BBox: {bbox}")
        else:
            bbox = req.bbox
            logger.info(f"📦 BBox proporcionado: {bbox}")

        # 2. Determinar ventana temporal
        if req.date_from is None:
            date_to = datetime.utcnow().date()
            date_from = date_to - timedelta(days=30)  # Últimos 30 días
        else:
            date_from = datetime.strptime(req.date_from, "%Y-%m-%d").date()
            date_to = datetime.strptime(req.date_to, "%Y-%m-%d").date() if req.date_to else datetime.utcnow().date()

        logger.info(f"📅 Período: {date_from} a {date_to}")

        # 3. Buscar y descargar escenas
        target_dir = "assets/raw"
        os.makedirs(target_dir, exist_ok=True)
        
        products = copernicus_client.search_and_download(
            bbox=bbox,
            date_from=date_from.strftime("%Y-%m-%d"),
            date_to=date_to.strftime("%Y-%m-%d"),
            target_dir=target_dir,
            max_cloud_cover=req.max_cloud_cover,
            max_products=3  # Limitar a 3 productos más recientes
        )
        
        if not products:
            raise HTTPException(404, "No se encontraron imágenes para el área y período especificados")

        logger.info(f"✓ {len(products)} productos descargados")

        # 4. Seleccionar el primer producto CON bandas válidas
        product = None
        for p in products:
            if 'B04' in p.get('bands', {}) and 'B08' in p.get('bands', {}):
                product = p
                logger.info(f"✓ Producto seleccionado: {p['product_name'][:50]}...")
                break
        
        if product is None:
            raise HTTPException(500, "Ningún producto descargado tiene las bandas necesarias (B04, B08)")
        
        red_path = product['bands']['B04']
        nir_path = product['bands']['B08']

        logger.info(f"🎨 Procesando bandas...")
        logger.info(f"   Red: {red_path}")
        logger.info(f"   NIR: {nir_path}")

        # Verificar que los archivos existen
        if not os.path.exists(red_path):
            raise HTTPException(500, f"Banda Red no encontrada: {red_path}")
        if not os.path.exists(nir_path):
            raise HTTPException(500, f"Banda NIR no encontrada: {nir_path}")

        # 5. Recortar a BBox y calcular NDVI
        try:
            red_arr, red_profile = processing.crop_to_bbox(red_path, bbox)
            nir_arr, nir_profile = processing.crop_to_bbox(nir_path, bbox)
        except Exception as e:
            logger.error(f"❌ Error recortando bandas: {e}", exc_info=True)
            raise HTTPException(500, f"Error procesando bandas: {str(e)}")

        ndvi = processing.compute_ndvi(nir_arr, red_arr)
        
        # 6. Guardar resultados (usar estructura existente)
        result_id = uuid.uuid4().hex[:12]
        
        # Usar directorios existentes: ndvi/ y thumbs/
        os.makedirs("assets/ndvi", exist_ok=True)
        os.makedirs("assets/thumbs", exist_ok=True)
        
        ndvi_tif = f"assets/ndvi/ndvi_{result_id}.tif"
        ndvi_png = f"assets/thumbs/ndvi_{result_id}.png"
        
        processing.save_ndvi_geotiff(ndvi, red_profile, ndvi_tif)
        processing.create_ndvi_visualization(ndvi, ndvi_png)

        logger.info(f"💾 Resultados guardados:")
        logger.info(f"   TIF: {ndvi_tif}")
        logger.info(f"   PNG: {ndvi_png}")

        # 7. Calcular estadísticas
        import numpy as np
        
        valid_pixels = ndvi[~np.isnan(ndvi)]
        mean_ndvi = float(np.mean(valid_pixels))
        std_ndvi = float(np.std(valid_pixels))
        min_ndvi = float(np.min(valid_pixels))
        max_ndvi = float(np.max(valid_pixels))
        
        # Histograma de valores
        histogram = {
            "muy_bajo": int(np.sum(valid_pixels < 0.2)),
            "bajo": int(np.sum((valid_pixels >= 0.2) & (valid_pixels < 0.4))),
            "moderado": int(np.sum((valid_pixels >= 0.4) & (valid_pixels < 0.6))),
            "bueno": int(np.sum((valid_pixels >= 0.6) & (valid_pixels < 0.8))),
            "excelente": int(np.sum(valid_pixels >= 0.8))
        }

        # 8. Análisis con IA
        logger.info(f"🤖 Generando análisis con IA...")
        
        agent_payload = {
            "mean_ndvi": mean_ndvi,
            "std_ndvi": std_ndvi,
            "min_ndvi": min_ndvi,
            "max_ndvi": max_ndvi,
            "histogram": histogram,
            "bbox": bbox,
            "date": product['date'],
            "cloud_cover": product['cloud_cover'],
            "message": req.message
        }
        
        agent_response = analyze_with_openai(agent_payload)

        # 9. Guardar metadata
        scene_record = {
            "id": result_id,
            "created_at": datetime.utcnow().isoformat(),
            "product_id": product['product_id'],
            "product_name": product['product_name'],
            "acquisition_date": product['date'],
            "cloud_cover": product['cloud_cover'],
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

        # 10. Preparar respuesta
        return {
            "success": True,
            "result_id": result_id,
            "acquisition_date": product['date'],
            "cloud_cover": product['cloud_cover'],
            "images": {
                "ndvi_png": f"/thumbs/ndvi_{result_id}.png",
                "ndvi_tif": f"/ndvi/ndvi_{result_id}.tif"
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
                "date_range": f"{date_from} to {date_to}",
                "max_cloud_cover": req.max_cloud_cover
            }
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error en análisis: {e}", exc_info=True)
        raise HTTPException(500, f"Error procesando análisis: {str(e)}")

@app.get("/thumbs/{filename}")
async def get_thumbnail(filename: str):
    """Descarga thumbnails (imágenes PNG)"""
    file_path = f"assets/thumbs/{filename}"
    
    if not os.path.exists(file_path):
        raise HTTPException(404, "Thumbnail no encontrado")
    
    return FileResponse(file_path, media_type="image/png")

@app.get("/ndvi/{filename}")
async def get_ndvi_geotiff(filename: str):
    """Descarga archivos NDVI GeoTIFF"""
    file_path = f"assets/ndvi/{filename}"
    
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

@app.get("/cache/stats")
def get_cache_statistics():
    """
    Obtiene estadísticas del sistema de caché
    
    Muestra cuántos productos están cacheados, espacio usado, etc.
    """
    from src.core import cache_manager
    
    try:
        stats = cache_manager.get_cache_stats()
        return {
            "success": True,
            "cache": stats
        }
    except Exception as e:
        logger.error(f"❌ Error obteniendo estadísticas de caché: {e}")
        return {
            "success": False,
            "error": str(e)
        }

@app.post("/cache/clean")
def clean_cache(max_age_days: int = 30):
    """
    Limpia productos del caché que no se han usado recientemente
    
    Args:
        max_age_days: días sin uso antes de eliminar (default: 30)
    """
    from src.core import cache_manager
    
    try:
        logger.info(f"🧹 Iniciando limpieza de caché (productos > {max_age_days} días)...")
        cache_manager.clean_old_cache(max_age_days)
        
        # Obtener nuevas estadísticas
        stats = cache_manager.get_cache_stats()
        
        return {
            "success": True,
            "message": "Limpieza de caché completada",
            "cache_stats": stats
        }
    except Exception as e:
        logger.error(f"❌ Error limpiando caché: {e}")
        raise HTTPException(500, f"Error limpiando caché: {str(e)}")

@app.delete("/cache/clear")
def clear_all_cache():
    """
    ⚠️ ELIMINA TODO EL CACHÉ (usar con precaución)
    """
    from src.core import cache_manager
    import shutil
    
    try:
        logger.warning("⚠️  Eliminando TODO el caché...")
        
        # Eliminar directorio de caché completo
        cache_dir = Path(cache_manager.CACHE_DIR)
        if cache_dir.exists():
            shutil.rmtree(cache_dir)
        
        # Reinicializar caché vacío
        cache_manager.init_cache()
        
        return {
            "success": True,
            "message": "Todo el caché ha sido eliminado"
        }
    except Exception as e:
        logger.error(f"❌ Error eliminando caché: {e}")
        raise HTTPException(500, f"Error eliminando caché: {str(e)}")