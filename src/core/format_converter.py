# src/core/format_converter.py
"""
Conversor de JPEG2000 a GeoTIFF
Usado como fallback cuando rasterio no tiene soporte JP2 nativo
"""
import subprocess
import os
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

def has_gdal_translate():
    """Verifica si gdal_translate está disponible en el sistema"""
    try:
        result = subprocess.run(
            ['gdal_translate', '--version'],
            capture_output=True,
            text=True,
            timeout=5
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False

def convert_jp2_to_tif(jp2_path, force=False):
    """
    Convierte JPEG2000 a GeoTIFF usando gdal_translate
    
    Args:
        jp2_path: ruta al archivo .jp2
        force: si True, reconvierte aunque ya exista el .tif
    
    Returns:
        str: ruta al archivo GeoTIFF convertido
    
    Raises:
        FileNotFoundError: si gdal_translate no está disponible
        RuntimeError: si la conversión falla
    """
    jp2_path = Path(jp2_path)
    tif_path = jp2_path.parent / f"{jp2_path.stem}_converted.tif"
    
    # Si ya existe y no forzamos, retornar
    if tif_path.exists() and not force:
        logger.info(f"✓ Conversión ya existe: {tif_path.name}")
        return str(tif_path)
    
    # Verificar que gdal_translate está disponible
    if not has_gdal_translate():
        raise FileNotFoundError(
            "gdal_translate no encontrado. Instala GDAL o usa conda: "
            "conda install -c conda-forge gdal"
        )
    
    try:
        logger.info(f"🔄 Convirtiendo {jp2_path.name} a GeoTIFF...")
        
        cmd = [
            'gdal_translate',
            '-of', 'GTiff',
            '-co', 'COMPRESS=LZW',  # Compresión sin pérdida
            '-co', 'TILED=YES',     # Mejora rendimiento
            str(jp2_path),
            str(tif_path)
        ]
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120  # 2 minutos máximo
        )
        
        if result.returncode != 0:
            raise RuntimeError(f"Error en conversión: {result.stderr}")
        
        logger.info(f"✓ Conversión exitosa: {tif_path.name}")
        return str(tif_path)
    
    except subprocess.TimeoutExpired:
        logger.error("❌ Timeout en conversión (>2 minutos)")
        raise RuntimeError("Conversión JP2→TIF tomó demasiado tiempo")
    except Exception as e:
        logger.error(f"❌ Error convirtiendo: {e}")
        raise

def ensure_readable_format(band_path):
    """
    Asegura que el archivo esté en un formato legible por rasterio
    
    Si es JP2 y no hay soporte nativo, convierte a GeoTIFF
    
    Args:
        band_path: ruta al archivo de banda
    
    Returns:
        str: ruta al archivo (original o convertido)
    """
    band_path = str(band_path)
    
    # Si no es JP2, retornar sin cambios
    if not band_path.lower().endswith('.jp2'):
        return band_path
    
    # Verificar si rasterio puede leer JP2 nativamente
    import rasterio
    drivers = rasterio.drivers.raster_driver_extensions()
    jp2_supported = any('JP2' in driver.upper() for driver in drivers.keys())
    
    if jp2_supported:
        logger.debug("✓ Rasterio tiene soporte JP2 nativo")
        return band_path
    
    # Si no hay soporte, intentar conversión
    logger.warning("⚠️  Rasterio no soporta JP2, intentando conversión...")
    
    try:
        converted_path = convert_jp2_to_tif(band_path)
        return converted_path
    except FileNotFoundError:
        logger.error(
            "❌ No se puede convertir JP2. Necesitas instalar GDAL o "
            "reinstalar rasterio con soporte JP2"
        )
        # Retornar original y dejar que falle con error más descriptivo
        return band_path
    except Exception as e:
        logger.error(f"❌ Error en conversión: {e}")
        return band_path

def batch_convert_bands(bands_dict):
    """
    Convierte múltiples bandas JP2 a GeoTIFF
    
    Args:
        bands_dict: dict {banda: ruta_jp2}
    
    Returns:
        dict: {banda: ruta_tif_o_jp2}
    """
    converted = {}
    
    for band_name, band_path in bands_dict.items():
        try:
            converted[band_name] = ensure_readable_format(band_path)
        except Exception as e:
            logger.error(f"❌ Error procesando banda {band_name}: {e}")
            converted[band_name] = band_path  # Usar original como fallback
    
    return converted