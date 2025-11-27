# src/core/processing.py
import rasterio
import numpy as np
import os
from rasterio.mask import mask
from rasterio.warp import calculate_default_transform, reproject, Resampling
from shapely.geometry import box, mapping
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

def read_band_as_array(path):
    """Lee una banda como array numpy"""
    with rasterio.open(path) as src:
        arr = src.read(1).astype('float32')
        profile = src.profile
    return arr, profile

def compute_ndvi(nir_array, red_array):
    """
    Calcula NDVI (Normalized Difference Vegetation Index)
    
    NDVI = (NIR - RED) / (NIR + RED)
    
    Valores:
        -1 a 0: agua, nubes, nieve
        0 a 0.2: suelo desnudo, roca
        0.2 a 0.4: vegetación escasa
        0.4 a 0.6: vegetación moderada
        0.6 a 1: vegetación densa y saludable
    """
    logger.info("🌱 Calculando NDVI...")
    
    # Evitar división por cero
    np.seterr(divide='ignore', invalid='ignore')
    
    # Calcular NDVI
    ndvi = (nir_array - red_array) / (nir_array + red_array)
    
    # Manejar valores inválidos
    ndvi = np.where(np.isnan(ndvi), -1.0, ndvi)
    ndvi = np.where(np.isinf(ndvi), -1.0, ndvi)
    
    # Clip a rango válido
    ndvi = np.clip(ndvi, -1, 1)
    
    # Estadísticas
    valid_pixels = ndvi[ndvi > -1]
    if len(valid_pixels) > 0:
        logger.info(f"   Mean NDVI: {np.mean(valid_pixels):.3f}")
        logger.info(f"   Std NDVI: {np.std(valid_pixels):.3f}")
        logger.info(f"   Range: [{np.min(valid_pixels):.3f}, {np.max(valid_pixels):.3f}]")
    
    return ndvi

def save_ndvi_geotiff(ndvi_array, profile, out_path):
    """Guarda NDVI como GeoTIFF"""
    profile.update(
        dtype=rasterio.float32,
        count=1,
        compress='lzw'  # Compresión para reducir tamaño
    )
    
    with rasterio.open(out_path, 'w', **profile) as dst:
        dst.write(ndvi_array.astype(rasterio.float32), 1)
    
    logger.info(f"💾 NDVI guardado: {out_path}")

def create_ndvi_visualization(ndvi, out_path, dpi=150):
    """
    Crea visualización del NDVI con colormap mejorado y contrast stretching
    """
    logger.info("🎨 Creando visualización...")
    
    # Calcular percentiles para contrast stretching
    valid_pixels = ndvi[ndvi > -1]
    if len(valid_pixels) == 0:
        logger.error("No hay píxeles válidos para visualizar")
        return
    
    # Usar percentiles para mejor contraste (ignorar extremos)
    vmin = np.percentile(valid_pixels, 2)   # Percentil 2%
    vmax = np.percentile(valid_pixels, 98)  # Percentil 98%
    
    # Asegurar rango mínimo
    if vmax - vmin < 0.1:
        vmin = max(-0.2, vmin - 0.1)
        vmax = min(1.0, vmax + 0.1)
    
    logger.info(f"   Rango de visualización: [{vmin:.3f}, {vmax:.3f}]")
    
    # Colormap mejorado (más vibrante, estilo Copernicus)
    colors = [
        '#0C2C84',  # Azul oscuro (agua)
        '#41B6C4',  # Azul claro
        '#8B4513',  # Marrón (suelo)
        '#FED976',  # Amarillo pálido
        '#FEB24C',  # Amarillo/naranja
        '#FD8D3C',  # Naranja
        '#A1D99B',  # Verde muy claro
        '#74C476',  # Verde claro
        '#41AB5D',  # Verde medio
        '#238B45',  # Verde oscuro
        '#006D2C',  # Verde muy oscuro
        '#00441B'   # Verde casi negro
    ]
    n_bins = 256
    cmap = mcolors.LinearSegmentedColormap.from_list('ndvi_enhanced', colors, N=n_bins)
    
    # Crear figura con mejor calidad
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Aplicar gamma correction para realzar verdes (similar a Copernicus)
    # Valores > 0.5 se realzan más
    ndvi_display = ndvi.copy()
    mask_green = (ndvi_display > 0.4) & (ndvi_display < 1.0)
    ndvi_display[mask_green] = np.power(ndvi_display[mask_green], 0.8)  # Gamma < 1 = más brillante
    
    # Mostrar NDVI con escala dinámica
    im = ax.imshow(ndvi_display, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='bilinear')
    
    # Colorbar mejorado
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, extend='both')
    cbar.set_label('NDVI', rotation=270, labelpad=25, fontsize=14, fontweight='bold')
    
    # Etiquetas de referencia más descriptivas
    cbar.ax.text(2.0, vmin + (vmax-vmin)*0.05, 'Agua/Nubes', 
                 ha='left', va='center', fontsize=10, fontweight='bold')
    cbar.ax.text(2.0, vmin + (vmax-vmin)*0.20, 'Suelo desnudo', 
                 ha='left', va='center', fontsize=10, fontweight='bold')
    cbar.ax.text(2.0, vmin + (vmax-vmin)*0.40, 'Veg. Escasa', 
                 ha='left', va='center', fontsize=10, fontweight='bold')
    cbar.ax.text(2.0, vmin + (vmax-vmin)*0.60, 'Veg. Moderada', 
                 ha='left', va='center', fontsize=10, fontweight='bold')
    cbar.ax.text(2.0, vmin + (vmax-vmin)*0.85, 'Veg. Saludable', 
                 ha='left', va='center', fontsize=10, fontweight='bold', color='darkgreen')
    
    # Título mejorado
    mean_val = np.mean(valid_pixels)
    std_val = np.std(valid_pixels)
    ax.set_title(
        f'NDVI - Índice de Vegetación\n'
        f'Media: {mean_val:.3f} | Desv. Est: {std_val:.3f} | Rango: [{vmin:.2f}, {vmax:.2f}]',
        fontsize=16, fontweight='bold', pad=20
    )
    
    # Agregar leyenda de interpretación
    from matplotlib.patches import Rectangle
    legend_elements = [
        Rectangle((0,0),1,1, fc='#8B4513', label=f'Suelo (<0.2): {int(np.sum(valid_pixels < 0.2))} px'),
        Rectangle((0,0),1,1, fc='#FEB24C', label=f'Veg. Baja (0.2-0.4): {int(np.sum((valid_pixels >= 0.2) & (valid_pixels < 0.4)))} px'),
        Rectangle((0,0),1,1, fc='#74C476', label=f'Veg. Moderada (0.4-0.6): {int(np.sum((valid_pixels >= 0.4) & (valid_pixels < 0.6)))} px'),
        Rectangle((0,0),1,1, fc='#238B45', label=f'Veg. Saludable (>0.6): {int(np.sum(valid_pixels >= 0.6))} px'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=10, 
              framealpha=0.9, edgecolor='black')
    
    # Ocultar ejes
    ax.axis('off')
    
    # Guardar con alta calidad
    plt.savefig(out_path, bbox_inches='tight', dpi=dpi, facecolor='white', 
                edgecolor='none', pad_inches=0.1)
    plt.close()
    
    logger.info(f"✓ Visualización guardada: {out_path}")

def crop_to_bbox(band_path, bbox):
    """
    Recorta una banda a un BBox específico
    
    Args:
        band_path: ruta al archivo de banda (.jp2, .tif, etc)
        bbox: [minx, miny, maxx, maxy] en WGS84 (EPSG:4326)
    
    Returns:
        (array, profile): datos recortados y metadatos
    """
    from rasterio.warp import transform_geom
    
    logger.info(f"✂️  Recortando a BBox: {bbox}")
    logger.info(f"   Archivo: {band_path}")
    
    if not os.path.exists(band_path):
        raise FileNotFoundError(f"Archivo de banda no encontrado: {band_path}")
    
    try:
        with rasterio.open(band_path) as src:
            logger.info(f"   CRS original: {src.crs}")
            logger.info(f"   Dimensiones originales: {src.width}x{src.height}")
            
            # Crear geometría del BBox en WGS84
            bbox_geom = box(*bbox)
            bbox_geom_dict = mapping(bbox_geom)
            
            # Reproyectar geometría al CRS de la imagen
            if src.crs != 'EPSG:4326':
                logger.info(f"   Reproyectando BBox de EPSG:4326 a {src.crs}")
                bbox_geom_dict = transform_geom(
                    'EPSG:4326',  # CRS origen (WGS84)
                    src.crs,      # CRS destino (el de la imagen)
                    bbox_geom_dict
                )
            
            geom = [bbox_geom_dict]
            
            # Recortar
            out_image, out_transform = mask(src, geom, crop=True, all_touched=True)
            
            # Actualizar metadata
            out_meta = src.meta.copy()
            out_meta.update({
                "driver": "GTiff",
                "height": out_image.shape[1],
                "width": out_image.shape[2],
                "transform": out_transform
            })
            
            logger.info(f"   Dimensiones recortadas: {out_image.shape[2]}x{out_image.shape[1]} pixels")
            
            # Verificar que tenemos datos válidos
            if out_image.shape[1] == 0 or out_image.shape[2] == 0:
                raise ValueError(
                    f"El recorte resultó en imagen vacía. "
                    f"Verifica que el BBox intersecta con la imagen."
                )
            
            return out_image[0].astype('float32'), out_meta
    
    except ValueError as e:
        if "do not overlap" in str(e):
            logger.error(
                f"❌ El área solicitada (BBox: {bbox}) no intersecta con la imagen. "
                f"Imagen CRS: {src.crs if 'src' in locals() else 'desconocido'}"
            )
            raise ValueError(
                f"El área solicitada está fuera de la cobertura de la imagen satelital. "
                f"Verifica las coordenadas (lat/lon) y que estén dentro del área de la imagen."
            )
        raise
    except rasterio.errors.RasterioIOError as e:
        logger.error(f"❌ Error leyendo archivo raster: {e}")
        raise ValueError(
            f"No se pudo leer el archivo {band_path}. "
            f"Si es .jp2, necesitas: conda install -c conda-forge gdal rasterio"
        )
    except Exception as e:
        logger.error(f"❌ Error procesando banda: {e}", exc_info=True)
        raise

def compute_additional_indices(nir, red, blue=None, swir=None):
    """
    Calcula índices espectrales adicionales
    
    Returns:
        dict con índices calculados
    """
    indices = {}
    
    # NDVI (ya calculado por separado, pero incluido para completitud)
    ndvi = (nir - red) / (nir + red + 1e-8)
    indices['NDVI'] = np.clip(ndvi, -1, 1)
    
    # EVI (Enhanced Vegetation Index) - requiere banda azul
    if blue is not None:
        evi = 2.5 * ((nir - red) / (nir + 6 * red - 7.5 * blue + 1))
        indices['EVI'] = np.clip(evi, -1, 1)
    
    # NDWI (Normalized Difference Water Index) - requiere SWIR
    if swir is not None:
        ndwi = (nir - swir) / (nir + swir + 1e-8)
        indices['NDWI'] = np.clip(ndwi, -1, 1)
    
    # SAVI (Soil Adjusted Vegetation Index)
    L = 0.5  # factor de ajuste de suelo
    savi = ((nir - red) / (nir + red + L)) * (1 + L)
    indices['SAVI'] = np.clip(savi, -1, 1)
    
    return indices

def detect_stress_zones(ndvi, threshold=0.35):
    """
    Detecta zonas con posible estrés vegetal
    
    Args:
        ndvi: array NDVI
        threshold: umbral de NDVI para considerar estrés
    
    Returns:
        binary mask donde 1 = zona con estrés
    """
    stress_mask = (ndvi < threshold) & (ndvi > 0)
    
    stress_percentage = (np.sum(stress_mask) / np.sum(ndvi > 0)) * 100
    logger.info(f"⚠️  Zonas con posible estrés: {stress_percentage:.1f}%")
    
    return stress_mask

def create_multitemporal_comparison(ndvi_list, dates, out_path):
    """
    Crea comparación temporal de múltiples NDVIs
    
    Args:
        ndvi_list: lista de arrays NDVI
        dates: lista de fechas correspondientes
        out_path: ruta de salida
    """
    n = len(ndvi_list)
    fig, axes = plt.subplots(1, n, figsize=(5*n, 5))
    
    if n == 1:
        axes = [axes]
    
    for i, (ndvi, date) in enumerate(zip(ndvi_list, dates)):
        ax = axes[i]
        im = ax.imshow(ndvi, cmap='RdYlGn', vmin=-0.2, vmax=1.0)
        ax.set_title(f'{date}\nMean: {np.nanmean(ndvi):.3f}')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046)
    
    plt.suptitle('Comparación Temporal NDVI', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches='tight', dpi=150)
    plt.close()
    
    logger.info(f"✓ Comparación temporal guardada: {out_path}")