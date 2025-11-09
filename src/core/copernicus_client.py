# src/core/copernicus_client.py
import os
import requests
import zipfile
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
import logging
# from src.core import cache_manager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()
CDSE_USERNAME = os.getenv("CDSE_USER")
CDSE_PASSWORD = os.getenv("CDSE_PASS")

# URLs correctas
TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CATALOG_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"

def get_token():
    """Obtiene token de acceso de Copernicus"""
    if not CDSE_USERNAME or not CDSE_PASSWORD:
        raise ValueError("CDSE_USER y CDSE_PASS deben estar configurados en .env")
    
    try:
        resp = requests.post(
            TOKEN_URL,
            data={
                'grant_type': 'password',
                'username': CDSE_USERNAME,
                'password': CDSE_PASSWORD,
                'client_id': 'cdse-public'  # CLIENT ID CORRECTO
            },
            timeout=30
        )
        resp.raise_for_status()
        token = resp.json()['access_token']
        logger.info("✓ Token obtenido exitosamente")
        return token
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 401:
            logger.error("❌ Credenciales inválidas. Verifica CDSE_USER y CDSE_PASS en .env")
            logger.error(f"   Usuario actual: {CDSE_USERNAME}")
        raise
    except Exception as e:
        logger.error(f"❌ Error obteniendo token: {e}")
        raise

def search_sentinel2(bbox, date_from, date_to, max_cloud_cover=30, token=None):
    """
    Busca productos Sentinel-2 L2A
    
    Args:
        bbox: [minx, miny, maxx, maxy] en WGS84
        date_from: str formato 'YYYY-MM-DD'
        date_to: str formato 'YYYY-MM-DD'
        max_cloud_cover: int, cobertura nubosa máxima (0-100)
        token: str, token de autenticación (opcional)
    
    Returns:
        list: productos encontrados
    """
    if token is None:
        token = get_token()
    
    # Construir filtro OData
    # Formato de fechas ISO 8601
    date_from_iso = f"{date_from}T00:00:00.000Z"
    date_to_iso = f"{date_to}T23:59:59.999Z"
    
    # Geometry filter (WKT polygon)
    minx, miny, maxx, maxy = bbox
    wkt = f"POLYGON(({minx} {miny},{maxx} {miny},{maxx} {maxy},{minx} {maxy},{minx} {miny}))"
    
    # OData filter
    filter_query = (
        f"Collection/Name eq 'SENTINEL-2' and "
        f"OData.CSC.Intersects(area=geography'SRID=4326;{wkt}') and "
        f"ContentDate/Start gt {date_from_iso} and "
        f"ContentDate/Start lt {date_to_iso} and "
        f"Attributes/OData.CSC.DoubleAttribute/any(att:att/Name eq 'cloudCover' and att/OData.CSC.DoubleAttribute/Value le {max_cloud_cover})"
    )
    
    headers = {'Authorization': f'Bearer {token}'}
    params = {
        '$filter': filter_query,
        '$orderby': 'ContentDate/Start desc',
        '$top': 10,  # Limitar resultados
        '$expand': 'Attributes'
    }
    
    try:
        logger.info(f"🔍 Buscando productos Sentinel-2...")
        logger.info(f"   BBox: {bbox}")
        logger.info(f"   Fechas: {date_from} a {date_to}")
        logger.info(f"   Max cloud cover: {max_cloud_cover}%")
        
        r = requests.get(CATALOG_URL, params=params, headers=headers, timeout=60)
        r.raise_for_status()
        
        data = r.json()
        items = data.get('value', [])
        
        logger.info(f"✓ Encontrados {len(items)} productos")
        
        return items
    except Exception as e:
        logger.error(f"❌ Error en búsqueda: {e}")
        raise

def download_product(product_id, token, target_dir):
    """
    Descarga un producto completo de Sentinel-2
    
    Args:
        product_id: str, ID del producto
        token: str, token de autenticación
        target_dir: str, directorio destino
    
    Returns:
        str: ruta al archivo descargado
    """
    download_url = f"https://zipper.dataspace.copernicus.eu/odata/v1/Products({product_id})/$value"
    
    headers = {'Authorization': f'Bearer {token}'}
    target_path = Path(target_dir)
    target_path.mkdir(parents=True, exist_ok=True)
    
    zip_file = target_path / f"{product_id}.zip"
    
    try:
        logger.info(f"⬇️  Descargando producto {product_id[:20]}...")
        
        with requests.get(download_url, headers=headers, stream=True, timeout=300) as r:
            r.raise_for_status()
            total_size = int(r.headers.get('content-length', 0))
            
            with open(zip_file, 'wb') as f:
                downloaded = 0
                for chunk in r.iter_content(chunk_size=8192*16):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size > 0:
                            progress = (downloaded / total_size) * 100
                            logger.info(f"   Progreso: {progress:.1f}%")
        
        logger.info(f"✓ Descarga completada: {zip_file.name}")
        return str(zip_file)
    
    except Exception as e:
        logger.error(f"❌ Error descargando producto: {e}")
        if zip_file.exists():
            zip_file.unlink()
        raise

def extract_bands(zip_path, bands=['B04', 'B08'], resolution='10m'):
    """
    Extrae bandas específicas de un producto Sentinel-2
    
    Args:
        zip_path: str, ruta al archivo ZIP
        bands: list, bandas a extraer (ej: ['B04', 'B08'])
        resolution: str, resolución ('10m', '20m', '60m')
    
    Returns:
        dict: {banda: ruta_archivo}
    """
    extracted = {}
    zip_path = Path(zip_path)
    extract_dir = zip_path.parent / zip_path.stem
    
    try:
        logger.info(f"📦 Extrayendo bandas {bands} de {zip_path.name}...")
        
        # Verificar que el ZIP no esté corrupto
        if not zipfile.is_zipfile(zip_path):
            logger.error(f"❌ Archivo no es un ZIP válido: {zip_path}")
            return {}
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            # Listar archivos en el ZIP
            all_files = zip_ref.namelist()
            
            if not all_files:
                logger.warning(f"⚠️  ZIP vacío: {zip_path.name}")
                return {}
            
            # Buscar archivos de bandas
            for band in bands:
                # Patrón: */GRANULE/*/IMG_DATA/R10m/*_B04_10m.jp2
                band_pattern = f"_{band}_{resolution}.jp2"
                
                band_files = [f for f in all_files if band_pattern in f and 'IMG_DATA' in f]
                
                if band_files:
                    band_file = band_files[0]
                    logger.info(f"   Extrayendo {band}...")
                    
                    try:
                        # Extraer solo este archivo
                        zip_ref.extract(band_file, extract_dir)
                        extracted_path = extract_dir / band_file
                        
                        # Verificar que el archivo existe después de extraer
                        if extracted_path.exists():
                            extracted[band] = str(extracted_path)
                        else:
                            logger.warning(f"⚠️  Banda {band} no se extrajo correctamente")
                    except Exception as e:
                        logger.error(f"❌ Error extrayendo banda {band}: {e}")
                        continue
                else:
                    logger.warning(f"⚠️  Banda {band} no encontrada en el producto")
        
        if extracted:
            logger.info(f"✓ Extracción completada: {len(extracted)}/{len(bands)} bandas")
        else:
            logger.error(f"❌ No se pudo extraer ninguna banda de {zip_path.name}")
        
        return extracted
    
    except zipfile.BadZipFile:
        logger.error(f"❌ ZIP corrupto: {zip_path.name}")
        return {}
    except Exception as e:
        logger.error(f"❌ Error extrayendo bandas: {e}")
        return {}

def search_and_download(bbox, date_from, date_to, target_dir, max_cloud_cover=30, max_products=3, use_cache=True):
    """
    Busca, descarga y extrae productos Sentinel-2 (con sistema de caché)
    
    Args:
        use_cache: si True, intenta usar productos cacheados antes de descargar
    
    Returns:
        list: [{
            'product_id': str,
            'date': str,
            'cloud_cover': float,
            'bands': {banda: ruta}
        }]
    """

    
    # # 1. Verificar caché primero
    # if use_cache:
    #     logger.info("🔍 Verificando caché...")
    #     cached_products = cache_manager.check_cached_products(
    #         bbox, date_from, date_to, max_cloud_cover
    #     )
        
    #     if cached_products:
    #         logger.info(f"🎉 Usando {len(cached_products)} productos del caché (sin descarga)")
            
    #         # Actualizar last_used de cada producto
    #         for cached in cached_products:
    #             cache_manager.update_last_used(cached["product_id"])
            
    #         # Convertir al formato esperado
    #         return [cache_manager.format_product_for_processing(p) for p in cached_products[:max_products]]
    
    # 2. Si no hay en caché, buscar y descargar
    logger.info("⬇️  No hay caché disponible, descargando productos...")
    token = get_token()
    
    # Buscar productos
    items = search_sentinel2(bbox, date_from, date_to, max_cloud_cover, token)
    
    if not items:
        logger.warning("⚠️  No se encontraron productos para los criterios especificados")
        return []
    
    # Limitar número de productos a descargar
    items = items[:max_products]
    
    # Generar search_key para caché
    # search_key = cache_manager.generate_search_key(bbox, date_from, date_to, max_cloud_cover)
    
    downloaded_products = []
    
    for item in items:
        try:
            product_id = item['Id']
            product_name = item['Name']
            
            # Obtener cloud cover de los atributos
            cloud_cover = None
            for attr in item.get('Attributes', []):
                if attr.get('Name') == 'cloudCover':
                    cloud_cover = attr.get('Value')
                    break
            
            logger.info(f"\n📡 Procesando: {product_name}")
            logger.info(f"   Cloud cover: {cloud_cover}%")
            
            # Descargar producto
            zip_path = download_product(product_id, token, target_dir)
            
            # Extraer bandas necesarias para NDVI (Red=B04, NIR=B08)
            bands = extract_bands(zip_path, bands=['B04', 'B08'], resolution='10m')
            
            product_data = {
                'product_id': product_id,
                'product_name': product_name,
                'date': item['ContentDate']['Start'],
                'cloud_cover': cloud_cover,
                'bands': bands,
                'zip_path': zip_path
            }
            
            # Añadir al caché
            # cache_manager.add_to_cache(search_key, product_data)
            
            downloaded_products.append(product_data)
            
        except Exception as e:
            logger.error(f"❌ Error procesando producto {product_id}: {e}")
            continue
    
    logger.info(f"\n✓ Procesamiento completado: {len(downloaded_products)} productos listos")
    return downloaded_products