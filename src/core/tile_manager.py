# src/core/tile_manager.py
"""
Gestor de tiles Sentinel-2 pre-descargados
Maneja búsqueda, extracción y acceso a tiles locales
"""
import os
import json
import zipfile
from pathlib import Path
from shapely.geometry import Point, box
from shapely.ops import unary_union
import logging

logger = logging.getLogger(__name__)

TILE_INDEX_PATH = "assets/tile_index.json"

class TileManager:
    """Gestiona tiles Sentinel-2 pre-descargados"""
    
    def __init__(self):
        self.index = self.load_index()
    
    def load_index(self):
        """Carga el índice de tiles"""
        if not os.path.exists(TILE_INDEX_PATH):
            raise FileNotFoundError(
                f"No existe {TILE_INDEX_PATH}. "
                f"Ejecuta primero: python build_tile_index.py"
            )
        
        with open(TILE_INDEX_PATH, 'r') as f:
            index = json.load(f)
        
        logger.info(f"✓ Índice cargado: {index['metadata']['total_tiles']} tiles, "
                   f"{index['metadata']['total_products']} productos")
        
        return index
    
    def find_tiles_for_point(self, lat, lon):
        """
        Encuentra qué tile(s) contienen un punto
        
        Args:
            lat: latitud
            lon: longitud
        
        Returns:
            list: tile_ids que contienen el punto
        """
        point = Point(lon, lat)
        matching_tiles = []
        
        for tile_id, tile_data in self.index["tiles"].items():
            if tile_data["bbox"]:
                tile_bbox = box(*tile_data["bbox"])
                if tile_bbox.contains(point):
                    matching_tiles.append(tile_id)
        
        return matching_tiles
    
    def find_tiles_for_bbox(self, bbox):
        """
        Encuentra qué tile(s) intersectan con un BBox
        
        Args:
            bbox: [minx, miny, maxx, maxy]
        
        Returns:
            list: tile_ids que intersectan
        """
        query_box = box(*bbox)
        matching_tiles = []
        
        for tile_id, tile_data in self.index["tiles"].items():
            if tile_data["bbox"]:
                tile_bbox = box(*tile_data["bbox"])
                if tile_bbox.intersects(query_box):
                    matching_tiles.append(tile_id)
        
        return matching_tiles
    
    def get_available_months(self, tile_id):
        """Obtiene meses disponibles para un tile"""
        if tile_id not in self.index["tiles"]:
            return []
        
        return list(self.index["tiles"][tile_id]["months"].keys())
    
    def get_products_for_month(self, tile_id, month):
        """
        Obtiene productos disponibles de un tile en un mes
        
        Args:
            tile_id: str (ej: "T18PWT")
            month: str (ej: "2024-09")
        
        Returns:
            list: productos disponibles
        """
        if tile_id not in self.index["tiles"]:
            return []
        
        months = self.index["tiles"][tile_id]["months"]
        if month not in months:
            return []
        
        return months[month]
    
    def extract_bands_if_needed(self, product_info, bands=['B04', 'B08'], resolution='10m'):
        """
        Extrae bandas de un producto si no existen ya
        
        Args:
            product_info: dict con info del producto
            bands: bandas a extraer
            resolution: resolución
        
        Returns:
            dict: {banda: ruta_archivo} o {} si falla
        """
        zip_path = Path("assets") / product_info["zip_path"]
        product_name = product_info["product_name"]
        month = product_info.get("month", zip_path.parent.parent.name)
        
        # Directorio donde se extraerán las bandas
        bands_dir = Path("assets") / month / "bands" / product_name
        bands_dir.mkdir(parents=True, exist_ok=True)
        
        extracted = {}
        
        # Verificar si ya existen las bandas
        all_exist = True
        for band in bands:
            # Buscar archivo de banda (puede tener nombres variados)
            band_files = list(bands_dir.rglob(f"*_{band}_{resolution}.jp2"))
            
            if band_files:
                extracted[band] = str(band_files[0])
            else:
                all_exist = False
                break
        
        # Si todas existen, retornar rutas
        if all_exist:
            logger.info(f"✓ Bandas ya extraídas: {product_name}")
            return extracted
        
        # Si no existen, extraer del ZIP
        logger.info(f"📦 Extrayendo bandas de {product_name}...")
        
        try:
            if not zipfile.is_zipfile(zip_path):
                logger.error(f"❌ No es un ZIP válido: {zip_path}")
                return {}
            
            with zipfile.ZipFile(zip_path, 'r') as zf:
                all_files = zf.namelist()
                
                for band in bands:
                    band_pattern = f"_{band}_{resolution}.jp2"
                    band_files = [f for f in all_files 
                                 if band_pattern in f and 'IMG_DATA' in f]
                    
                    if band_files:
                        band_file = band_files[0]
                        logger.info(f"   Extrayendo {band}...")
                        
                        # Extraer
                        zf.extract(band_file, bands_dir)
                        extracted_path = bands_dir / band_file
                        
                        if extracted_path.exists():
                            extracted[band] = str(extracted_path)
                        else:
                            logger.warning(f"⚠️  {band} no se extrajo correctamente")
                    else:
                        logger.warning(f"⚠️  {band} no encontrada en ZIP")
            
            if extracted:
                logger.info(f"✓ Extracción completada: {len(extracted)}/{len(bands)} bandas")
            else:
                logger.error(f"❌ No se pudo extraer ninguna banda")
            
            return extracted
        
        except Exception as e:
            logger.error(f"❌ Error extrayendo bandas: {e}")
            return {}
    
    def find_best_product(self, tile_id, month, max_cloud_cover=None):
        """
        Encuentra el mejor producto para un tile en un mes
        
        Args:
            tile_id: ID del tile
            month: mes en formato YYYY-MM
            max_cloud_cover: cobertura nubosa máxima (si aplica)
        
        Returns:
            dict: info del producto o None
        """
        products = self.get_products_for_month(tile_id, month)
        
        if not products:
            return None
        
        # Por ahora, retornar el más reciente
        # TODO: Considerar cloud_cover si está disponible
        products_sorted = sorted(products, key=lambda p: p['date'], reverse=True)
        
        best = products_sorted[0]
        best['month'] = month  # Añadir mes para extract_bands_if_needed
        
        return best
    
    def get_tile_coverage_summary(self):
        """Retorna resumen de cobertura de tiles"""
        summary = {}
        
        for tile_id, tile_data in self.index["tiles"].items():
            months = list(tile_data["months"].keys())
            total_products = sum(len(p) for p in tile_data["months"].values())
            
            summary[tile_id] = {
                "bbox": tile_data["bbox"],
                "months_available": months,
                "total_products": total_products
            }
        
        return summary

# Instancia global
_tile_manager = None

def get_tile_manager():
    """Obtiene instancia singleton del TileManager"""
    global _tile_manager
    if _tile_manager is None:
        _tile_manager = TileManager()
    return _tile_manager