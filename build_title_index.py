#!/usr/bin/env python3
"""
Script para generar tile_index.json
Escanea los ZIPs descargados y crea un índice con:
- Tile ID (ej: T18PWT)
- BBox del tile
- Fechas disponibles
- Rutas a los archivos
"""
import os
import json
import zipfile
import re
from pathlib import Path
from datetime import datetime
import rasterio
from rasterio.crs import CRS

def extract_tile_id_from_filename(filename):
    """
    Extrae el tile ID del nombre del producto Sentinel-2
    Ejemplo: S2A_MSIL2A_20241027T153631_N0511_R068_T18PWT_...
    Retorna: T18PWT
    """
    match = re.search(r'_T(\d{2}[A-Z]{3})_', filename)
    if match:
        return f"T{match.group(1)}"
    return None

def extract_date_from_filename(filename):
    """
    Extrae fecha del nombre del producto
    Ejemplo: S2A_MSIL2A_20241027T153631_... → 2024-10-27
    """
    match = re.search(r'_(\d{8})T\d{6}_', filename)
    if match:
        date_str = match.group(1)
        return datetime.strptime(date_str, '%Y%m%d').strftime('%Y-%m-%d')
    return None

def get_bbox_from_jp2(jp2_path):
    """Obtiene el BBox de un archivo JP2 en WGS84"""
    try:
        with rasterio.open(jp2_path) as src:
            # Obtener bounds en el CRS original (UTM)
            bounds = src.bounds
            
            # Si no está en WGS84, reproyectar
            if src.crs and src.crs != CRS.from_epsg(4326):
                from rasterio.warp import transform_bounds
                
                # Convertir bounds a WGS84
                bounds_wgs84 = transform_bounds(
                    src.crs,
                    CRS.from_epsg(4326),
                    bounds.left,
                    bounds.bottom,
                    bounds.right,
                    bounds.top
                )
                
                return list(bounds_wgs84)
            else:
                return [bounds.left, bounds.bottom, bounds.right, bounds.top]
    except Exception as e:
        print(f"Error leyendo {jp2_path}: {e}")
        return None

def scan_month_directory(month_dir):
    """
    Escanea un directorio de mes y retorna info de los tiles
    
    Returns:
        list: [{
            'tile_id': str,
            'product_name': str,
            'date': str,
            'zip_path': str,
            'bbox': [minx, miny, maxx, maxy]
        }]
    """
    raw_dir = month_dir / "raw"
    
    if not raw_dir.exists():
        print(f"⚠️  No existe {raw_dir}")
        return []
    
    tiles = []
    zip_files = list(raw_dir.glob("*.zip"))
    
    print(f"\n📂 Escaneando: {month_dir.name}")
    print(f"   ZIPs encontrados: {len(zip_files)}")
    
    for zip_path in zip_files:
        try:
            # Extraer info del nombre
            product_name = zip_path.stem
            tile_id = extract_tile_id_from_filename(product_name)
            date = extract_date_from_filename(product_name)
            
            if not tile_id or not date:
                print(f"   ⚠️  No se pudo parsear: {product_name}")
                continue
            
            # Obtener BBox (necesitamos abrir el ZIP y leer un JP2)
            bbox = None
            try:
                with zipfile.ZipFile(zip_path, 'r') as zf:
                    # Buscar cualquier JP2 para obtener el BBox
                    jp2_files = [f for f in zf.namelist() if f.endswith('.jp2') and 'IMG_DATA' in f]
                    
                    if jp2_files:
                        # Extraer temporalmente para leer metadatos
                        temp_extract = month_dir / "temp"
                        temp_extract.mkdir(exist_ok=True)
                        
                        jp2_file = jp2_files[0]
                        zf.extract(jp2_file, temp_extract)
                        
                        bbox = get_bbox_from_jp2(temp_extract / jp2_file)
                        
                        # Limpiar temporal
                        import shutil
                        shutil.rmtree(temp_extract)
            except Exception as e:
                print(f"   ⚠️  Error obteniendo BBox de {product_name}: {e}")
            
            tile_info = {
                'tile_id': tile_id,
                'product_name': product_name,
                'date': date,
                'month': month_dir.name,
                'zip_path': str(zip_path.relative_to(Path("assets"))),
                'bbox': bbox
            }
            
            tiles.append(tile_info)
            print(f"   ✓ {tile_id} - {date}")
        
        except Exception as e:
            print(f"   ❌ Error procesando {zip_path.name}: {e}")
            continue
    
    return tiles

def build_tile_index():
    """
    Construye el índice completo de tiles
    
    Retorna estructura:
    {
        "tiles": {
            "T18PWT": {
                "bbox": [...],
                "months": {
                    "2024-09": [
                        {"date": "2024-09-15", "product_name": "...", "zip_path": "..."},
                        ...
                    ],
                    "2024-10": [...]
                }
            }
        },
        "metadata": {
            "created_at": "...",
            "total_tiles": N,
            "total_products": M
        }
    }
    """
    assets_dir = Path("assets")
    
    # Buscar directorios de meses (formato YYYY-MM)
    month_dirs = [d for d in assets_dir.iterdir() 
                  if d.is_dir() and re.match(r'\d{4}-\d{2}', d.name)]
    
    if not month_dirs:
        print("❌ No se encontraron directorios de meses en assets/")
        print("   Formato esperado: assets/YYYY-MM/raw/*.zip")
        return None
    
    print(f"📅 Meses encontrados: {[d.name for d in month_dirs]}")
    
    # Escanear todos los meses
    all_tiles = []
    for month_dir in sorted(month_dirs):
        tiles = scan_month_directory(month_dir)
        all_tiles.extend(tiles)
    
    if not all_tiles:
        print("\n❌ No se encontraron tiles válidos")
        return None
    
    # Organizar por tile_id
    index = {
        "tiles": {},
        "metadata": {
            "created_at": datetime.utcnow().isoformat(),
            "total_tiles": 0,
            "total_products": len(all_tiles)
        }
    }
    
    for tile_info in all_tiles:
        tile_id = tile_info['tile_id']
        month = tile_info['month']
        
        # Crear entrada del tile si no existe
        if tile_id not in index["tiles"]:
            index["tiles"][tile_id] = {
                "bbox": tile_info['bbox'],
                "months": {}
            }
        
        # Crear entrada del mes si no existe
        if month not in index["tiles"][tile_id]["months"]:
            index["tiles"][tile_id]["months"][month] = []
        
        # Añadir producto
        index["tiles"][tile_id]["months"][month].append({
            "date": tile_info['date'],
            "product_name": tile_info['product_name'],
            "zip_path": tile_info['zip_path']
        })
    
    index["metadata"]["total_tiles"] = len(index["tiles"])
    
    return index

def main():
    """Función principal"""
    print("="*80)
    print("GENERADOR DE ÍNDICE DE TILES")
    print("="*80)
    
    # Generar índice
    index = build_tile_index()
    
    if not index:
        print("\n❌ No se pudo generar el índice")
        return
    
    # Guardar
    output_path = Path("assets/tile_index.json")
    with open(output_path, 'w') as f:
        json.dump(index, f, indent=2)
    
    print("\n" + "="*80)
    print("RESUMEN")
    print("="*80)
    print(f"✓ Índice guardado en: {output_path}")
    print(f"✓ Total de tiles únicos: {index['metadata']['total_tiles']}")
    print(f"✓ Total de productos: {index['metadata']['total_products']}")
    
    print("\nTiles encontrados:")
    for tile_id, tile_data in index["tiles"].items():
        months = list(tile_data["months"].keys())
        total_products = sum(len(products) for products in tile_data["months"].values())
        print(f"  • {tile_id}: {total_products} productos en {len(months)} meses {months}")
    
    print("\n" + "="*80)
    print("✅ Índice generado exitosamente")
    print("="*80)

if __name__ == "__main__":
    main()