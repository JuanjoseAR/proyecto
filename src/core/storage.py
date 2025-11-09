# src/core/storage.py
import json
import os
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

METADATA = "assets/metadata.json"

def load_metadata():
    """Carga metadata, creando archivo vacío si no existe o está corrupto"""
    if not os.path.exists(METADATA):
        logger.info("📝 Creando nuevo archivo metadata.json")
        return {"scenes": []}
    
    try:
        with open(METADATA, "r") as f:
            content = f.read().strip()
            
            # Si está vacío, retornar estructura por defecto
            if not content:
                logger.warning("⚠️  metadata.json estaba vacío, usando estructura por defecto")
                return {"scenes": []}
            
            data = json.loads(content)
            
            # Verificar estructura válida
            if not isinstance(data, dict) or "scenes" not in data:
                logger.warning("⚠️  metadata.json tiene estructura inválida, recreando")
                return {"scenes": []}
            
            return data
    
    except json.JSONDecodeError as e:
        logger.error(f"❌ metadata.json corrupto: {e}")
        logger.info("🔧 Recreando archivo metadata.json")
        
        # Hacer backup del archivo corrupto
        if os.path.exists(METADATA):
            backup_path = f"{METADATA}.backup.{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            try:
                os.rename(METADATA, backup_path)
                logger.info(f"💾 Backup guardado en: {backup_path}")
            except:
                pass
        
        return {"scenes": []}
    
    except Exception as e:
        logger.error(f"❌ Error leyendo metadata: {e}")
        return {"scenes": []}

def save_metadata(data):
    """Guarda metadata con manejo de errores"""
    try:
        # Asegurar directorio
        os.makedirs(os.path.dirname(METADATA), exist_ok=True)
        
        # Validar estructura antes de guardar
        if not isinstance(data, dict) or "scenes" not in data:
            logger.error("❌ Intentando guardar metadata con estructura inválida")
            data = {"scenes": []}
        
        # Guardar con indentación para legibilidad
        with open(METADATA, "w") as f:
            json.dump(data, f, indent=2, default=str)
        
        logger.debug(f"✓ Metadata guardada: {len(data.get('scenes', []))} escenas")
    
    except Exception as e:
        logger.error(f"❌ Error guardando metadata: {e}")
        raise

def add_scene_record(record):
    """Añade un registro de escena al metadata"""
    try:
        m = load_metadata()
        
        # Validar que scenes sea una lista
        if not isinstance(m.get("scenes"), list):
            logger.warning("⚠️  'scenes' no es una lista, recreando")
            m["scenes"] = []
        
        m["scenes"].append(record)
        save_metadata(m)
        
        logger.info(f"✓ Escena añadida: {record.get('id', 'unknown')}")
    
    except Exception as e:
        logger.error(f"❌ Error añadiendo escena: {e}")
        # No lanzar excepción para que el análisis continúe
        # aunque no se guarde el historial
        logger.warning("⚠️  El análisis continuará sin guardar en historial")

def get_scene_by_id(scene_id):
    """Obtiene una escena por su ID"""
    try:
        m = load_metadata()
        for scene in m.get("scenes", []):
            if scene.get("id") == scene_id:
                return scene
        return None
    except Exception as e:
        logger.error(f"❌ Error buscando escena: {e}")
        return None

def delete_scene(scene_id):
    """Elimina una escena del historial"""
    try:
        m = load_metadata()
        scenes = m.get("scenes", [])
        m["scenes"] = [s for s in scenes if s.get("id") != scene_id]
        save_metadata(m)
        logger.info(f"✓ Escena eliminada: {scene_id}")
        return True
    except Exception as e:
        logger.error(f"❌ Error eliminando escena: {e}")
        return False