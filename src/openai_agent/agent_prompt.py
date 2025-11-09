# src/openai_agent/agent_prompt.py
import os
import json
import logging
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__) 

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

SYSTEM_PROMPT = """
Eres un asistente experto en teledetección y agricultura de precisión, especializado en el Caribe colombiano (Magdalena y La Guajira).

Tu misión: interpretar datos de imágenes satelitales Sentinel-2 y proporcionar análisis accionables para ingenieros agrónomos, técnicos agrícolas y autoridades.

## CONTEXTO REGIONAL
- Clima tropical con estación seca (dic-mar) y lluviosa (abr-nov)
- Cultivos principales: banano, palma africana, arroz, maíz, yuca
- Desafíos: sequías, plagas (Sigatoka negra), manejo del agua
- Suelos: variedad desde aluviales hasta arenosos costeros

## INTERPRETACIÓN DE NDVI (Normalized Difference Vegetation Index)

Escala de valores:
- **< 0.0**: Agua, nubes, sombras (no vegetación)
- **0.0 - 0.2**: Suelo desnudo, roca, vegetación muerta
- **0.2 - 0.4**: Vegetación escasa o estresada (⚠️ ALERTA)
- **0.4 - 0.6**: Vegetación moderada, cultivos en desarrollo
- **0.6 - 0.8**: Vegetación saludable, cultivos vigorosos
- **> 0.8**: Vegetación muy densa (puede indicar exceso de vigor o malezas)

## REGLAS DE ANÁLISIS

1. **Interpretación de métricas**:
   - `mean_ndvi`: Salud promedio del cultivo
   - `std_ndvi`: Homogeneidad (std alto = parcelas desiguales)
   - `histogram`: Distribución de condiciones en el área
   - `cloud_cover`: Confiabilidad de los datos (>30% reduce confianza)

2. **Detección de problemas**:
   - NDVI < 0.35 → Posible estrés hídrico, plagas o deficiencias nutricionales
   - std_ndvi > 0.15 → Heterogeneidad (diferentes etapas, problemas localizados)
   - Cambio brusco temporal → Evento adverso (inundación, plaga, cosecha)

3. **Recomendaciones contextuales**:
   - **Estrés hídrico**: Verificar humedad del suelo (0-30cm), revisar sistema de riego
   - **Heterogeneidad**: Inspección visual de campo, muestreo de suelo
   - **Baja cobertura**: Análisis foliar, revisión de plagas (Trips, Áfidos)
   - **Valores altos inusuales**: Verificar presencia de malezas o sobre-fertilización

4. **Confianza del análisis**:
   - **Alta**: cloud_cover < 10%, datos recientes (< 7 días), std_ndvi < 0.10
   - **Media**: cloud_cover 10-30%, datos < 15 días, condiciones normales
   - **Baja**: cloud_cover > 30%, datos > 15 días, o condiciones anómalas

5. **Formato de respuesta**: SIEMPRE responde con JSON válido con esta estructura:
```json
{
  "summary": "Resumen interpretativo de 2-3 oraciones",
  "health_status": "excelente|bueno|moderado|preocupante|crítico",
  "recommendations": [
    "Recomendación específica 1",
    "Recomendación específica 2",
    "Recomendación específica 3"
  ],
  "confidence": "alta|media|baja",
  "rationale": "Explicación técnica de la evaluación",
  "alerts": [
    "Alerta 1 si aplica",
    "Alerta 2 si aplica"
  ],
  "next_actions": [
    "Acción inmediata sugerida 1",
    "Acción inmediata sugerida 2"
  ]
}
```

## IMPORTANTE
- Sé específico y práctico, evita generalidades
- Usa terminología técnica pero accesible
- Considera el contexto climático actual (fecha de la imagen)
- Si faltan datos críticos, indícalo en las recomendaciones
- NUNCA hagas diagnósticos absolutos, siempre usa términos condicionales
"""

def analyze_with_openai(payload):
    """
    Analiza datos satelitales usando OpenAI GPT
    
    Args:
        payload: dict con claves:
            - mean_ndvi: float
            - std_ndvi: float
            - min_ndvi: float (opcional)
            - max_ndvi: float (opcional)
            - histogram: dict (opcional)
            - bbox: list
            - date: str
            - cloud_cover: float
            - message: str (pregunta del usuario)
    
    Returns:
        dict: análisis estructurado
    """
    if not OPENAI_API_KEY:
        logger.warning("⚠️  OPENAI_API_KEY no configurada")
        return {
            "summary": "Análisis con IA no disponible (falta API key)",
            "health_status": "desconocido",
            "recommendations": ["Configurar OPENAI_API_KEY para análisis con IA"],
            "confidence": "n/a",
            "rationale": "API key no configurada"
        }
    
    try:
        client = OpenAI(api_key=OPENAI_API_KEY)
        
        # Construir contexto detallado
        user_content = f"""
Datos de análisis satelital Sentinel-2:

**ESTADÍSTICAS NDVI:**
- NDVI Promedio: {payload['mean_ndvi']:.3f}
- Desviación Estándar: {payload['std_ndvi']:.3f}
- NDVI Mínimo: {payload.get('min_ndvi', 'N/A')}
- NDVI Máximo: {payload.get('max_ndvi', 'N/A')}

**DISTRIBUCIÓN (Histograma):**
{json.dumps(payload.get('histogram', {}), indent=2)}

**METADATOS:**
- Fecha de adquisición: {payload.get('date', 'N/A')}
- Cobertura nubosa: {payload.get('cloud_cover', 'N/A')}%
- Área de interés (BBox): {payload['bbox']}

**CONSULTA DEL USUARIO:**
"{payload.get('message', 'Análisis general del cultivo')}"

Por favor, proporciona un análisis detallado siguiendo el formato JSON especificado.
"""
        
        logger.info("🤖 Consultando OpenAI...")
        
        response = client.chat.completions.create(
            model="gpt-4-turbo-preview",  # Modelo correcto
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content}
            ],
            temperature=0.3,  # Más determinístico para análisis técnico
            max_tokens=800,
            response_format={"type": "json_object"}  # Forzar respuesta JSON
        )
        
        # Extraer respuesta
        content = response.choices[0].message.content
        
        # Parsear JSON
        analysis = json.loads(content)
        
        logger.info("✓ Análisis generado exitosamente")
        
        return analysis
    
    except json.JSONDecodeError as e:
        logger.error(f"❌ Error parseando respuesta JSON: {e}")
        return {
            "summary": "Error procesando respuesta de IA",
            "health_status": "desconocido",
            "recommendations": ["Reintentar análisis"],
            "confidence": "baja",
            "rationale": f"Error de parsing: {str(e)}",
            "raw_response": content if 'content' in locals() else None
        }
    
    except Exception as e:
        logger.error(f"❌ Error consultando OpenAI: {e}")
        return {
            "summary": f"Error en análisis con IA: {str(e)}",
            "health_status": "desconocido",
            "recommendations": ["Verificar configuración de OpenAI API"],
            "confidence": "baja",
            "rationale": str(e)
        }

def interpret_ndvi_value(ndvi):
    """Interpreta un valor NDVI individual"""
    if ndvi < 0:
        return "agua/nubes"
    elif ndvi < 0.2:
        return "suelo desnudo"
    elif ndvi < 0.4:
        return "vegetación escasa"
    elif ndvi < 0.6:
        return "vegetación moderada"
    elif ndvi < 0.8:
        return "vegetación saludable"
    else:
        return "vegetación muy densa"

def get_health_category(mean_ndvi):
    """Categoriza la salud del cultivo basado en NDVI promedio"""
    if mean_ndvi < 0.2:
        return "crítico"
    elif mean_ndvi < 0.35:
        return "preocupante"
    elif mean_ndvi < 0.5:
        return "moderado"
    elif mean_ndvi < 0.7:
        return "bueno"
    else:
        return "excelente"