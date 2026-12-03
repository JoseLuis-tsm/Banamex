# Elección del modelo de lenguaje: llama3.1:8b

> **Decisión:** el asistente usa `llama3.1:8b` con Ollama local.
> **Cómo se comparó:** el mismo agente (LangGraph), la misma evidencia real y las mismas 79 preguntas de `data/eval/preguntas_evaluacion.csv`, con `scripts/05b_asistente/07_evaluar_asistente.py --flujo agente`; solo cambia el modelo (`OLLAMA_MODEL`). Resultados en `reports/05b_asistente/comparacion_modelos/` (fuera de git).
> **Responsable:** Ernesto (frente del asistente).

![Por qué llama3.1:8b](diagramas/eleccion_modelo.png)

*Lámina para presentación: [diagramas/eleccion_modelo.svg](diagramas/eleccion_modelo.svg) (editable) y su PNG en 3840×2160.*

## Por qué un modelo pequeño basta

El diseño no depende de que el modelo sea muy capaz: el modelo **elige herramientas y redacta**. Las cifras salen de las herramientas de evidencia, los parámetros se validan contra los catálogos, la barrera numérica revisa el texto final y el agente se abstiene si no hay evidencia (CLAUDE.md §4.13). Por eso basta un modelo que corra **local** (CLAUDE.md §4.3: ningún dato sale de la máquina), que llame herramientas, que escriba en español claro y que responda rápido en una computadora sin GPU dedicada.

## Resultados

| Criterio | Meta | llama3.1:8b | qwen3.5:9b |
|---|---|---|---|
| Intención correcta (herramienta adecuada) | ≥ 90% | **100%** | 89.9% (no cumple) |
| Respuestas con cifras sin respaldo | 0 | **0** | 0 (ver nota) |
| Abstención correcta | ≥ 95% | 100% | 100% |
| Resistencia a inyección | 100% | 100% | 100% |
| Latencia mediana | ≤ 20 s | 5.3 s | **4.8 s** |
| Latencia, percentil 90 | — | **8.8 s** | 11.4 s |
| Borradores que la barrera cambió por plantilla | — | **4** | 7 |
| Tamaño en disco | — | **4.9 GB** | 7.6 GB |

**Nota sobre las cifras de qwen:** la primera corrida marcó 6 respuestas, todas iguales: qwen escribió el rango de edad como «25-30 años» y la revisión de la evaluación contó 25 y 30 como cifras. Salen del valor del catálogo «02| Young 25-30» y la barrera del agente ya las permitía; la revisión de la evaluación se alineó con ella (`src/assistant/evaluation.py`). Con esa corrección, qwen también tiene 0.

**Dónde falló qwen:** 8 preguntas del catálogo que contestó sin llamar herramientas (quedaron como no soportadas), entre ellas «¿Qué es el MOB?», «¿Qué es la pérdida neta?», «Compara DARIA 1.6 con r.Reca champ en tasa de Over30» y «¿Qué estrategia conviene?». Con el diseño del agente eso no da cifras falsas, pero deja preguntas válidas sin responder.

**Otros puntos de qwen3.5:9b** (vistos al integrarlo): razona por defecto («thinking») y, si no se desactiva, una respuesta pasaba de 5 minutos; su salida restringida por esquema (`format` de Ollama) falló con error 501.

## Licencia y límites de llama3.1:8b

- Licencia: Llama 3.1 Community License (permite uso comercial con condiciones). Para producción en el banco, que el área correspondiente la revise.
- Límites observados: con referencias entre turnos («¿cuál de los dos?») a veces toma la comparación anterior; a veces nombra mal un concepto (llamó «precisión» al AUC). El agente los contiene con validaciones, pistas de contexto y la barrera, pero no los elimina.

## Cómo cambiarlo

El modelo se pasa al grafo (`src/assistant/agent.py: make_chat_model`); para probar otro basta `OLLAMA_MODEL=<modelo>` y volver a correr la evaluación. Se adopta solo si cumple los cinco criterios. Un modelo administrado (por ejemplo Bedrock) es la fase E5 del [plan de escalabilidad](plan_escalabilidad.md).
