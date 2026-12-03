# Documentación

| Documento | Qué contiene |
|---|---|
| [arquitectura.md](arquitectura.md) | Las piezas de la herramienta, qué archivos lee cada una y cómo viaja una petición, con diagramas |
| [despliegue.md](despliegue.md) | Propuesta para ponerla en un servidor interno del banco: topología, cambios previos, servidor, lanzamiento y operación |
| [pipeline.md](pipeline.md) | Cómo se construye cada resultado: scripts por fase, qué leen, qué escriben y dónde queda cada cosa |
| [fichas/ficha_s1.md](fichas/ficha_s1.md) · [fichas/ficha_s3.md](fichas/ficha_s3.md) | Fichas de los modelos publicados: qué estiman, métricas, criterio de publicación y limitaciones (se generan desde su `metadata.json`) |
| [modelos_reserva.md](modelos_reserva.md) | Qué modelos de reserva hay, cuándo usarlos y cómo activarlos |
| [datos_fase1.md](datos_fase1.md) | Hallazgos sobre la base de datos y las decisiones tomadas con su evidencia |
| [consistencia_fase3.md](consistencia_fase3.md) | Decisiones de la comparación de estrategias (S4) y de las reglas de consistencia |
| [contratos/evidencia.md](contratos/evidencia.md) · [contratos/chat.md](contratos/chat.md) | Formatos acordados entre el motor de datos y el asistente: el paquete de evidencia y el servicio de chat |
| [guia_instalacion.md](guia_instalacion.md) · [manual_usuario.md](manual_usuario.md) | Cómo instalar y levantar la API y la interfaz, y cómo usarla |
| [revision_seguridad.md](revision_seguridad.md) · [prueba_usabilidad.md](prueba_usabilidad.md) | Revisión de seguridad y protocolo de la prueba con personas |
| [plan_escalabilidad.md](plan_escalabilidad.md) | Plan (no implementado) para escalar: historial de conversaciones, contenedores, varias copias de la API y cambio del modelo de lenguaje por un servicio administrado |
| [eleccion_modelo.md](eleccion_modelo.md) | Por qué el asistente usa llama3.1:8b: comparación medida contra qwen3.5:9b con las 79 preguntas de evaluación |
| [contribuir.md](contribuir.md) | Cómo trabaja el equipo: reparto, flujo de git y convenciones |
| [Propuesta_Tecnica.pdf](Propuesta_Tecnica.pdf) | La propuesta técnica original del reto |

El plan de trabajo, con lo hecho, lo que falta y los criterios de aceptación, está en [PLAN.md](../PLAN.md).
