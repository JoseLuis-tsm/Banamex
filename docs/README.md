# Documentación

Para instalar la herramienta y correrla con datos propios, empieza por el [README](../README.md).

**Entender la herramienta**

| Documento | Qué contiene |
|---|---|
| [especificacion.md](especificacion.md) | Qué hace, reglas técnicas, contrato de los datos, definición y criterios de cada salida, decisiones de diseño y glosario |
| [arquitectura.md](arquitectura.md) | Las piezas de la herramienta, qué archivos lee cada una y cómo viaja una petición, con diagramas |
| [pipeline.md](pipeline.md) | Los scripts de cada fase: qué leen, qué escriben y dónde queda cada cosa |

**Instalar, usar y operar**

| Documento | Qué contiene |
|---|---|
| [guia_instalacion.md](guia_instalacion.md) | Instalar el entorno y Ollama, y levantar la API y la interfaz |
| [manual_usuario.md](manual_usuario.md) | Cómo usar la interfaz, página por página |
| [modelos_reserva.md](modelos_reserva.md) | Qué modelos de reserva hay, cuándo usarlos y cómo activarlos |
| [revision_seguridad.md](revision_seguridad.md) | Controles de seguridad y privacidad, y cómo se comprueba cada uno |

**Modelos y decisiones**

| Documento | Qué contiene |
|---|---|
| [fichas/ficha_s1.md](fichas/ficha_s1.md) · [fichas/ficha_s3.md](fichas/ficha_s3.md) | Fichas de los modelos publicados: qué estiman, métricas, criterio de publicación y limitaciones (se generan desde su `metadata.json`) |
| [datos_fase1.md](datos_fase1.md) | Hallazgos sobre la base de datos y las decisiones tomadas, con su evidencia |
| [consistencia_fase3.md](consistencia_fase3.md) | Decisiones de la comparación de estrategias (S4) y de las reglas de consistencia |
| [eleccion_modelo.md](eleccion_modelo.md) | Por qué el asistente usa llama3.1:8b: comparación medida contra qwen3.5:9b |
| [contratos/evidencia.md](contratos/evidencia.md) · [contratos/chat.md](contratos/chat.md) | Formatos entre el motor de datos y el asistente: el paquete de evidencia y el servicio de chat |

**Hacia producción**

| Documento | Qué contiene |
|---|---|
| [despliegue.md](despliegue.md) | Propuesta para ponerla en un servidor interno del banco: topología, cambios previos, servidor, lanzamiento y operación |
| [plan_escalabilidad.md](plan_escalabilidad.md) | Plan para escalar: contenedores, varias copias de la API y modelo de lenguaje intercambiable |

[Propuesta_Tecnica.pdf](Propuesta_Tecnica.pdf) es la propuesta técnica original del proyecto.
