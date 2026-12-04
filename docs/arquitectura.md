# Arquitectura

Cómo está armada la herramienta hoy: qué piezas tiene, qué hace cada una, qué archivos lee y cómo viaja una petición. La propuesta para ponerla en un servidor del banco está en [despliegue.md](despliegue.md).

La idea central: **todo el aprendizaje ocurre fuera de línea y una sola vez**. La interfaz solo hace inferencia sobre modelos y tablas ya calculados, y el asistente solo redacta sobre cifras que calculó una función determinista.

---

## 1. Vista general

```mermaid
flowchart LR
    U(["Persona del banco<br/>(navegador)"])

    subgraph MAQ["Una computadora — todo en 127.0.0.1"]
        direction LR
        APP["Interfaz<br/>Streamlit · puerto 8501<br/>app/"]
        API["API de inferencia<br/>FastAPI · puerto 8000<br/>api/"]
        OLL["Modelo de lenguaje<br/>Ollama · puerto 11434<br/>llama3.1:8b y nomic-embed-text"]

        subgraph SRC["Lógica en src/ (la importa la API)"]
            direction TB
            SERV["serving/<br/>inferencia por perfil y lote"]
            CONS["consistency/<br/>dominio, confianza, niveles, alertas"]
            EVI["evidence/<br/>paquetes C1–C8"]
            ASIS["assistant/ y rag/<br/>agente LangGraph con herramientas C1–C8,<br/>barrera numérica; flujo fijo de respaldo"]
            MON["monitoring/<br/>salud, desempeño, recursos, uso"]
            VIZ["viz/ y export/<br/>gráficas Plotly y CSV"]
        end

        subgraph ART["Artefactos (se generan fuera de línea)"]
            direction TB
            MOD[("models/<br/>versiones y actual.json")]
            PROC[("data/processed/<br/>cohortes, SHAP")]
            REP[("reports/<br/>S4, monitoreo, métricas")]
            CHR[("data/chroma/<br/>índice del RAG")]
        end
        LOG[("logs/uso_api.csv<br/>registro de uso")]
        HIST[("data/historial/<br/>conversaciones y memoria<br/>del agente (SQLite)")]
    end

    U -- "HTTP" --> APP
    APP -- "HTTP (httpx)" --> API
    API --> SERV & EVI & MON & VIZ
    SERV --> CONS
    API -- "chat" --> ASIS
    ASIS --> EVI
    ASIS -- "decidir herramientas y redactar" --> OLL
    ASIS -- "memoria por conversación" --> HIST
    API -- "historial" --> HIST
    ASIS -- "C7: buscar definiciones" --> CHR
    SERV --> MOD & PROC & REP
    EVI --> PROC & REP & MOD
    MON --> MOD & REP
    API -- "cada petición" --> LOG
```

| Pieza | Qué hace | Dónde | Tecnología |
|---|---|---|---|
| Interfaz | Páginas para personas sin formación técnica: evaluar un perfil o un lote, reporte, estrategias, asistente, monitoreo, desempeño y ayuda. No tiene lógica de modelos: todo lo pide a la API. | `app/` | Streamlit |
| API de inferencia | Valida archivos, predice, explica, compara estrategias, arma gráficas, reportes y exportaciones, responde el chat y mide su propio uso. | `api/` | FastAPI (con uvicorn) |
| Inferencia | Carga los modelos publicados y las tablas de las Fases 1–3; aplica las reglas de consistencia. | `src/serving/`, `src/consistency/` | pandas, XGBoost, scikit-learn |
| Evidencia | Funciones deterministas que devuelven las cifras de cada consulta del asistente (C1–C8). | `src/evidence/` | pandas |
| Asistente | Un agente conversacional: el modelo decide qué herramientas de evidencia (C1–C8) llamar, recuerda la conversación y redacta; una barrera revisa que cada cifra del texto venga de una herramienta. Si Ollama no responde, usa el flujo fijo (clasificador por reglas y plantillas). | `src/assistant/` (`agent.py`, `chat.py`), `src/rag/` | LangGraph, Ollama, Chroma |
| Historial | Las conversaciones que la interfaz lista y reabre, y la memoria del agente. Guarda el `lote_id`, nunca las filas del lote. | `src/history/`, `data/historial/` | SQLAlchemy y SQLite |
| Modelo de lenguaje | Decide qué herramientas usar, redacta, resume las conversaciones largas y genera embeddings para el RAG. Si no responde, el asistente usa reglas y plantillas. | Programa aparte | Ollama con Llama 3.1 8B |
| Monitoreo y desempeño | Salud del modelo con las vintages nuevas, métricas de los modelos, recursos de la máquina y registro de uso. | `src/monitoring/` | pandas, psutil, nvidia-smi |

**Por qué la interfaz no calcula nada:** así hay un solo lugar donde viven los modelos y las reglas (la API), y la interfaz, el asistente y los scripts dan las mismas cifras.

**Por qué todo escucha en 127.0.0.1:** los lanzadores (`scripts/04_app_api/run_api.py` y `run_app.py`) rechazan cualquier otra dirección. La API no tiene autenticación porque no sale de la máquina (ver [revision_seguridad.md](revision_seguridad.md)).

---

## 2. Fuera de línea: el pipeline que produce los artefactos

Los scripts de `scripts/` se corren en orden, una sola vez, y dejan en disco todo lo que la API necesita. Ninguno se corre desde la interfaz.

```mermaid
flowchart TB
    RAW[("data/raw/<br/>base_cards_sintetica.csv")]
    F1["Fase 1 · datos<br/>carga, validación, madurez"]
    F2["Fase 2 · modelos<br/>S1, S2, S3, reservas y fichas"]
    F3["Fase 3 · estrategia y explicabilidad<br/>S4, reglas, SHAP"]
    F4B["Fase 4B · interpretabilidad<br/>gráficas y exportaciones"]
    F4C["Fase 4C · monitoreo y planeación<br/>salud, lectura temprana, rangos, reporte"]
    F5["Fase 5 · evidencia y RAG<br/>base documental e índice"]

    RAW --> F1 --> F2 --> F3 --> F4B --> F4C
    F3 --> F5

    F1 -. escribe .-> P1[("data/processed/")]
    F2 -. escribe .-> P2[("models/<br/>+ docs/fichas/")]
    F3 -. escribe .-> P3[("reports/ y data/processed/")]
    F4C -. escribe .-> P4[("reports/04c_…")]
    F5 -. escribe .-> P5[("data/chroma/")]
```

Qué necesita la API para arrancar en modo real (`src/serving/engine.py`, `list_missing_inputs`):

| Artefacto | Lo genera | Tamaño medido en la máquina de desarrollo |
|---|---|---|
| `models/s1/` y `models/s3/` (modelo publicado y su `metadata.json`) | Fase 2 | 4 MB con todas las versiones |
| `data/processed/` (`s1_modelado.csv`, `s3_modelado.csv`, `shap_s3.csv`, `base_estandar.csv`, …) | Fases 1–3 | 264 MB |
| `reports/03_estrategia_y_explicabilidad/` (S4, SHAP global) | Fase 3 | 288 MB todo `reports/` |
| `reports/04c_monitoreo_y_planeacion/` (opcional: sin él, las páginas de monitoreo dicen qué falta) | Fase 4C | (incluido arriba) |
| `data/chroma/` (opcional: sin él, C7 se abstiene) | Fase 5B | — |

Los binarios de los modelos, `data/processed/` y `reports/` no van a git: se regeneran con los scripts o se copian de la máquina donde se entrenaron.

En ejecución la herramienta escribe solo dos cosas, ambas fuera de git: el historial de conversaciones y la memoria del agente (`data/historial/`, se crean solos al arrancar) y el registro de uso (`logs/uso_api.csv`).

---

## 3. Cómo viaja una petición

### Evaluar un lote

```mermaid
sequenceDiagram
    actor P as Persona
    participant A as Interfaz
    participant API as API
    participant S as serving + consistency
    P->>A: sube un CSV de perfiles
    A->>API: POST /predecir/csv
    API->>API: valida (UTF-8, ≤ 50 MB, columnas y catálogos)
    alt archivo con fallas bloqueantes
        API-->>A: qué falló, en qué fila y qué hacer
    else archivo válido
        API->>S: predecir los perfiles
        S->>S: S1, S2, S3 y S4 + reglas (dominio, confianza, nivel, alerta)
        S-->>API: resultados con estado y motivo por fila
        API-->>A: resultados + id del lote (en memoria, no en disco)
        A->>API: gráficas, exportaciones, planeador, reporte (por id)
    end
```

### Preguntar al asistente

![Herramientas del asistente](diagramas/herramientas_agente.png)

*Versión editable: [diagramas/herramientas_agente.svg](diagramas/herramientas_agente.svg).*

El asistente es un agente de LangGraph (`src/assistant/agent.py`): en cada turno el modelo decide si contesta directo (un saludo, qué puede hacer) o si llama una o varias herramientas de evidencia, hasta `asistente.max_pasos` veces. Cada herramienta valida sus parámetros contra los catálogos y devuelve un paquete de evidencia.

```mermaid
sequenceDiagram
    actor P as Persona
    participant API as API /chat
    participant G as Agente (LangGraph)
    participant L as Llama 3.1 (Ollama)
    participant H as Herramientas C1–C8
    participant B as Barrera numérica
    participant M as Historial y memoria (SQLite)
    P->>API: pregunta en español (y conversación abierta)
    API->>API: filtro de inyección de instrucciones
    API->>G: pregunta, perfil y lote de la sesión
    M-->>G: memoria de la conversación (lo antiguo, resumido)
    loop hasta max_pasos
        G->>L: conversación + herramientas disponibles
        L-->>G: llamar herramientas o responder
        G->>H: parámetros, validados contra los catálogos
        H-->>G: paquetes de evidencia
    end
    alt todas las herramientas se abstuvieron
        G-->>API: me abstengo y digo por qué
    else hay evidencia
        L-->>B: texto redactado
        B->>B: ¿cada cifra viene de una herramienta o de la pregunta? ¿lenguaje causal?
        B-->>API: el texto, o la respuesta de plantilla con los datos verificados
    end
    API->>M: guarda el turno (lote_id, nunca las filas del lote)
    API-->>P: respuesta, de dónde sale y gráfica si se pidió
    Note over API,G: Si Ollama no responde, contesta el flujo fijo: clasificador por reglas, una consulta y plantilla.
```

---

## 4. Modelos publicados y de reserva

Cada modelo vive en `models/<salida>/<versión>/` con su `metadata.json` (vintages, variables, hiperparámetros, métricas, huella SHA-256 de los datos, umbrales de riesgo y versiones de librerías). `models/<salida>/actual.json` dice cuál está publicada; la API carga esa al arrancar.

Además de las publicadas hay **reservas** ya entrenadas que se activan sin volver a entrenar (`scripts/02_modelos_prediccion/09_activar_modelo.py`). Cuáles hay, cuándo usarlas y qué cambia con cada una: [modelos_reserva.md](modelos_reserva.md).

---

## 5. Cómo se mide la herramienta en funcionamiento

| Qué | Dónde se ve | De dónde sale |
|---|---|---|
| ¿Sigue estimando bien el modelo con las vintages nuevas? | Pestaña **Monitoreo** | `reports/04c_monitoreo_y_planeacion/salud_modelo.csv` (Fase 4C) |
| ¿Qué tan buenos son los modelos y qué reservas hay? | Pestaña **Desempeño › Modelos**; asistente, consulta C8 | `metadata.json` de cada versión y `reports/` |
| CPU, RAM, disco, GPU y modelo de lenguaje | Pestaña **Desempeño › Sistema y uso**; asistente, C8 | psutil, `nvidia-smi` y la API local de Ollama, al momento |
| Tiempos de respuesta, errores y uso por hora | Pestaña **Desempeño › Sistema y uso** | `logs/uso_api.csv`: una fila por petición, sin contenido |

Si el monitoreo marca el modelo para reentrenar, el asistente se abstiene en lo que depende de S3 y la interfaz lo avisa.

---

## 6. Decisiones de arquitectura

| Decisión | Por qué |
|---|---|
| Entrenamiento fuera de línea; la interfaz solo infiere | Los modelos se validan una vez con prueba temporal; nadie puede reentrenar sin querer desde la interfaz. |
| La lógica vive en `src/` y la importan scripts, API y asistente | Un solo cálculo para cada cifra, sin copias que se desalineen. |
| El asistente es un agente, pero las cifras solo salen de sus herramientas de evidencia y una barrera revisa cada una | El modelo de lenguaje no puede inventar números: lo que no está en el paquete no se publica. |
| Todo local, sin servicios externos | Ningún dato sale de la máquina; el modelo de lenguaje corre con Ollama. |
| CSV, JSON y HTML, sin bases de datos | Sin dependencias extra; los artefactos se pueden revisar con cualquier editor. |
| Docker opcional | Todo corre con `python -m venv` y `pip install -r requirements/lock.txt`. |
