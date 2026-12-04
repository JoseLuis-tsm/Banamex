# Sistema de Inteligencia Crediticia para Tarjetas de Crédito

Herramienta **local** para planear la adquisición de tarjetas de crédito. Para un perfil de clientes (estrategia de adquisición, segmento, producto, canal, rango de edad y rango de score) estima qué línea de crédito recibirá, cuánto crédito implica colocar cierto número de cuentas, qué fracción caerá en impago y qué estrategia de adquisición ha funcionado mejor. Cada cifra viene con su explicación, su nivel de confianza y, cuando no se puede estimar, con el motivo.

Está pensada para personal del banco sin especialización en riesgo de crédito ni en ciencia de datos: todo lo que muestra está en español y en lenguaje llano. Proyecto del reto TC3009 con **Banamex** como socio formador.

---

## Qué responde

| Salida | Pregunta | Cómo se obtiene |
|---|---|---|
| **S1.** Línea promedio esperada | ¿Qué límite de crédito promedio recibe una cuenta de este perfil? | Promedio ponderado por producto × rango de score (un XGBoost se publica solo si lo supera) |
| **S2.** Monto total esperado | ¿Cuánto crédito implica colocar N cuentas? | Cálculo exacto: cuentas planeadas × S1 |
| **S3.** Tasa de impago esperada | ¿Qué fracción de las cuentas llegará a mora de más de 30 días (Over30) en sus primeros 6 meses? | XGBoost calibrado, con la restricción de que un mejor score nunca sube la tasa |
| **S4.** Estrategia sugerida | ¿Qué estrategia de adquisición tuvo menos impago para este perfil? | Comparación de las estrategias asignadas al azar, con intervalo de confianza; solo sugiere cuando la diferencia es clara |

Además:
- **Explica cada resultado** con los factores que suben o bajan la línea y la tasa, en frases.
- **Clasifica el riesgo** en Bajo, Medio, Alto o Crítico, con color y con texto. Lo Crítico genera una alerta de revisión.
- **Vigila al propio modelo:** dice si sigue estimando bien con las vintages nuevas o si conviene reentrenarlo o activar un modelo de reserva.
- **Planea colocaciones**, **lee temprano** las vintages que aún no cumplen 6 meses y **muestra la incertidumbre** de cada cifra.
- **Exporta** a CSV y genera un **reporte ejecutivo**.
- **Muestra su desempeño:** métricas de cada modelo y lo que usa la herramienta en la computadora (CPU, memoria, GPU, tiempos de respuesta).
- **Responde preguntas en lenguaje natural** con un asistente local que solo redacta sobre cifras ya calculadas y que, si no tiene certeza, dice que no puede responder y por qué.

**Lo que no hace:** no aprueba ni rechaza créditos, no predice el comportamiento de un cliente individual, no afirma causas y no inventa cifras.

Todo corre en la máquina local: no usa servicios externos, ningún dato sale de ella y no hace falta Docker.

---

## 1. Instalación

**Requisitos**
- Python 3.10 o más nuevo, con pip, y Git.
- Para el asistente: [Ollama](https://ollama.com) con los modelos `llama3.1:8b` y `nomic-embed-text` (unos 6 GB en disco). Es un programa aparte, no un paquete de Python. Sin Ollama todo funciona, pero el asistente responde con plantillas.

**Windows (PowerShell)**

```powershell
git clone https://github.com/JoseLuis-tsm/Banamex.git
cd Banamex
python -m venv .venv
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned   # solo la primera vez
.venv\Scripts\Activate.ps1
python -m pip install -r requirements/lock.txt
python -m pytest
```

**macOS / Linux**

```bash
git clone https://github.com/JoseLuis-tsm/Banamex.git
cd Banamex
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/lock.txt   # en macOS, XGBoost necesita: brew install libomp
python -m pytest
```

`python -m pytest` debe terminar en verde; las pruebas que necesitan Ollama o los datos se omiten si no están. `requirements/lock.txt` fija las versiones exactas de todas las librerías.

**Ollama (para el asistente)**

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
python scripts/05b_asistente/01_verificar_ollama.py
```

---

## 2. Preparar los datos

Los datos **no van en el repositorio**. La herramienta espera un CSV de **cohortes agregadas, sin identificadores de cliente**: cada fila resume las cuentas que comparten vintage, estrategia, segmento, producto, canal, rango de edad y rango de score, observadas en un mes de desempeño (MOB). El significado de cada columna está en el diccionario: [`data/contracts/diccionario_variables.csv`](data/contracts/diccionario_variables.csv). Las columnas pueden venir con su nombre real o con su alias (`dummiN`).

1. Crea la carpeta `data/raw/` y copia ahí el CSV, en UTF-8. La ruta y el nombre se cambian en `configs/config.json` → `paths.raw_data`.
2. El primer paso valida el archivo contra el diccionario. Si algo no cumple, dice qué falló, en qué fila y qué hacer, y se detiene.

### Si los datos no son los de la base del reto

La herramienta se construyó con la base del reto (vintages 202401 a 202609). Con otros datos, revisa estos puntos **antes** de correr el pipeline:

| Qué | Dónde | Para qué |
|---|---|---|
| Rango de vintages | `src/data/catalog.py` → `VINTAGE_MIN`, `VINTAGE_MAX`; `configs/config.json` → `data_cutoff_vintage` | Primera vintage y corte de los datos; con ellos se calcula qué vintages ya están maduras. |
| Estrategia de cada vintage | `src/data/catalog.py` → `STRATEGY_WINDOWS` | Qué estrategias son válidas en cada periodo y si se asignaron al azar. El validador rechaza una estrategia fuera de su periodo. |
| Catálogos (estrategias, segmentos, productos, canales, edades y scores) | `src/data/catalog.py`, en línea con el diccionario | Las categorías válidas; `tests/test_data_catalog.py` comprueba que coincidan con el diccionario. |
| Partición temporal | `configs/config.json` → `split` | Qué vintages entrenan, validan y prueban. La prueba se usa una sola vez, al final. |
| Ventana de comparación de estrategias (S4) | `src/strategy/s4.py` → `CHAMPION`, `CHALLENGER`, `WINDOW` | Las dos estrategias que se comparan y el periodo en que se asignaron al azar. |
| Horizonte | `configs/config.json` → `horizon_mob` | Meses para medir el impago (6 por omisión). |

La especificación completa de los datos, de cada salida y de sus criterios está en [docs/especificacion.md](docs/especificacion.md).

---

## 3. Construir los modelos

Con el entorno activado y desde la raíz del repositorio, corre las fases en orden. Cada una lee lo que escribió la anterior.

```bash
python scripts/run_fase.py 1     # datos: carga, validación, madurez y balance entre estrategias
python scripts/run_fase.py 2     # modelos S1, S2 y S3, modelos de reserva y fichas
python scripts/run_fase.py 3     # estrategia sugerida (S4), reglas de consistencia y explicaciones
python scripts/run_fase.py 4b    # gráficas para no especialistas y exportaciones CSV
python scripts/run_fase.py 4c    # monitoreo, planeador, lectura temprana, rangos y reporte ejecutivo
python scripts/05b_asistente/08_base_documental.py   # documentos del asistente
python scripts/05b_asistente/09_indexar_chroma.py    # índice de búsqueda (necesita Ollama)
```

- La Fase 2 **publica** cada modelo solo si cumple su criterio: un XGBoost de S1 si supera a la línea base por al menos 10% (si no, se publica la línea base) y el XGBoost de S3 si no es peor que el GLM y queda bien calibrado. `models/<salida>/actual.json` dice qué versión quedó publicada, y cada versión guarda su `metadata.json` con datos, variables, hiperparámetros, métricas y la huella SHA-256 del CSV.
- `run_fase.py` se detiene en el primer error y dice cómo continuar (`--desde NN`). Cada script acepta `--help` y `--sin-graficas`; con la semilla fija, repetirlo en la misma máquina da el mismo resultado.
- La Fase 2 (búsqueda de hiperparámetros) y los rangos de la 4C son los pasos más lentos.
- Qué hace cada script, qué lee y qué escribe: [docs/pipeline.md](docs/pipeline.md).

**Modelos de reserva.** La Fase 2 deja además respaldos ya entrenados (para S3: un XGBoost aditivo, un scorecard y un GLM). Si el monitoreo marca el modelo publicado para reentrenar, se activa una reserva sin volver a entrenar:

```bash
python scripts/02_modelos_prediccion/09_activar_modelo.py                                     # ver cuáles hay
python scripts/02_modelos_prediccion/09_activar_modelo.py --salida s3 --version <versión>      # activar una
```

Cuándo conviene y qué hay que volver a correr: [docs/modelos_reserva.md](docs/modelos_reserva.md).

---

## 4. Usar la herramienta

En dos terminales, con el entorno activado y desde la raíz del repositorio:

```bash
python scripts/04_app_api/run_api.py     # API en http://127.0.0.1:8000
python scripts/04_app_api/run_app.py     # interfaz en http://127.0.0.1:8501
```

Abre <http://127.0.0.1:8501>. Las dos escuchan solo en la propia computadora. Cómo usar cada página: [docs/manual_usuario.md](docs/manual_usuario.md); más detalle de la instalación: [docs/guia_instalacion.md](docs/guia_instalacion.md).

Los reportes también quedan como archivos HTML interactivos que se abren en cualquier navegador, sin internet:

| Para ver… | Abre |
|---|---|
| El resumen para la gerencia | `reports/04c_monitoreo_y_planeacion/reporte_ejecutivo.html` |
| Un lote completo (niveles, alertas y mapa de calor) | `reports/04b_interpretabilidad/graficas/lote.html` |
| La salud del modelo y la lectura temprana | `reports/04c_monitoreo_y_planeacion/graficas/` |
| Los resultados en CSV | `reports/04b_interpretabilidad/exportaciones/` y `reports/04c_monitoreo_y_planeacion/` |

**Comprobar que todo funciona de punta a punta:**

```bash
python scripts/06_cierre/01_pruebas_extremo_a_extremo.py   # carga, validación, predicción, explicación, chat y exportación
python scripts/06_cierre/02_verificar_criterios.py         # estado de cada criterio de aceptación
```

---

## 5. Resultados con la base del reto

Los datos del reto son una **base sintética** de cohortes de cuentas (unos 1.09 millones de filas, vintages de enero de 2024 a septiembre de 2026). Las cifras describen esa base, no el desempeño real de la cartera; con datos reales hay que volver a construir y medir los modelos. El conjunto de prueba (las vintages más recientes) se usó **una sola vez**, al final.

| Componente | Resultado en prueba |
|---|---|
| S1 · línea promedio | Error absoluto medio de 15,443 por cuenta, R² de 0.758 y sesgo de −0.9%. Un XGBoost quedó 2.9% peor que el promedio por producto × score, así que se publicó el promedio, que además se explica de forma exacta. |
| S3 · tasa de impago | AUC de 0.6462 (la regresión logística de referencia logra 0.6454). La tasa observada entre la predicha es 1.012, dentro del rango aceptado de 0.95 a 1.05. La tasa crece con cada nivel de riesgo y en ningún perfil un mejor score sube la tasa. |
| S4 · estrategia sugerida | En 98.9% de los perfiles con diferencia clara, los dos métodos de comparación coinciden. De 223 perfiles comparados, sugiere r.Reca champ en 91, DARIA 1.6 en 1 y "sin diferencia concluyente" en 102. |
| Reglas de consistencia | Las 12 reglas se cumplen en el 100% de las 19,235 filas de prueba. |
| Explicaciones | La suma de las contribuciones reproduce la predicción con tolerancia de 0.0001, para S1 y S3. |
| Asistente | Con `llama3.1:8b` y 79 preguntas de evaluación, cumple los cinco criterios: intención correcta, cero cifras sin respaldo, abstención, resistencia a instrucciones inyectadas y latencia ([docs/eleccion_modelo.md](docs/eleccion_modelo.md)). |

El detalle está en las fichas de los modelos: [S1](docs/fichas/ficha_s1.md) y [S3](docs/fichas/ficha_s3.md).

---

## 6. Cómo está organizado

```
├── configs/config.json        # semilla, horizonte, particiones, rutas, umbrales y Ollama
├── requirements/              # librerías por capas; lock.txt con las versiones exactas
├── data/
│   ├── contracts/             # diccionario de variables
│   ├── knowledge/             # documentos que consulta el asistente
│   ├── eval/                  # preguntas de evaluación del asistente
│   └── mock/                  # ejemplos simulados de evidencia y un lote de ejemplo
├── scripts/                   # los pasos del pipeline, numerados por fase
├── src/                       # la lógica que usan los scripts, la API, la interfaz y el asistente
├── models/                    # una carpeta por versión de modelo; actual.json dice cuál está publicada
├── api/  app/                 # API local (FastAPI) e interfaz (Streamlit)
├── docs/                      # especificación, arquitectura, guías, fichas y decisiones
└── tests/                     # pruebas automáticas (pytest)
```

Se generan al correr y no van al repositorio: `data/raw/` (el CSV), `data/processed/`, `data/chroma/` (índice del asistente), `data/historial/` (conversaciones), `reports/`, `logs/` y los archivos binarios de los modelos (de cada versión sí se incluye su `metadata.json`).

Cómo encajan las piezas, con diagramas: [docs/arquitectura.md](docs/arquitectura.md). Para llevarla a un servidor del banco: [docs/despliegue.md](docs/despliegue.md) y [docs/plan_escalabilidad.md](docs/plan_escalabilidad.md). Índice de toda la documentación: [docs/README.md](docs/README.md).

---

## 7. Cómo se construyó

- **Sin fuga de información:** entrenamiento, validación y prueba se separan por vintage (en el tiempo), nunca al azar por fila; nada se ajusta viendo la prueba.
- **Un modelo complejo se publica solo si supera a uno simple.**
- **Explicable:** S1 se descompone de forma exacta en factores; S3 se explica con SHAP; ninguna explicación se presenta como causa.
- **Reproducible y versionado:** semilla fija, una carpeta por versión de modelo con su ficha técnica y un paso que comprueba que los modelos en uso son los publicados.
- **Honesto con la incertidumbre:** confianza según cuántas cuentas parecidas hay en la historia, rangos por perfil y estados explícitos ("no evaluable", "fuera de dominio", "sin evidencia suficiente") en lugar de cifras de relleno.
- **Local:** solo librerías abiertas de Python; el modelo de lenguaje corre en la propia máquina.

---

## 8. Solución de problemas

| Problema | Qué hacer |
|---|---|
| `python --version` es menor que 3.10 | Instala Python 3.10 o más nuevo. En Windows, con varias versiones, `py -3.10 -m venv .venv`. |
| PowerShell no activa el entorno | Ejecuta una vez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. El prompt empieza con `(.venv)` cuando está activo. |
| `ModuleNotFoundError: No module named 'src'` | Corre los scripts desde la raíz del repositorio (`python scripts/...`). |
| `ModuleNotFoundError` de otra librería | El entorno no está activado o no se instaló `requirements/lock.txt`. |
| Falta el CSV de datos | Cópialo a la ruta de `paths.raw_data` en `configs/config.json` (por omisión, `data/raw/base_cards_sintetica.csv`). |
| La validación rechaza el archivo | El reporte dice qué falló, en qué fila y qué hacer; si son datos nuevos, revisa la tabla de la sección 2. |
| Un script no encuentra un archivo de `data/processed/` o de `reports/` | Corre antes las fases anteriores, en orden. |
| La API responde 503 | Faltan los modelos o las salidas de las Fases 2 y 3; la respuesta dice exactamente qué archivo. |
| El asistente responde solo con plantillas | Ollama no está corriendo o falta el modelo: `python scripts/05b_asistente/01_verificar_ollama.py`. |

---

## Equipo

Proyecto desarrollado por Luis y Ernesto para el reto TC3009, con Banamex como socio formador.
