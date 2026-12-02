# Sistema de Inteligencia Crediticia para Tarjetas de Crédito

Herramienta **local** que ayuda a planear la adquisición de tarjetas de crédito. Para un perfil de clientes (estrategia de adquisición, segmento, producto, canal, rango de edad y rango de score), estima qué línea de crédito recibirá, cuánto crédito implica colocar cierto número de cuentas, qué fracción caerá en impago y qué estrategia de adquisición ha funcionado mejor. Cada cifra viene con su explicación, su nivel de confianza y, cuando no se puede estimar, con el motivo.

Proyecto del reto TC3009 con **Banamex** como socio formador. Está pensado para personal del banco sin especialización en riesgo de crédito ni en ciencia de datos: todo lo que muestra está en español y en lenguaje llano.

---

## Qué responde

| Salida | Pregunta | Cómo se obtiene |
|---|---|---|
| **S1.** Línea promedio esperada | ¿Qué límite de crédito promedio recibe una cuenta de este perfil? | Promedio ponderado por producto × rango de score |
| **S2.** Monto total esperado | ¿Cuánto crédito implica colocar N cuentas? | Cálculo exacto: cuentas planeadas × S1 |
| **S3.** Tasa de impago esperada | ¿Qué fracción de las cuentas llegará a mora de más de 30 días (Over30) en sus primeros 6 meses? | Modelo XGBoost calibrado, con la restricción de que un mejor score nunca sube la tasa |
| **S4.** Estrategia sugerida | ¿Qué estrategia de adquisición tuvo menos impago para este perfil? | Comparación de las dos estrategias que se asignaron al azar, con intervalo de confianza; solo sugiere cuando la diferencia es clara |

Además:
- **Explica cada resultado:** qué características del perfil suben o bajan la línea y la tasa, en frases.
- **Clasifica el riesgo** en Bajo, Medio, Alto o Crítico, siempre con color y con texto. Lo Crítico genera una alerta de revisión.
- **Vigila al propio modelo:** dice si sigue estimando bien con las vintages nuevas o si conviene reentrenarlo.
- **Muestra su desempeño:** una pestaña con las métricas de cada modelo (en frases para no especialistas), los modelos de respaldo y lo que usa la herramienta en la computadora: CPU, memoria, GPU, modelo de lenguaje y tiempos de respuesta.
- **Planea colocaciones:** compara escenarios de cartera (cuánto crédito y cuánto impago implica cada mezcla de perfiles).
- **Lee temprano** las vintages que aún no cumplen 6 meses, contra lo habitual a su misma edad.
- **Muestra la incertidumbre:** un rango para cada línea y cada tasa.
- **Exporta** a CSV y genera un **reporte ejecutivo** de una página, desde la interfaz o por script.
- **Responde preguntas en lenguaje natural** con un asistente local que solo redacta sobre cifras ya calculadas y que, si no tiene certeza, dice que no puede responder y por qué.

**Lo que no hace:** no aprueba ni rechaza créditos, no predice el comportamiento de un cliente individual, no afirma causas y no inventa cifras: lo que no tiene respaldo suficiente se muestra con su motivo en lugar de un valor.

---

## Resultados con la base de datos del reto

Los datos del reto son una **base sintética** de cohortes de cuentas (unos 1.09 millones de filas, vintages de enero de 2024 a septiembre de 2026). Las cifras describen esa base, no el desempeño real de la cartera. El conjunto de prueba (las vintages más recientes) se usó **una sola vez**, al final.

| Componente | Resultado en prueba |
|---|---|
| S1 · línea promedio | Error absoluto medio de 15,443 por cuenta, R² de 0.758 y sesgo de −0.9%. Un XGBoost no mejoró al promedio por producto × score (quedó 2.9% peor), así que se publicó el promedio, que además se explica de forma exacta. |
| S3 · tasa de impago | AUC de 0.6462 (el modelo de referencia, una regresión logística, logra 0.6454). La tasa observada entre la predicha es 1.012, dentro del rango aceptado de 0.95 a 1.05. La tasa observada crece con cada nivel de riesgo, y en ningún perfil un mejor score sube la tasa. |
| S4 · estrategia sugerida | En 98.9% de los perfiles con diferencia clara, los dos métodos de comparación coinciden en qué estrategia tuvo menos impago. De 223 perfiles comparados, sugiere r.Reca champ en 91, DARIA 1.6 en 1 y "sin diferencia concluyente" en 102. |
| Reglas de consistencia | Las 12 reglas se cumplen en el 100% de las 19,235 filas de prueba. |
| Explicaciones | La suma de las contribuciones reproduce la predicción con tolerancia de 0.0001, para S1 y S3. |

El detalle está en las fichas de los modelos: [S1](docs/fichas/ficha_s1.md) y [S3](docs/fichas/ficha_s3.md).

---

## Estado del proyecto

| Parte | Estado |
|---|---|
| Datos: carga, validación del contrato y exploración | ✅ |
| Modelos S1, S2 y S3, con versiones y fichas | ✅ |
| Comparación de estrategias (S4), reglas de consistencia y explicaciones | ✅ |
| Gráficas para no especialistas y exportaciones CSV | ✅ |
| Monitoreo del modelo, planeador de colocación, lectura temprana, rangos de incertidumbre y reporte ejecutivo | ✅ |
| Modelos de respaldo más interpretables | ✅ |
| Interfaz (Streamlit) y servicios locales (FastAPI) | ✅ |
| Evidencia para el asistente | ✅ |
| Asistente en lenguaje natural con RAG (Llama 3.1 8B con Ollama, local) | ✅ |
| Prueba con personas e instalación en una máquina limpia | Pendiente |

El plan completo, con los criterios de aceptación, está en [PLAN.md](PLAN.md).

---

## Instalación

**Requisitos:**
- Python 3.10 o superior con pip, y Git.
- Para el asistente: [Ollama](https://ollama.com) con los modelos `llama3.1:8b` y `nomic-embed-text`. Es un programa aparte, no un paquete de Python.

Todo corre en la máquina local: no usa servicios externos y ningún dato sale de ella. No hace falta Docker.

**Windows (PowerShell)**

```powershell
git clone https://github.com/JoseLuis-tsm/Banamex.git
cd Banamex
python -m venv .venv
# Solo la primera vez, si PowerShell no deja activar el entorno:
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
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
python -m pip install -r requirements/lock.txt
python -m pytest
```

`python -m pytest` debe terminar con todas las pruebas en verde. `requirements/lock.txt` fija las versiones exactas de todas las librerías. Las pruebas que necesitan Ollama se omiten si no está instalado.

Para levantar la API y la interfaz, sigue la [guía de instalación](docs/guia_instalacion.md); para usarla, el [manual de usuario](docs/manual_usuario.md).

---

## Datos

Los datos **no se incluyen en el repositorio**. Para reproducir los resultados hace falta el archivo del reto:

1. Copia el CSV a **`data/raw/base_cards_sintetica.csv`**, con ese nombre exacto.
2. Cada fila resume las cuentas que comparten vintage, estrategia, segmento, producto, canal, edad y score en un mes de desempeño (MOB). El significado de cada columna está en el diccionario: [`data/contracts/diccionario_variables.csv`](data/contracts/diccionario_variables.csv).
3. El primer paso valida el archivo contra ese diccionario y, si algo no cumple, dice qué falló, en qué fila y qué hacer.

Sin el CSV se pueden correr las pruebas y explorar el código, pero no regenerar los modelos ni los reportes.

---

## Reproducir los resultados

Con el entorno activado y desde la raíz del repositorio, corre los pasos en orden. Cada uno lee lo que escribió el anterior.

### Con los modelos publicados (recomendado)

Los archivos de los modelos no están en el repositorio. Además del CSV, pide al equipo `modelo.json` de S3 (y `modelo_evaluacion.json`, opcional, para la demostración del monitoreo) y cópialos a la carpeta de la versión que indica `models/s3/actual.json`. Después corre:

```bash
python scripts/run_fase.py 1                                             # datos: carga, validación y exploración
python scripts/02_modelos_prediccion/00_variables_y_particion.py         # variables de entrada y partición
python scripts/04_app_api/01_restaurar_modelos_publicados.py             # reconstruye S1 y verifica S3
python scripts/run_fase.py 3                                             # estrategias (S4), consistencia y explicaciones
python scripts/run_fase.py 4b                                            # gráficas para no especialistas y exportaciones CSV
python scripts/run_fase.py 4c                                            # monitoreo, planeador, lectura temprana, rangos y reporte
```

S1 es una tabla de promedios y se reconstruye a partir de los datos. Sin los archivos de S3, el paso de restauración intenta reconstruir el modelo con los hiperparámetros registrados, y solo lo guarda si coincide con el publicado.

### Entrenar desde cero

`python scripts/run_fase.py 2` vuelve a entrenar los modelos, incluida la búsqueda de hiperparámetros. **Puede dar un S3 distinto del publicado:** en otra máquina, pequeñas diferencias numéricas pueden cambiar el resultado de la búsqueda. Si el modelo nuevo cumple los criterios, `models/s3/actual.json` pasa a apuntar a él. Para reproducir los resultados de este documento, usa los modelos publicados.

### Modelos de reserva

Además de los publicados hay modelos de respaldo ya entrenados: para S3, un XGBoost aditivo, un scorecard y un GLM; para S1, un GLM. Se activan con un script, sin volver a entrenar:

```bash
python scripts/02_modelos_prediccion/09_activar_modelo.py                                     # ver cuáles hay y cuál está publicado
python scripts/02_modelos_prediccion/09_activar_modelo.py --salida s3 --version s3-20084df2ad  # activar una
```

Cuándo conviene usar uno, qué hay que volver a correr y qué cambia con cada uno: [docs/modelos_reserva.md](docs/modelos_reserva.md).

### Sobre los scripts

- `run_fase.py` se detiene en el primer error y dice cómo continuar (`--desde NN`).
- Cada script acepta `--help` y `--sin-graficas`. Con la semilla fija (42), repetirlo en la misma máquina da el mismo resultado.
- La búsqueda de hiperparámetros (fase 2) y los rangos de incertidumbre (fase 4c) son los pasos más lentos: tardan varios minutos.

**Qué abrir primero.** Las gráficas son archivos HTML interactivos que se abren en cualquier navegador, sin internet.

| Para ver… | Abre |
|---|---|
| El resumen para la gerencia | `reports/04c_monitoreo_y_planeacion/reporte_ejecutivo.html` |
| La ficha de un perfil (semáforo de riesgo, línea y factores que la explican) | `reports/04b_interpretabilidad/graficas/ficha_*.html` |
| Un lote completo (niveles, alertas y mapa de calor) | `reports/04b_interpretabilidad/graficas/lote.html` |
| La comparación de estrategias y cómo crece el impago mes a mes | `reports/04b_interpretabilidad/graficas/contexto.html` |
| La salud del modelo y la lectura temprana | `reports/04c_monitoreo_y_planeacion/graficas/` |
| Los resultados en CSV | `reports/04b_interpretabilidad/exportaciones/` y `reports/04c_monitoreo_y_planeacion/` |

Qué hace cada script, qué lee y qué escribe: [docs/pipeline.md](docs/pipeline.md).

---

## Cómo está organizado

```
├── README.md                  # este documento
├── PLAN.md                    # plan de trabajo, avance y criterios de aceptación
├── CLAUDE.md                  # reglas del proyecto (también, contexto del asistente de programación)
├── configs/config.json        # semilla, horizonte, particiones, rutas y umbrales
├── requirements/              # librerías: base.txt, ml.txt y lock.txt (versiones fijas)
├── data/
│   ├── raw/                   # el CSV del reto (no se incluye)
│   ├── contracts/             # diccionario de variables
│   ├── mock/                  # ejemplos simulados de evidencia para el asistente
│   ├── knowledge/  eval/      # documentos y preguntas de prueba del asistente
│   └── processed/             # tablas derivadas (se generan)
├── scripts/                   # los pasos del pipeline, numerados por fase
├── src/                       # la lógica reutilizable que importan los scripts, la app y el asistente
├── models/                    # una carpeta por versión de modelo; actual.json dice cuál está publicada
├── reports/                   # tablas y gráficas generadas (se generan)
├── docs/                      # fichas de modelos, decisiones, contratos y guías
├── api/  app/                 # servicios locales (FastAPI) e interfaz (Streamlit)
└── tests/                     # pruebas automáticas (pytest)
```

`reports/` y `data/processed/` no se incluyen: se regeneran con los scripts. Los archivos de los modelos tampoco se incluyen (ver [Reproducir los resultados](#reproducir-los-resultados)). De cada modelo sí se incluye su `metadata.json`, con las vintages, variables, hiperparámetros, métricas y la huella (SHA-256) de los datos con que se entrenó.

---

## Cómo se construyó

- **Sin fuga de información:** los conjuntos de entrenamiento, validación y prueba se separan por vintage (en el tiempo), nunca al azar por fila; nada se ajusta viendo la prueba.
- **Un modelo complejo se publica solo si supera a uno simple.** Por eso S1 es un promedio por producto × score.
- **Explicable:** S1 se descompone de forma exacta en factores; S3 se explica con SHAP; ninguna explicación se presenta como causa.
- **Reproducible y versionado:** semilla fija, una carpeta por versión de modelo con su ficha técnica, y un paso que comprueba que los modelos usados son los publicados.
- **Honesto con la incertidumbre:** confianza según cuántas cuentas parecidas hay en la historia, rangos por perfil y estados explícitos ("no evaluable", "fuera de dominio", "sin evidencia suficiente") en lugar de cifras de relleno.
- **Local:** solo librerías abiertas de Python; el modelo de lenguaje corre en la propia máquina.

Las decisiones de cada fase, con su evidencia, están en [docs/](docs/README.md). Cómo encajan las piezas, con diagramas: [docs/arquitectura.md](docs/arquitectura.md); la propuesta para llevarla a un servidor del banco: [docs/despliegue.md](docs/despliegue.md).

---

## Solución de problemas

| Problema | Qué hacer |
|---|---|
| `python --version` es menor que 3.10 | Instala Python 3.10 o más nuevo. En Windows, con varias versiones, `py -3.10 -m venv .venv`. |
| PowerShell no activa el entorno ("la ejecución de scripts está deshabilitada") | Ejecuta una vez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` y vuelve a `.venv\Scripts\Activate.ps1`. El prompt empieza con `(.venv)` cuando está activo. |
| `ModuleNotFoundError: No module named 'src'` | Corre los scripts desde la raíz del repositorio (`python scripts/...`), no desde dentro de `scripts/`. |
| `ModuleNotFoundError: No module named 'xgboost'` | El entorno no está activado o no se instaló `requirements/lock.txt`. |
| Falta el CSV de datos | Cópialo a `data/raw/base_cards_sintetica.csv` con ese nombre exacto. |
| Un script no encuentra un archivo de `data/processed/` o de `reports/` | Corre antes las fases anteriores, en orden. |
| Poca memoria al cargar el CSV | Cierra otras aplicaciones y no abras el CSV en Excel mientras corren los scripts. |

---

## Equipo

Luis (datos, modelos, explicabilidad, monitoreo y planeación) y Ernesto (interfaz, servicios, evidencia, asistente en lenguaje natural y RAG), con Banamex como socio formador. Cómo trabajamos y cómo contribuir: [docs/contribuir.md](docs/contribuir.md).
