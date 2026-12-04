# Especificación

Qué hace la herramienta, las reglas técnicas que sigue el código, el contrato de los datos, cómo se define y se evalúa cada salida, las decisiones de diseño con su motivo y el glosario. Los comentarios del código citan las secciones de este documento (por ejemplo, §2.12). Cómo instalarla y correrla: [README](../README.md).

---

## 1. Qué hace la herramienta

Una plataforma **local** que, para un perfil de adquisición de tarjetas de crédito, estima cuatro salidas:

| Salida | Pregunta | Tipo |
|---|---|---|
| S1. Línea promedio esperada | ¿Qué límite promedio recibe una cuenta de este perfil? | Regresión. **Publicada: línea base simple** (producto × score), porque el XGBoost no cumplió el criterio |
| S2. Monto total esperado | ¿Cuánto crédito implica colocar N cuentas? | Cálculo: cuentas planeadas × S1 (no se predice) |
| S3. Tasa de impago esperada | ¿Qué fracción de cuentas estará en Over30 a 6 meses? | Tasa calibrada (XGBoost, publicado) |
| S4. Estrategia sugerida | ¿Qué estrategia rinde mejor para este perfil? | Comparación de escenarios con intervalo |

Cada resultado se explica (SHAP en S3; descomposición exacta por factores en S1) y se consulta en lenguaje natural con un asistente (RAG + Ollama) que **solo redacta sobre cifras ya calculadas** y que, si no tiene certeza total de lo que va a decir, **dice que no puede dar una respuesta adecuada y por qué** (§2.12).

Los modelos se entrenan **una sola vez, fuera de línea**, con las vintages disponibles (en la base del reto, 202401 a 202609). La interfaz solo hace inferencia.

**Lo que NO hace:** no aprueba ni rechaza créditos (un riesgo crítico solo genera una alerta de revisión), no predice por cliente individual, no entrena modelos desde la interfaz, no afirma causalidad y no adivina: si una cifra o una respuesta no tiene respaldo suficiente, lo dice en vez de darla.

**Usuario final:** personal del banco sin especialización en riesgo de crédito ni ciencia de datos. Todo lo que vea debe ser claro y en español. Los analistas de riesgo y la gerencia usan una vista avanzada y una ejecutiva de la misma herramienta.

---

## 2. Reglas técnicas

1. **Python 3.10 con pip, archivos en UTF-8.** Abre y guarda siempre con `encoding="utf-8"`. **La regla es absoluta, sin excepciones** (tampoco `utf-8-sig` para Excel): la herramienta puede usarse con datos en otro idioma o por otras personas, y si un acento se ve mal, quien lee español sabe interpretarlo. No uses nada que exija 3.11 o superior (por ejemplo `tomllib` o `typing.Self`). Se puede desarrollar en una versión más nueva, pero el código debe seguir siendo compatible con 3.10.
2. **Librerías por capas** en `requirements/`:
   - `base.txt`: pandas, numpy, scikit-learn, plotly (+ herramientas mínimas de desarrollo: pytest).
   - `ml.txt`: lo anterior + xgboost, shap, optuna.
   - `app.txt`: streamlit, fastapi, pydantic, uvicorn, httpx, psutil (recursos de la máquina para la pestaña de desempeño) y SQLAlchemy (historial de conversaciones).
   - `assistant.txt`: chromadb, ollama, langgraph, langchain-ollama y langgraph-checkpoint-sqlite (el paquete `ollama` es solo el cliente; **Ollama es un programa aparte** que se instala en la máquina).
   - `lock.txt` fija las versiones de todas las capas y es lo que se instala normalmente. Una librería nueva se agrega a su capa y a `lock.txt`.
   - **Pandera no se usa.** Las validaciones se escriben con pandas puro.
   - **matplotlib no se usa.** Todas las gráficas son con Plotly, incluidas las de SHAP (se construyen con los valores SHAP). Plotly es interactivo y funciona dentro de Streamlit; matplotlib solo hace imágenes estáticas.
3. **Todo local.** Sin APIs ni servicios externos de terceros, y ningún dato sale de la máquina. El modelo de lenguaje es Llama 3.1 8B con Ollama local. (La API interna con FastAPI corre en localhost.)
4. **Docker es una posibilidad, no un supuesto.** Nada puede depender de Docker: todo debe correr con `python -m venv` + `pip install -r requirements/...`.
5. **Todo es código en scripts de Python (`.py`), no notebooks.** El repo no tiene archivos `.ipynb`. Cada paso es un script que se corre **completo** desde la raíz del repo ([pipeline.md](pipeline.md)).
6. **Semilla 42** en todo lo aleatorio. `set_seed()` fija Python y NumPy; XGBoost y Optuna **no** tienen semilla global, así que se les pasa la semilla como parámetro explícito.
7. **Datos fuera de git:** `data/raw/`, `data/processed/`, `data/chroma/`, `data/historial/`, `reports/`, `logs/` y los binarios de `models/` van en `.gitignore`. El CSV de datos nunca se sube. De `models/` sí se suben `metadata.json` y `actual.json`.
8. **Formatos sin dependencias extra:** tablas en **CSV** (sin parquet), parámetros en **JSON** (`configs/config.json`) y gráficas en **HTML** con `fig.write_html()` (no PNG: haría falta `kaleido`).
9. **Sin fuga de información:**
   - La partición es **temporal por vintage**, nunca aleatoria por fila.
   - Codificadores, percentiles y calibración se ajustan sin ver el conjunto de prueba.
   - El conjunto de prueba se usa **una sola vez**, al final.
10. **Las columnas de resultado nunca son variables de entrada** (ver §3).
11. **Ninguna cifra inventada.** Todo número que se reporte sale de un cálculo ejecutado en el repo. Si falta el CSV de datos, el pipeline se detiene y dice qué falta.
12. **El asistente no alucina.** Si no tiene certeza total de lo que va a decir, responde que no puede dar una respuesta adecuada y dice por qué, en lenguaje claro. Se abstiene, entre otros casos, cuando:
    - falta información (sin evidencia, perfil no evaluable, parámetros incompletos o que no se pudieron validar);
    - los datos son raros (fuera de dominio, combinación sin historia o el monitoreo marca el modelo publicado para reentrenar; si solo lo marca "Revisar", responde con un aviso);
    - la pregunta es ambigua o el clasificador no la ubica con certeza en una consulta del catálogo;
    - la pregunta pide algo que la herramienta no hace (aprobar créditos, predecir un cliente individual, afirmar causalidad);
    - o por cualquier otro motivo que impida respaldar la respuesta con la evidencia.
    Abstenerse con el motivo correcto cuenta como una respuesta correcta; adivinar, nunca. Una cifra con confianza Baja sí se puede dar, siempre con su confianza escrita junto. La misma regla vale para las salidas deterministas: si algo no se puede estimar, se muestra el estado y el motivo, nunca un valor de relleno.

---

## 3. Datos (contrato)

**Archivo:** `data/raw/base_cards_sintetica.csv` (base sintética, ~1.09 millones de filas, ~193 MB). La ruta se cambia en `configs/config.json` (`paths.raw_data`); **no va a git**.

**Qué es una fila:** el resumen de todas las cuentas que comparten `VINTAGE`, `STRATEGY`, `STRATEGY_SEGMENT`, `PRODUCT`, `CHANNEL`, `AGE_TAG` y `SCORE_TAG`, observadas en un mes de desempeño `MOB`. Esas **8 columnas son la llave única** y no deben repetirse.

**Corte estático a septiembre de 2026 (202609).** El MOB máximo de una vintage son los meses entre ella y 202609 (202401 → 32, 202402 → 31, …, 202608 → 1, 202609 → 0).

### Nombres de columna

El diccionario trae para cada variable un alias `dummiN` y un nombre real. El CSV actual trae los **nombres reales**. El cargador (`src/data/load.py`) acepta **ambos**, renombra internamente a los **nombres reales** e imprime cuál encontró.

| Nombre real | Alias | Grupo |
|---|---|---|
| VINTAGE | dummi1 | Dimensión |
| STRATEGY | dummi12 | Dimensión |
| STRATEGY_SEGMENT | dummi13 | Dimensión |
| PRODUCT | dummi6 | Dimensión |
| CHANNEL | dummi3 | Dimensión |
| AGE_TAG | dummi2 | Dimensión |
| SCORE_TAG | dummi10 | Dimensión |
| MOB | *(sin alias en el diccionario)* | Dimensión |
| ACCOUNTS | dummi15 | Volumen y exposición |
| CREDITLINESAMTS | dummi16 | Volumen y exposición |
| ENRACCTS | dummi17 | Volumen y exposición |
| ENRAMTS | dummi23 | Volumen y exposición |
| OVER30ACCTS | dummi18 | Resultado |
| OVER30AMTS | dummi19 | Resultado |
| GCLAMTS | dummi20 | Resultado |
| NCLAMTS | dummi21 | Resultado |
| RECOVERYAMTS | dummi22 | Resultado |
| REVENUE | dummi44 | Resultado |
| EXPENSES_ACQ | dummi46 | Resultado |
| EXPENSES_ECM_VAR | dummi47 | Resultado |
| EXPENSES_ECM_FIX | dummi48 | Resultado |
| EXPENSES_TOTAL | dummi49 | Resultado |

`MOB` no tiene alias en el diccionario: es la columna llamada `MOB`. El mapa nombre real ↔ alias se guarda en `data/contracts/column_map.json`.

Las columnas de **resultado** solo construyen objetivos; **nunca son variables de entrada**.

### Qué significa cada columna

- **Acumuladas** (cuentan lo ocurrido **hasta ese MOB**, no solo en ese mes): `OVER30ACCTS`, `OVER30AMTS`, `GCLAMTS`, `NCLAMTS`, `RECOVERYAMTS` y `REVENUE`.
- **Constantes en la cohorte:** `ACCOUNTS`, `CREDITLINESAMTS` y `EXPENSES_ECM_FIX`. **Del mes:** `ENRACCTS`, `ENRAMTS`, `EXPENSES_ECM_VAR` y `EXPENSES_TOTAL`. `EXPENSES_ACQ` solo existe en MOB = 0.
- `REVENUE` y `EXPENSES_TOTAL` son **de las cuentas que se fueron a Over30**, como dice el diccionario. La base sintética no lo cumple, y la discrepancia está documentada. `EXPENSES_TOTAL = ACQ + VAR + FIX` sí se cumple. Nada de esto afecta S1 ni S3.
- La evidencia de cada punto está en `docs/datos_fase1.md`.

### Estrategia según vintage

| Vintages | STRATEGY | Asignación |
|---|---|---|
| 202401–202405 | 14.Recalibration 1.0 | Determinista por fecha |
| 202406–202507 | 15.Recalibration 2.0 | Determinista por fecha |
| 202508–202510 | r.Reca champ | Determinista por fecha |
| 202511–202607 | r.Reca champ (70%) / DARIA 1.6 (30%) | Aleatoria |
| 202608–202609 | r.Reca champ (50%) / DARIA 2.0 (50%) | Aleatoria |

**Dos familias de estrategia:** *Recalibration* (7 segmentos, 8 rangos de score) y *DARIA* (17 segmentos, 9 rangos de score). PRODUCT, CHANNEL y AGE_TAG son compartidos; las comparaciones entre estrategias se hacen sobre ellos.

**Madurez:** el horizonte es **H = 6 meses**. Una cohorte es madura si ya se observó hasta MOB = 6. Vintages maduras: **202401 a 202603 (27)**.

**DARIA 2.0** tiene MOB 0 y 1 solamente: tiene línea asignada pero no desempeño de riesgo, así que se marca como *no evaluable en riesgo*.

### Reglas de validación

El validador devuelve un reporte legible: qué falló, en qué fila y qué hacer. Sale con código de error si hay fallas bloqueantes.

- *Bloquean la carga:* llave repetida; columna faltante o repetida; archivo sin filas; vintage con un mes que no existe; valor nulo en una columna del contrato; categoría fuera de catálogo; estrategia que no corresponde a su vintage; MOB mayor al posible para su vintage; valor fuera del rango del diccionario; `NCLAMTS ≠ GCLAMTS − RECOVERYAMTS`; `EXPENSES_TOTAL ≠ ACQ + VAR + FIX`; `EXPENSES_ACQ ≠ 0` con MOB ≠ 0. (Las igualdades se comparan con una tolerancia numérica pequeña.)
- *Solo avisan:* `OVER30ACCTS > ENRACCTS`; una columna acumulada (`OVER30ACCTS`, `REVENUE`) que baja al subir el MOB dentro de una cohorte; columnas no declaradas en el diccionario (se descartan).

**Detalle del diccionario:** dos valores de catálogo traen un espacio al final (`"Brands-NonPayroll-OffUs&LE "` y `"AAC Off Us Non-Payroll "`), y los datos también. Al cargar se aplica `.str.strip()` a todas las dimensiones, y `src/data/catalog.py` guarda los valores sin espacios.

---

## 4. Definición de las salidas

- **S1:** objetivo = `CREDITLINESAMTS / ACCOUNTS` en **MOB = 0** (la línea que se asigna al booking). XGBoost sobre el **logaritmo** de la línea, con peso = `ACCOUNTS`. Líneas base: media ponderada por producto y score; GLM Gamma. **Publicado:** la media ponderada por producto × score, porque el XGBoost quedó 2.9% peor en MAE de prueba. Se explica con su descomposición exacta: promedio global × factor del producto × factor del score dentro del producto.
- **S2:** `S2 = cuentas planeadas × S1`. Función determinista, no modelo.
- **S3:** objetivo = `OVER30ACCTS / ENRACCTS` en **MOB = H = 6**, como etiqueta fraccional con peso = `ENRACCTS`, efecto **decreciente** del score (restricción monótona) y calibración para que la tasa predicha coincida con la observada. Líneas base: tasa ponderada por score y producto; GLM binomial. Como `OVER30ACCTS` es acumulado, S3 es la **tasa acumulada de Over30 a 6 meses**. `OVER30ACCTS > ENRACCTS` no ocurre en ninguna cohorte, así que el denominador es `ENRACCTS`. Se explica con SHAP en escala logit, sobre la salida **sin calibrar**.
- **S4:** comparación de escenarios; se llama *sugerida*, no *óptima*. Solo con la ventana de asignación aleatoria (r.Reca champ contra DARIA 1.6) y solo en el soporte común.
  - **Método 1:** diferencia observada con intervalo bootstrap.
  - **Método 2:** tasa predicha por S3 de las cohortes reales de cada estrategia, dejando fuera una vintage a la vez.
  - Se sugiere solo si el intervalo del método 1 excluye cero y los dos métodos coinciden en el signo; si no, "Sin diferencia concluyente".

---

## 5. Variables de entrada, partición y criterios

**Entran:** STRATEGY, STRATEGY_SEGMENT, PRODUCT y CHANNEL en one-hot; AGE_TAG como ordinal (1 a 3); el score como **posición relativa entre 0 y 1 dentro de su familia** más la familia (Recalibration o DARIA); y el **mes de booking (1–12)** derivado de la vintage, para capturar estacionalidad.

**No entran:** la vintage como número, el MOB, ACCOUNTS y ENRACCTS (son pesos) ni ninguna columna de resultado.

**Partición temporal por vintage:**

| Conjunto | Vintages | Uso |
|---|---|---|
| Entrenamiento | 202401–202508 (20) | Ajustar el modelo |
| Validación | 202509–202511 (3) | Hiperparámetros y calibración |
| Prueba | 202512–202603 (4); para S1, hasta 202609 | Evaluación final, una sola vez |

DARIA aparece solo en validación y prueba, así que esa parte mide extrapolación: **las métricas se reportan por estrategia**. Al aprobar los criterios, cada modelo se reentrena con todas las vintages elegibles.

**Configuración común de XGBoost:** Optuna con 50 pruebas, parada temprana de 50 rondas, semilla 42 y árboles poco profundos (hay pocas vintages). **Un XGBoost se publica solo si supera a su línea base.**

| Salida | Métricas | Criterio en prueba |
|---|---|---|
| S1 | MAE, MAPE, R² y sesgo, ponderados | MAE al menos 10% menor que el de la línea base simple |
| S3 | AUC, KS, Gini, log loss y Brier ponderados; calibración por deciles | No peor que el GLM en log loss y AUC; razón observado/predicho entre 0.95 y 1.05; tasa observada creciente por nivel de riesgo |
| S4 | Signo y ancho del intervalo; concordancia entre métodos | Mismo signo en al menos 70% de los perfiles con diferencia concluyente |

Para AUC y calibración, cada fila aporta tantos eventos como cuentas en Over30 y tantos no eventos como cuentas expuestas restantes. S3 también se reporta por rango de edad.

**Niveles de riesgo:** Bajo hasta P50; Medio P50–P80; Alto P80–P95; Crítico sobre P95. Los percentiles son de la **tasa predicha calibrada en entrenamiento**, ponderada por `ENRACCTS`, y están guardados en el `metadata.json` de S3. La propuesta pedía la tasa histórica observada; es una desviación aprobada, porque el 35% de las cohortes tiene tasa observada 0.

**Confianza** según las cuentas maduras en perfiles similares (misma familia, segmento, producto, canal y edad): Alta con 1,000 o más, Media de 200 a 999 y Baja con menos de 200. En DARIA 2.0 es "No aplica", porque no tiene tasa.

**Fuera de dominio:** un perfil cuya combinación (familia, segmento, producto, canal) no aparece en el entrenamiento de un modelo no recibe la salida de ese modelo, y sale con estado y motivo.

**Versionado:** cada modelo se guarda con un `metadata.json`: fecha, vintages usadas, variables, hiperparámetros, métricas, **versión de datos (hash SHA-256 del CSV)**, umbrales de riesgo y versiones de librerías.

---

## 6. Decisiones de diseño

Cada decisión tiene su evidencia en el documento que se indica.

**Proyecto**
- El pipeline es de scripts `.py`; no hay notebooks. Python 3.10 con pip y UTF-8; solo las librerías del plan; todo local; Docker es opcional.

**Datos** (`docs/datos_fase1.md`)
- **El diccionario de datos es la fuente de verdad (exacto al 100%).** Si la base sintética no lo refleja, manda el diccionario: el código, los documentos del RAG y las respuestas del agente usan sus definiciones. Nada debe depender de un comportamiento de la base sintética que el diccionario no garantice, porque los datos reales seguirán el diccionario.
- "En el mes de información de performance MOB" significa *observado al corte de ese MOB* (acumulado hasta ese MOB). Por eso S3 se lee directamente en MOB = 6.
- El CSV trae nombres reales y `MOB` se llama `MOB`. Las columnas acumuladas, constantes y del mes están en §3.
- Un valor nulo en cualquier columna del contrato es falla bloqueante: no se rellena ni se descarta en silencio.
- Ningún dato se descarta de la base: los conjuntos de modelado son subconjuntos derivados y la base completa queda disponible (incluido el RAG).
- El denominador de S3 es `ENRACCTS`: `OVER30ACCTS > ENRACCTS` ocurre en 0 de 52,835 cohortes.

**Modelos** (`docs/fichas/`)
- S1 publicado = línea base simple (producto × score), porque el XGBoost no cumplió el criterio. El XGBoost queda guardado como registro.
- S3 publicado = XGBoost con calibración Platt. Los umbrales de riesgo son percentiles de la tasa predicha en entrenamiento (desviación aprobada, §5).
- **KS de S3:** la propuesta pedía superar a la línea base en AUC, KS y Gini. S3 supera a la base simple en las tres y al GLM en AUC y Gini, no en KS (0.2117 contra 0.2146, en prueba). Se acepta la desviación: el criterio es el de §5 y no se reentrena, porque sería elegir mirando la prueba (`docs/fichas/ficha_s3.md`).
- **Reservas:** los GLM de S1 (Gamma) y S3 (binomial) se guardan como modelos de reserva de emergencia: `rol: "reserva"` en su `metadata.json`, sin publicar. Los principales son los publicados; una reserva se activa apuntando `actual.json` a su versión.
- **Reservas interpretables de S3** (Fase 2B): XGBoost aditivo (`s3-20084df2ad`, curva exacta por variable) y scorecard (`s3-d790376f20`, tabla de puntos). Van antes que el GLM binomial, que queda como reserva de emergencia. Se eligieron y midieron solo en validación; su prueba se hará una vez, con los datos reales. SHAP sirve con el aditivo, no con el scorecard ni el GLM.

**Estrategia y consistencia** (`docs/consistencia_fase3.md`)
- S4 compara r.Reca champ contra DARIA 1.6 solo en el **soporte común**; fuera de él, "Sin evidencia". DARIA 2.0: "No evaluable en riesgo".
- Método 2 de S4: S3 reentrenado dejando fuera una vintage a la vez, para no inflar la concordancia.
- "Fuera de dominio", "perfiles similares" y la confianza "No aplica" de DARIA 2.0 están definidos en §5.

**Explicabilidad**
- S3 se explica con el TreeSHAP nativo de XGBoost (`pred_contribs`), porque shap 0.49.1 no lee XGBoost 3.x; es el mismo algoritmo. S1 se explica con su descomposición exacta por factores.

**Interpretabilidad y exportación**
- Las gráficas para la interfaz se hacen con Plotly (interactivas); matplotlib sigue fuera del plan.
- Se exportan a CSV con pandas tres cosas: los resultados de un lote, un resumen de supervisión y las explicaciones por perfil. Las columnas llevan nombres en español y la codificación es UTF-8, como todo el repo.
- Las gráficas y los CSV solo muestran cifras ya calculadas por los modelos y las reglas de consistencia.
- Los niveles de riesgo usan los colores de estado (verde, amarillo, naranja, rojo) y siempre llevan su nombre escrito.
- El mapa de calor de la tasa promedia la tasa esperada de sus perfiles, ponderada por cuentas planeadas.
- En los resultados de un lote, la estrategia sugerida de cada fila es la de su perfil de comparación de S4 (producto × canal × edad), no la de la estrategia de la fila.

**Monitoreo y planeación**
- **Salud del modelo:** el estado es el peor de tres medidas. Los umbrales están en `configs/config.json` → `monitoreo`.
  - Calibración (observado/predicho): 0.95–1.05 Estable y 0.90–1.10 Revisar.
  - Cambio en la mezcla (PSI): menos de 0.10 Estable y 0.10–0.25 Revisar.
  - Perfiles raros: menos de 1% Estable y 1–5% Revisar.
  - Fuera de esos cortes: Reentrenar o activar reserva.
  - Con menos de 1,000 cuentas expuestas maduras, la calibración es "Sin evidencia suficiente".
  - `salud_modelo.csv` mide el **modelo publicado** de S3 y cada salida dice qué modelo se monitoreó. El modelo de evaluación se monitorea aparte, como demostración (`salud_modelo_evaluacion.csv`), y no describe al publicado.
- **Planeador:** las cuentas en Over30 se expresan "de cada 1,000 cuentas expuestas" y no se estiman cuentas expuestas. Los perfiles sin tasa y los que no traen cuentas planeadas se reportan aparte y no se imputan.
- **Lectura temprana:** O/E de la vintage contra el Over30 que tenía, a su misma edad, el mismo grupo producto × score en las vintages maduras de la estrategia, leído contra su rango habitual (percentiles 5 a 95). Se usa producto × score porque, por perfil completo, las cohortes son muy chicas y el O/E sale sesgado.
- **Rangos:** percentiles 5 y 95 de un bootstrap por vintage (200 réplicas) de los modelos publicados. Miden la variabilidad del modelo, no dónde caerá la tasa real.
- **Desempeño (pestaña de la app):** métricas de prueba de los modelos publicados (de su `metadata.json`, con la comparación de `reports/` si existe), reservas y comprobaciones; recursos de la máquina (psutil, `nvidia-smi` y la API local de Ollama) y registro de uso de la API en `logs/uso_api.csv`, fuera de git. El registro anota servicio, tiempo, código, CPU y memoria por petición, nunca el contenido; solo lo escribe la API levantada con `run_api.py`.

**Asistente**
- Embeddings locales de Chroma con Ollama (`nomic-embed-text`).
- Con el modelo en "Reentrenar", el asistente se abstiene en lo que depende de S3; con "Revisar", responde con un aviso.

---

## 7. Glosario

- **Booking:** momento en que se abre la cuenta. **Vintage:** mes y año del booking (`AAAAMM`).
- **MOB (month on books):** mes de desempeño relativo al booking; MOB 0 es el mes del booking.
- **Cohorte / perfil:** conjunto de cuentas con las mismas 7 dimensiones.
- **Over30:** cuentas que se fueron a mora de más de 30 días (definición habitual; confirmar la exacta con los datos). `OVER30ACCTS` es el acumulado hasta ese MOB.
- **GCL / NCL:** pérdida bruta / pérdida neta (`NCL = GCL − recuperación`).
- **Cuentas expuestas (`ENRACCTS`):** cuentas con saldo; denominador de la tasa de impago.
- **Reca champ / Recalibration / DARIA:** familias de estrategia de adquisición (ver §3).
- **Paquete de evidencia:** resultado de una función determinista (cifras, tablas, versiones) sobre el que el agente redacta; ver `docs/contratos/evidencia.md`.
