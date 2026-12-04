# Pipeline paso a paso

Referencia técnica de cómo se construye cada resultado: qué script corre, qué lee, qué escribe y dónde queda cada cosa. Para instalar y reproducir todo, empieza por el [README](../README.md).

Todos los scripts se corren **desde la raíz del repositorio** con el entorno activado, por ejemplo `python scripts/01_datos/01_carga_y_diccionario.py`. Cada uno:
- acepta `--help` y `--sin-graficas`;
- da el mismo resultado si se repite en la misma máquina (semilla 42); en otra, volver a entrenar S3 puede dar un modelo distinto (ver la [guía de instalación](guia_instalacion.md), sección 6);
- imprime al final un resumen y los archivos que escribió;
- sale con código distinto de 0 si algo bloqueante falla.

`python scripts/run_fase.py <fase>` corre en orden los scripts de una fase (`1`, `2`, `3`, `4b`, `4c`). Con `--desde NN` continúa desde un script.

---

## 1. Cómo fluyen los datos

```
data/raw/base_cards_sintetica.csv
        │
        ▼
 Fase 1 · scripts/01_datos/ ───────────────► data/processed/base_estandar.csv
        │                                    data/processed/s1_dataset.csv, s3_dataset.csv
        ▼
 Fase 2 · scripts/02_modelos_prediccion/ ──► data/processed/s1_modelado.csv, s3_modelado.csv
        │                                    models/s1/, models/s3/   (modelos publicados)
        │                                    docs/fichas/             (fichas de modelo)
        ▼
 Fase 3 · scripts/03_estrategia_y_explicabilidad/
        ├─ S4 (01–04) ─────────────────────► s4_sugerencia.csv, s4_concordancia.csv
        ├─ Consistencia (05) ──────────────► consistencia_*.csv
        └─ Explicabilidad (06–10) ─────────► data/processed/shap_s1.csv, shap_s3.csv y gráficas
                                             (todo lo demás en reports/03_estrategia_y_explicabilidad/)
        ▼
 Fase 4B · scripts/04b_interpretabilidad/ ─► src/viz/ (gráficas) y src/export/ (CSV) que usará la app
        ▼
 Fase 4C · scripts/04c_monitoreo_y_planeacion/ ─► salud del modelo, escenarios, lectura temprana, rangos y reporte
        ▼
 Fases 4, 5 y 6 · API, app, evidencia (C1–C8), asistente, RAG y cierre
```

- Los **scripts** (`scripts/`) son los pasos del pipeline: cargan, calculan, guardan y explican.
- La **lógica reutilizable** vive en `src/`, para que la importen los scripts, la futura API, la app y el asistente sin copiarla.
- Los **parámetros** viven en `configs/config.json`: semilla, horizonte, particiones, rutas y umbrales del monitoreo. Ningún script escribe rutas a mano.

| Paquete de `src/` | Qué contiene | Lo usan |
|---|---|---|
| `utils/` | `load_config`, `get_path`, `set_seed` y el estilo común de gráficas | Todos |
| `data/` | Carga, catálogo del diccionario, validación del contrato y madurez de cohortes | Fase 1 y siguientes |
| `features/` | Variables de entrada, partición temporal y variables del scorecard | Fases 2 y 3 |
| `models/` | Líneas base, reservas (GLM, XGBoost aditivo y scorecard), métricas, búsqueda con Optuna, predicción, reajuste del S3 vigente, S2, registro de versiones y rangos de incertidumbre | Fases 2, 3 y 4C |
| `strategy/` | Balance entre estrategias, S4 (bootstrap, método 2, regla de decisión) y planeador de colocación | Fases 1, 3 y 4C |
| `consistency/` | Reglas que corren después de los modelos: dominio, confianza, niveles y alertas | Fase 3 y la API |
| `explain/` | SHAP de S3, factores de S1, frases de lectura y gráficas; explicación por perfil para la interfaz (`profile.py`) | Fase 3, Fase 4B y la evidencia |
| `viz/` | Gráficas interactivas para no especialistas, glosario de términos y reporte ejecutivo | Fases 4B y 4C, y la app |
| `export/` | Exportaciones CSV (resultados de un lote, resumen de supervisión y explicaciones) y fuentes del reporte ejecutivo | Fases 4B y 4C, la API y la app |
| `monitoring/` | Salud del modelo (calibración por vintage, cambio de mezcla y perfiles raros), lectura temprana de vintages inmaduras, desempeño de los modelos, recursos de la máquina y registro de uso de la API | Fase 4C, la API, la app y la evidencia |
| `serving/` | Inferencia por perfil y por lote con los modelos publicados, y las gráficas para la API | API, app y evidencia |
| `evidence/` | `get_evidence()`: paquetes de evidencia C1–C8 | Asistente |
| `rag/`, `assistant/` | Base documental e índice, y el asistente | API y app |

---

## 2. Dónde está cada cosa

| Busco… | Está en |
|---|---|
| El modelo publicado de S1 o S3 | `models/<s1 o s3>/actual.json` dice qué versión está vigente. El modelo es `models/<salida>/<versión>/modelo.*` con su `metadata.json`. |
| Los modelos de reserva | De S3, en orden de uso: XGBoost aditivo (`models/s3/s3-20084df2ad/`), scorecard (`models/s3/s3-d790376f20/`) y GLM (`models/s3/s3-f8f7c31415/`). De S1: GLM (`models/s1/s1-767020790c/`). No están publicados. Para usar uno: `scripts/02_modelos_prediccion/09_activar_modelo.py` ([guía](modelos_reserva.md)). Su `metadata.json` dice `"rol": "reserva"`. |
| Métricas y explicación de un modelo | [docs/fichas/ficha_s1.md](fichas/ficha_s1.md), [ficha_s3.md](fichas/ficha_s3.md) |
| Hallazgos y decisiones de datos | [docs/datos_fase1.md](datos_fase1.md) |
| Decisiones de S4 y de consistencia | [docs/consistencia_fase3.md](consistencia_fase3.md) |
| Formato de la evidencia y del chat | [docs/contratos/evidencia.md](contratos/evidencia.md), [chat.md](contratos/chat.md) |
| Diccionario de variables | `data/contracts/diccionario_variables.csv` |
| Tablas y gráficas generadas | `reports/<fase>/` (CSV) y `reports/<fase>/graficas/` (HTML, se abren en el navegador) |
| Datasets derivados | `data/processed/` |
| La propuesta original | `docs/Propuesta_Tecnica.pdf` |
| Resultados de la Fase 4C (salud del modelo, escenarios, lectura temprana, rangos, reporte) | `reports/04c_monitoreo_y_planeacion/` |

`reports/` y `data/processed/` **no están en el repositorio**: se regeneran con los scripts. Los modelos binarios tampoco: se restauran con `scripts/04_app_api/01_restaurar_modelos_publicados.py`, sin volver a entrenar. Sí se versionan `metadata.json` (la ficha técnica de cada versión) y `actual.json` (qué versión está publicada).

---

## 3. Scripts por fase

Las salidas sin ruta van en `reports/<fase>/`, y las gráficas en `reports/<fase>/graficas/` (archivos HTML que se abren en el navegador, sin internet).

### Fase 1 · Datos (`scripts/01_datos/`)

| Script | Qué hace | Escribe |
|---|---|---|
| `01_carga_y_diccionario.py` | Carga el CSV (nombres reales o alias `dummiN`), quita espacios a las categorías y verifica el catálogo contra el diccionario | `data/contracts/column_map.json`, `data/processed/base_estandar.csv`, `carga_*.csv` |
| `02_validacion_contrato.py` | Valida el contrato de datos (sale con código 1 si hay fallas bloqueantes) y comprueba qué columnas son acumuladas | `validacion.csv`, `columnas_acumuladas.csv`, `poblacion_columnas.csv` |
| `03_exploracion_cohortes.py` | Cuentas por vintage, estrategia y segmento; producto, canal, score, edad y filas por MOB | `exploracion_*.csv` y gráficas |
| `04_madurez_y_curvas.py` | Madurez a 6 meses, curvas de Over30 y datasets de S1 y S3 | `data/processed/s1_dataset.csv`, `s3_dataset.csv`, `madurez_vintages.csv`, `curvas_*.csv` |
| `05_balance_entre_estrategias.py` | Balance r.Reca champ vs. DARIA 1.6 en la ventana aleatoria y estrategias evaluables | `balance_*.csv`, `estrategias_evaluables.csv` y gráficas |

### Fase 2 · Modelos (`scripts/02_modelos_prediccion/`)

| Script | Qué hace | Escribe |
|---|---|---|
| `00_variables_y_particion.py` | Variables de entrada, partición temporal por vintage y prueba de fuga | `data/processed/s1_modelado.csv`, `s3_modelado.csv`, `particion.csv` |
| `01_s1_linea_base.py` | Líneas base de S1: media por producto × score y GLM Gamma; guarda el GLM como reserva | `s1_linea_base_*.csv`, `models/s1/` (reserva) |
| `02_s1_xgboost.py` | XGBoost de S1; se publica solo si su MAE de prueba es ≥ 10% menor que el de la base. No lo fue, así que el script guarda el XGBoost como registro y publica la base simple como S1 | `models/s1/`, `s1_*.csv` y gráficas |
| `03_s2_monto_total.py` | S2 = cuentas planeadas × S1, con comprobación exacta | `s2_monto_total.csv` |
| `04_s3_linea_base.py` | Líneas base de S3: tasa por score × producto y GLM binomial; guarda el GLM como reserva | `s3_linea_base_*.csv`, `models/s3/` (reserva) |
| `05_s3_xgboost.py` | XGBoost de S3 (monótono en el score, Optuna, calibración Platt); publica si cumple los criterios | `models/s3/`, `s3_*.csv` y gráficas |
| `06_s3_xgboost_aditivo.py` | Reserva interpretable de S3: XGBoost de profundidad 1 (una curva exacta por variable), medida solo en validación. No publica | `s3_aditivo_*.csv`, gráfica, `models/s3/` (reserva) |
| `07_s3_scorecard.py` | Reserva interpretable de S3: logística por categorías con tabla de puntos, medida solo en validación. No publica | `s3_scorecard_*.csv`, gráfica, `models/s3/` (reserva) |
| `08_resumen_modelos.py` | Tabla resumen y fichas de S1 y S3 (con las reservas), generadas desde `metadata.json` | `resumen_modelos.csv`, `docs/fichas/` |
| `09_activar_modelo.py` | Sin argumentos, lista las versiones de S1 y S3 (publicada, reservas en orden de uso y registro). Con `--salida` y `--version`, cambia la publicada | `models/<salida>/actual.json` |

### Fase 3 · Estrategia, consistencia y explicabilidad (`scripts/03_estrategia_y_explicabilidad/`)

| Script | Qué hace | Escribe |
|---|---|---|
| `01_ventana_aleatoria.py` | Ventana aleatoria de S4, perfiles producto × canal × edad y soporte común | `data/processed/s4_ventana.csv`, `s4_perfiles.csv`, `s4_balance.csv` |
| `02_s4_observado_bootstrap.py` | S4 método 1: diferencia observada DARIA 1.6 − r.Reca champ con intervalo bootstrap | `s4_metodo1_bootstrap.csv` y gráfica |
| `03_s4_prediccion_escenarios.py` | S4 método 2: tasa predicha por S3, dejando fuera una vintage a la vez | `data/processed/s4_ventana_predicha.csv`, `s4_metodo2_prediccion.csv` y gráfica |
| `04_s4_sugerencia_y_validacion.py` | Regla de decisión y concordancia de signo entre métodos (≥ 70%) | `s4_sugerencia.csv`, `s4_concordancia.csv` y gráfica |
| `05_reglas_consistencia.py` | Reglas de consistencia verificadas al 100% sobre las filas de prueba | `consistencia_prueba.csv`, `consistencia_reglas.csv`, `consistencia_resumen.csv` |
| `06_shap_global.py` | SHAP de S3 por variable original y factores exactos de S1; importancia global | `data/processed/shap_s3.csv`, `shap_s1.csv`, `shap_*_importancia_global.csv` y gráficas |
| `07_shap_segmento.py` | SHAP de S3 para un segmento (`--variable`, `--valor`) | `shap_s3_segmento_*.csv` y gráficas |
| `08_shap_perfil.py` | Cascada de un perfil (S1 por factores y S3 por SHAP), contribuciones y frases | `shap_s1_perfil_*`, `shap_s3_perfil_*` y gráficas |
| `09_frases_lectura.py` | Frases de lectura por plantilla; verifica la nota y que no haya lenguaje causal | `shap_*_frases_prueba.csv`, `shap_verificacion_nota.csv` |
| `10_verificar_aditividad.py` | Base + Σ contribuciones = salida (tolerancia 0.0001) en tres niveles, para S1 y S3 | `shap_aditividad.csv` |

### Fase 4B · Interpretabilidad y exportación (`scripts/04b_interpretabilidad/`)

Las salidas van en `reports/04b_interpretabilidad/`. `python scripts/run_fase.py 4b` corre los cinco scripts en orden.

| Script | Qué hace | Escribe |
|---|---|---|
| `01_glosario.py` | Revisa el glosario de la interfaz (`src/viz/glossary.py`): que estén todos los términos y que ninguna definición use lenguaje causal; lo exporta | `glosario.csv` |
| `02_graficas_perfil.py` | Ficha de un perfil (`src/viz/profile.py`): resultado con sus definiciones, semáforo de riesgo, línea comparada con su producto y la global, y factores de S1 y S3 en frases. Sin parámetros hace una ficha por estado del lote de prueba | `fichas_ejemplo.csv`, `graficas/ficha_*.html` |
| `03_graficas_lote.py` | Vista de un lote (`src/viz/batch.py`): perfiles por nivel de riesgo, confianza, estado y alerta; tabla de alertas; mapa de calor de la tasa por producto × canal | `graficas/lote.html` |
| `04_graficas_contexto.py` | Gráficas de contexto (`src/viz/context.py`): curva de Over30 por MOB con el horizonte marcado y comparación de estrategias (S4) con su intervalo y sus frases | `graficas/contexto.html` |
| `05_exportar_csv.py` | Exportaciones (`src/export/tables.py`): resultados del lote con su frase y su sugerencia de S4, resumen de supervisión (total y por estrategia, producto, canal y edad), explicaciones de S1 y S3 por perfil y comparación de S4. Comprueba las cifras contra el origen | `exportaciones/*.csv` |


### Fase 4C · Monitoreo y planeación (`scripts/04c_monitoreo_y_planeacion/`)

Las salidas van en `reports/04c_monitoreo_y_planeacion/`. `python scripts/run_fase.py 4c` corre los cinco scripts en orden (el 04 tarda varios minutos, porque reentrena S3 en cada réplica). Lo que no se puede estimar sale con estado y motivo, nunca con un valor de relleno.

| Script | Qué hace | Escribe |
|---|---|---|
| `01_monitoreo_modelo.py` | Semáforo de salud de S3 por vintage (`src/monitoring/health.py`): calibración observado/predicho, cambio en la mezcla (PSI) y perfiles raros; estado Estable, Revisar o Reentrenar con su motivo. Umbrales en `configs/config.json` → `monitoreo` | `salud_modelo.csv`, `calibracion_por_vintage.csv` y `mezcla_psi.csv` (modelo publicado); `salud_modelo_evaluacion.csv` y `calibracion_evaluacion.csv` (demostración, si está `modelo_evaluacion.json`); `graficas/salud_modelo.html` |
| `02_planeador_colocacion.py` | Escenarios de colocación (`src/strategy/portfolio.py`): crédito total, línea y tasa de la mezcla, Over30 de cada 1,000 cuentas expuestas, reparto por nivel y confianza, límite de tasa y perfiles sin tasa con su motivo. Dos escenarios de ejemplo del lote de prueba (`--vintage`, `--limite`); comprueba las cifras contra el lote | `planeador_*.csv`, `graficas/planeador.html` |
| `03_lectura_temprana.py` | Lectura temprana de las vintages inmaduras (`src/monitoring/early.py`): Over30 observado contra el esperado a su misma edad (producto × score de las vintages maduras de la estrategia), leído contra su rango habitual; sin datos suficientes, "Sin evidencia suficiente" con su motivo | `lectura_temprana.csv`, `graficas/lectura_temprana.html` |
| `04_rangos_incertidumbre.py` | Rangos de incertidumbre de la línea (S1) y la tasa (S3) por perfil (`src/models/uncertainty.py`): percentiles 5 y 95 de un bootstrap por vintage de los modelos publicados (`--replicas`, por omisión 200 en `configs/config.json` → `rangos`). Mide la variabilidad del modelo entre vintages; agrega los rangos a la exportación de resultados | `rangos_lote.csv`, `resultados_lote_con_rangos.csv`, `graficas/rangos.html` |
| `05_reporte_ejecutivo.py` | Reporte de una página para la gerencia (`src/viz/report_page.py`): cifras clave, lo que hay que saber, crédito, riesgo, perfiles por revisar, S4, salud del modelo, lectura temprana y alcance. La interfaz genera el mismo con el lote del usuario. Usa las salidas de 01 y 03 (si falta alguna, sale sin esa parte y dice por qué); comprueba cada cifra contra su fuente | `reporte_ejecutivo.html`, `reporte_cifras.csv` |

### Fases 4, 5A, 5B y 6

| Carpeta | Qué contiene |
|---|---|
| `scripts/04_app_api/` | `01_restaurar_modelos_publicados.py` reconstruye y verifica los modelos publicados; `run_api.py` y `run_app.py` levantan la API y la interfaz |
| `scripts/05a_evidencia/` | Evidencia C1–C6 (`01` a `03`) y comparación con los ejemplos simulados (`04`) |
| `scripts/05b_asistente/` | Asistente (`01` a `07`: Ollama, intención, redacción, barrera numérica, chat y evaluación) y RAG (`08` a `10`: base documental, índice y recuperación) |
| `scripts/06_cierre/` | Pruebas de extremo a extremo (`01`) y verificación de criterios (`02`) |

Qué define cada salida y con qué criterio se evalúa: [especificacion.md](especificacion.md). Cómo levantar la interfaz: [guia_instalacion.md](guia_instalacion.md).
