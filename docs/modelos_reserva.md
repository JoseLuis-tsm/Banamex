# Modelos de reserva

Además de los modelos publicados, el repositorio guarda **modelos de reserva**: respaldos ya entrenados que se pueden poner en uso sin volver a entrenar. Este documento dice cuáles hay, cuándo usarlos y cómo activarlos.

## Cuáles hay

| Salida | Versión | Modelo | Papel | Cómo se explica |
|---|---|---|---|---|
| S1 | `s1-ec19747b9b` | Promedio por producto × score | **Publicado** | Descomposición exacta en factores |
| S1 | `s1-767020790c` | GLM Gamma | Reserva | Coeficientes |
| S3 | `s3-e212982330` | XGBoost calibrado | **Publicado** | SHAP |
| S3 | `s3-20084df2ad` | XGBoost aditivo | Reserva 1 | Una curva exacta por variable; también SHAP |
| S3 | `s3-d790376f20` | Scorecard | Reserva 2 | Tabla de puntos |
| S3 | `s3-f8f7c31415` | GLM binomial | Reserva 3, de emergencia | Coeficientes |

Las reservas de S3 están en el **orden en que se usarían**. El XGBoost aditivo va primero porque es el único con el que todo sigue funcionando igual, incluidas las explicaciones de la interfaz. El GLM va al final porque es el que peor calibra en DARIA 1.6. Las métricas de cada una están en la [ficha de S3](fichas/ficha_s3.md#reservas). Son de validación: la prueba de las reservas interpretables se hará una sola vez, con los datos reales.

`s1-4eeb609786` (XGBoost de S1) no es una reserva: es el registro del modelo que no cumplió el criterio.

## Cuándo usar una

- El monitoreo (pestaña **Monitoreo** de la interfaz o `reports/04c_monitoreo_y_planeacion/salud_modelo.csv`) marca el modelo publicado como **«Reentrenar o activar reserva»** y no se puede reentrenar todavía.
- El modelo publicado no carga en una máquina (por ejemplo, falta su archivo).
- Hace falta una explicación más directa para una revisión: la curva del aditivo o la tabla de puntos del scorecard.

Una reserva no es un modelo nuevo: se entrenó con los mismos datos. Si el problema es que los datos cambiaron, la solución de fondo es reentrenar (Fase 2).

## Cómo activar una

Todo se hace con un script, desde la raíz del repositorio y con el entorno activado.

**1. Ver qué hay y cuál está publicada:**

```bash
python scripts/02_modelos_prediccion/09_activar_modelo.py
```

Si a una versión le falta el archivo del modelo, el script lo dice y cuál script lo crea. Los archivos de los modelos no van a git; los de las reservas de S3 se crean con `06_s3_xgboost_aditivo.py` y `07_s3_scorecard.py` (sin tocar el modelo publicado).

**2. Activar la reserva:**

```bash
python scripts/02_modelos_prediccion/09_activar_modelo.py --salida s3 --version s3-20084df2ad
```

**3. Volver a calcular lo que depende del modelo:**

```bash
python scripts/run_fase.py 3     # S4, reglas de consistencia, niveles de riesgo y explicaciones
python scripts/run_fase.py 4c    # monitoreo, planeador, rangos y reporte
```

**4. Reiniciar la API** (`scripts/04_app_api/run_api.py`), porque carga los modelos al arrancar.

**Para volver al modelo original**, se activa su versión de la misma forma (`--version s3-e212982330`) y se repiten los pasos 3 y 4.

## Qué cambia con cada reserva

| Con… | Funciona igual | No está disponible |
|---|---|---|
| XGBoost aditivo | Todo | — |
| Scorecard o GLM | Tasas, niveles de riesgo, S4, reglas, monitoreo, planeador, rangos, reporte y predicción por la API | La explicación SHAP: pasos 06, 08 y 10 de la Fase 3, la ficha y las explicaciones del perfil en la interfaz y la pregunta C1 del asistente |

Cada reserva trae sus **propios umbrales de riesgo** (en su `metadata.json`), así que un mismo perfil puede cambiar de nivel al activar otra.
