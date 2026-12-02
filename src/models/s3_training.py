"""Piezas comunes para entrenar los modelos de S3: el publicado (05) y sus reservas (06 y 07).

- dmatrix: datos de XGBoost con etiqueta fraccional y peso.
- expand_binomial: cada cohorte como registros de evento y de no evento (para regresiones).
- fit_platt: calibración ajustada en validación.
- monotonic_violations: si la tasa sube al subir el score, con lo demás igual.
- reserve_metrics, reserve_metadata y save_s3_reserve: métricas solo en validación y guardado de
  una reserva interpretable.
"""

from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression

from src.data import catalog as cat
from src.features.engineering import SCORE_FEATURE, TEST, TRAIN, VALIDATION, build_features, feature_columns
from src.models import registry
from src.models.glm import RESERVE_ROLE
from src.models.metrics import metrics_table, rate_metrics, score_monotonic_violations
from src.models.predict import logit

TARGET_NOTE = "TASA_OVER30 = OVER30ACCTS / ENRACCTS en MOB = 6 (OVER30ACCTS acumulado)"
METRIC_KEYS = ["auc", "ks", "gini", "log_loss", "brier", "tasa_observada", "tasa_predicha", "obs_pred", "peso", "filas"]
VALIDATION_NOTE = ("Métricas del modelo ajustado solo con entrenamiento y calibrado en validación, medidas en validación. El conjunto de "
                   "prueba no se usó: ya se evaluó una vez en la Fase 2. La evaluación en prueba se hará una sola vez, con los datos reales.")


# ===== 1. Datos =====
def dmatrix(part: pd.DataFrame) -> xgb.DMatrix:
    """Matriz de XGBoost: etiqueta = TASA_OVER30 (fracción), peso = ENRACCTS.

    Con objetivo binary:logistic, la pérdida de cada cohorte es
    −n·[y·log p + (1 − y)·log(1 − p)] = −[e·log p + (n − e)·log(1 − p)],
    con n = ENRACCTS, e = OVER30ACCTS e y = e/n: la verosimilitud binomial de la cohorte.
    """
    return xgb.DMatrix(part[feature_columns()], label=part["TASA_OVER30"], weight=part["ENRACCTS"], feature_names=feature_columns())


def expand_binomial(x: np.ndarray, events: np.ndarray, exposed: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Duplica cada cohorte: (x, y=1, peso=eventos) y (x, y=0, peso=expuestas − eventos). Quita los pesos en cero."""
    x, events, exposed = np.asarray(x, dtype=float), np.asarray(events, dtype=float), np.asarray(exposed, dtype=float)
    y = np.concatenate([np.ones(len(x)), np.zeros(len(x))])
    w = np.concatenate([events, exposed - events])
    keep = w > 0
    return np.vstack([x, x])[keep], y[keep], w[keep]


# ===== 2. Calibración y monotonía =====
def fit_platt(p: np.ndarray, events: np.ndarray, exposed: np.ndarray) -> Tuple[float, float]:
    """Ajusta Platt en validación: logit P(evento) = a · logit(p) + b, con registros expandidos."""
    X, y, w = expand_binomial(logit(p).reshape(-1, 1), events, exposed)
    lr = LogisticRegression(penalty=None, max_iter=1000).fit(X, y, sample_weight=w)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def monotonic_violations(predict: Callable[[pd.DataFrame], np.ndarray], frame: pd.DataFrame, split: str) -> int:
    """Cuántas veces sube la tasa al subir el score, para cada perfil de un conjunto.

    Para cada perfil distinto de `split` recorre todos los rangos de score de su familia, con lo
    demás igual. No usa los resultados observados, solo las dimensiones.
    Parámetros: predict recibe las 7 dimensiones y devuelve la tasa; frame trae CONJUNTO.
    """
    profiles = frame.loc[frame["CONJUNTO"] == split, cat.COHORT_COLUMNS].drop_duplicates(cat.COHORT_COLUMNS[1:6]).copy()
    profiles["perfil"] = np.arange(len(profiles))
    rows = []
    for family, scores in cat.SCORES_BY_FAMILY.items():
        fam = profiles[profiles["STRATEGY"].map(cat.STRATEGY_FAMILY) == family]
        rows += [fam.assign(SCORE_TAG=s) for s in scores]
    grid = pd.concat(rows, ignore_index=True)
    grid["p"] = predict(grid)
    grid[SCORE_FEATURE] = build_features(grid)[SCORE_FEATURE].to_numpy()
    return score_monotonic_violations(grid, "p", SCORE_FEATURE, ["perfil"])


# ===== 3. Reservas interpretables =====
def reserve_metrics(frame: pd.DataFrame, name: str, pred_raw: str, pred: str) -> pd.DataFrame:
    """Métricas de una reserva **solo en validación**: sin calibrar y calibrada; total, por estrategia y por edad."""
    cols = {"events": "OVER30ACCTS", "exposed": "ENRACCTS"}
    return pd.concat([metrics_table(frame, f"{name} {kind}", rate_metrics, [VALIDATION], ["STRATEGY", "AGE_TAG"], pred=column, **cols)
                      for kind, column in (("sin calibrar", pred_raw), ("calibrado", pred))], ignore_index=True)


def metric_block(metrics: pd.DataFrame, model: str, by: str) -> Dict[str, Dict[str, float]]:
    """{grupo: métricas} de un modelo en validación, para su metadata.json."""
    rows = metrics[(metrics["modelo"] == model) & (metrics["desglose"] == by)]
    return {r["grupo"]: {k: float(r[k]) for k in METRIC_KEYS} for _, r in rows.iterrows()}


def reserve_metadata(frame: pd.DataFrame, metrics: pd.DataFrame, model_label: str, platt: Tuple[float, float], thresholds: Dict[str, float],
                     violations: int, final_obs_pred: float) -> Dict[str, Any]:
    """La parte de metadata.json que comparten las reservas interpretables de S3."""
    return {
        "objetivo": TARGET_NOTE, "peso": "ENRACCTS",
        "restriccion_monotona": {"variable": SCORE_FEATURE, "sentido": "decreciente", "violaciones_en_perfiles_de_validacion": violations},
        "vintages": {"entrenamiento": registry.vintage_list(frame, TRAIN), "validacion": registry.vintage_list(frame, VALIDATION),
                     "prueba": registry.vintage_list(frame, TEST), "modelo_final": registry.vintage_list(frame)},
        "calibracion": {"metodo": "Platt", "formula": "p_cal = sigmoid(a * logit(p) + b)", "a": platt[0], "b": platt[1], "ajustada_en": "validacion",
                        "obs_pred_modelo_final_en_muestra": final_obs_pred,
                        "modelo_final": "Reutiliza a y b del modelo de evaluación, como el S3 publicado."},
        "umbrales_riesgo": {**thresholds, "definicion": "Percentiles 50, 80 y 95 de la tasa predicha calibrada de esta reserva en entrenamiento, "
                            "ponderados por ENRACCTS. Bajo ≤ P50 < Medio ≤ P80 < Alto ≤ P95 < Crítico."},
        "metricas": {"validacion": metric_block(metrics, model_label, "Total").get("Total"),
                     "validacion_por_estrategia": metric_block(metrics, model_label, "STRATEGY"),
                     "validacion_por_edad": metric_block(metrics, model_label, "AGE_TAG"), "prueba": None, "nota": VALIDATION_NOTE},
        "base_sintetica": True,
    }


def save_s3_reserve(models_dir: Path, version: str, write_model: Callable[[Path], Any], metadata: Dict[str, Any], explanation: str) -> List[Path]:
    """Guarda una reserva de S3 en models/s3/<versión>/ sin publicarla (nunca toca actual.json).

    Parámetros:
        write_model: recibe la ruta de modelo.json y lo escribe.
        explanation: cómo se explica el modelo y qué parte de la interfaz lo soporta.
    """
    path = registry.version_dir(models_dir, "s3", version) / "modelo.json"
    write_model(path)
    full = {"rol": RESERVE_ROLE,
            "como_activar": f"Modelo de reserva, no publicado. Para usarlo, apunta models/s3/actual.json a {version} (o cárgalo con "
                            f"load_s3(models_dir, '{version}')). {explanation}",
            **metadata, "archivos": {"modelo": "modelo.json"}}
    return [path, registry.save_metadata(models_dir, "s3", version, full)]
