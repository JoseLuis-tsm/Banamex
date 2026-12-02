"""Rangos de incertidumbre de S1 y S3 por perfil: bootstrap por vintage.

Cada réplica remuestrea con reemplazo las vintages con que se entrenó el modelo publicado y
lo vuelve a ajustar igual (S3: mismos hiperparámetros, rondas y calibración Platt; S1: la
misma tabla producto × score con su respaldo). El rango de un perfil son los percentiles 5 y
95 de sus réplicas.

Qué mide: cuánto cambiaría la estimación si el modelo se hubiera entrenado con otra muestra
de vintages (variabilidad del modelo entre vintages). No es un intervalo de la tasa que se
observará en un perfil concreto; así se explica en el glosario ("rango_estimacion").

Remuestrear vintages completas (y no filas) respeta que las cohortes de una misma vintage
se parecen entre sí. Semilla explícita para que el resultado se repita.
"""

from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb

from src.features.engineering import build_features, feature_columns
from src.models.baselines import RatioBaseline
from src.models.predict import platt_transform

RANGE_QUANTILES: Tuple[float, float] = (0.05, 0.95)


def vintage_multiplicity(vintages: List[int], rng: np.random.Generator) -> Dict[int, int]:
    """Cuántas veces sale cada vintage en una muestra con reemplazo del mismo tamaño."""
    drawn = rng.choice(vintages, size=len(vintages), replace=True)
    counts = pd.Series(drawn).value_counts()
    return {int(v): int(counts.get(v, 0)) for v in vintages}


def s3_replicas(train: pd.DataFrame, params: Dict, rounds: int, platt: Tuple[float, float], profiles: pd.DataFrame,
                n_replicas: int, seed: int) -> np.ndarray:
    """Tasa calibrada de cada perfil en cada réplica: arreglo (réplicas × perfiles).

    Parámetros:
        train: s3_modelado con las vintages del modelo publicado (variables, TASA_OVER30, ENRACCTS).
        params, rounds: hiperparámetros y rondas del metadata.json del S3 publicado.
        platt: (a, b) de la calibración publicada; p_cal = σ(a · logit(p) + b).
        profiles: perfiles a evaluar (las 7 dimensiones).
    Fórmula de la réplica r: peso de la cohorte c = ENRACCTS_c × k_r(vintage_c), con k_r las
    veces que salió su vintage en la muestra; una vintage que no salió pesa 0.
    """
    rng = np.random.default_rng(seed)
    vintages = sorted(int(v) for v in train["VINTAGE"].unique())
    x = xgb.DMatrix(build_features(profiles), feature_names=feature_columns())
    dtrain = xgb.DMatrix(train[feature_columns()], label=train["TASA_OVER30"], feature_names=feature_columns())
    a, b = platt
    out = np.empty((n_replicas, len(profiles)))
    for r in range(n_replicas):
        k = train["VINTAGE"].map(vintage_multiplicity(vintages, rng)).to_numpy(float)
        dtrain.set_weight(train["ENRACCTS"].to_numpy(float) * k)
        booster = xgb.train(params, dtrain, num_boost_round=rounds, verbose_eval=False)
        out[r] = platt_transform(booster.predict(x), a, b)
    return out


def s3_replicas_refit(train: pd.DataFrame, refit: Callable[[pd.DataFrame], Any], profiles: pd.DataFrame, n_replicas: int, seed: int) -> np.ndarray:
    """Como s3_replicas, para un S3 que no es XGBoost (scorecard o GLM): reajusta con las cohortes ponderadas.

    Fórmula de la réplica r: eventos y cuentas expuestas de la cohorte c se multiplican por k_r(vintage_c).
    `refit` recibe las cohortes y devuelve un S3 con predict_rate (src/models/refit.py).
    """
    rng = np.random.default_rng(seed)
    vintages = sorted(int(v) for v in train["VINTAGE"].unique())
    out = np.empty((n_replicas, len(profiles)))
    for r in range(n_replicas):
        k = train["VINTAGE"].map(vintage_multiplicity(vintages, rng)).to_numpy(float)
        weighted = train.assign(OVER30ACCTS=train["OVER30ACCTS"] * k, ENRACCTS=train["ENRACCTS"] * k)[k > 0]
        out[r] = refit(weighted).predict_rate(profiles)
    return out


def s1_replicas(train: pd.DataFrame, levels: List[List[str]], profiles: pd.DataFrame, n_replicas: int, seed: int) -> np.ndarray:
    """Línea de cada perfil en cada réplica de la tabla producto × score: arreglo (réplicas × perfiles).

    Fórmula de la réplica r: línea_g = Σ_c k_r(v_c)·CREDITLINESAMTS_c / Σ_c k_r(v_c)·ACCOUNTS_c en el grupo g,
    con el mismo respaldo jerárquico que el modelo publicado (producto, luego global).
    """
    rng = np.random.default_rng(seed)
    vintages = sorted(int(v) for v in train["VINTAGE"].unique())
    # La línea solo depende de las columnas de los niveles: se predice una vez por grupo distinto.
    keys = list(dict.fromkeys(c for level in levels for c in level))
    groups = profiles[keys].astype(str).drop_duplicates().reset_index(drop=True)
    position = pd.MultiIndex.from_frame(groups).get_indexer(pd.MultiIndex.from_frame(profiles[keys].astype(str)))
    out = np.empty((n_replicas, len(profiles)))
    for r in range(n_replicas):
        k = train["VINTAGE"].map(vintage_multiplicity(vintages, rng)).to_numpy(float)
        weighted = train.assign(CREDITLINESAMTS=train["CREDITLINESAMTS"] * k, ACCOUNTS=train["ACCOUNTS"] * k)[k > 0]
        out[r] = RatioBaseline(levels, "CREDITLINESAMTS", "ACCOUNTS").fit(weighted).predict(groups)[position]
    return out


def percentile_range(replicas: np.ndarray, quantiles: Tuple[float, float] = RANGE_QUANTILES) -> Tuple[np.ndarray, np.ndarray]:
    """Percentiles (bajo, alto) por perfil a lo largo de las réplicas."""
    lo, hi = np.quantile(replicas, quantiles, axis=0)
    return lo, hi


def inside_share(value: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Fracción de perfiles (con valor) cuyo valor publicado cae dentro de su rango."""
    ok = np.isfinite(value)
    return float(np.mean((value[ok] >= lo[ok]) & (value[ok] <= hi[ok]))) if ok.any() else float("nan")
