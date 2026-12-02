"""Scorecard de S3: regresión logística por categorías, con su tabla de puntos.

    η = β₀ + Σ βⱼ·xⱼ                         (variables de src/features/scorecard.py)
    tasa = σ(a · η + b)                       (a y b: calibración de Platt de la reserva)
    puntos = −(a · η + b) · 20 / ln 2         (20 puntos más duplican las posibilidades de no impago)
Posibilidades de no impago = (1 − tasa) / tasa = e^(−(a·η + b)) = 2^(puntos / 20).
"""

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.data import catalog as cat
from src.explain.shap_values import VARIABLE_LABELS
from src.features.engineering import one_hot_name
from src.features.scorecard import CATEGORIES, SCORE_COLUMNS, build_scorecard_features, score_steps, scorecard_columns
from src.models.glm import LinearGLM
from src.models.s3_training import expand_binomial

POINTS_TO_DOUBLE = 20
FACTOR = POINTS_TO_DOUBLE / np.log(2)
BASE = "Puntos base"


def fit_scorecard(frame: pd.DataFrame, c: float) -> Tuple[LinearGLM, List[str]]:
    """Ajusta la logística con regularización C y fusiona los cortes del score que suban la tasa.

    Parámetros:
        frame: las 7 dimensiones, OVER30ACCTS y ENRACCTS; c: regularización (más chica, más fuerte).
    Cómo: si algún β_k del termómetro es positivo (la tasa sube al subir el score), quita el corte
    de β_k más grande, que une ese rango con el anterior, y vuelve a ajustar, hasta que ninguno
    sea positivo.
    Devuelve: (modelo, cortes fusionados).
    """
    features = build_scorecard_features(frame)
    columns, merged = scorecard_columns(), []
    while True:
        X, y, w = expand_binomial(features[columns].to_numpy(), frame["OVER30ACCTS"].to_numpy(), frame["ENRACCTS"].to_numpy())
        model = LinearGLM.from_sklearn(LogisticRegression(C=c, max_iter=5000).fit(X, y, sample_weight=w), columns, "logit")
        rising = {k: model.coef[k] for k in SCORE_COLUMNS if model.coef.get(k, 0.0) > 0}
        if not rising:
            return model, merged
        worst = max(rising, key=rising.get)
        columns = [k for k in columns if k != worst]
        merged.append(worst)


def points_table(model: LinearGLM, a: float, b: float, history: pd.DataFrame) -> pd.DataFrame:
    """Tabla de puntos: cuánto suma cada categoría. El total de un perfil es la base más una fila por variable.

    Parámetros:
        model: scorecard ajustado; a, b: calibración de Platt; history: cohortes con que se ajustó.
    Fórmulas: puntos base = −(a·β₀ + b)·20/ln 2; puntos de una categoría = −a·β·20/ln 2; puntos de
    un rango de score = −a·(Σ β_k de los cortes que cruza)·20/ln 2.
    Las categorías sin historia lo dicen: su coeficiente es 0, no una estimación.
    """
    rows: List[Dict[str, Any]] = [{"variable": BASE, "familia": "", "valor": "", "coeficiente": model.intercept,
                                   "puntos": -(a * model.intercept + b) * FACTOR, "con_historia": True}]
    features = build_scorecard_features(history)
    for column, values in CATEGORIES.items():
        for value in values:
            name = one_hot_name(column, value)
            beta = model.coef[name]
            rows.append({"variable": VARIABLE_LABELS[column], "familia": "", "valor": value, "coeficiente": beta, "puntos": -a * beta * FACTOR,
                         "con_historia": bool(features[name].any())})
    seen = set(zip(history["STRATEGY"].map(cat.STRATEGY_FAMILY), history["SCORE_TAG"]))
    for family, scores in cat.SCORES_BY_FAMILY.items():
        for score in scores:
            beta = sum(model.coef.get(k, 0.0) for k in score_steps(cat.score_position(score, family)))
            rows.append({"variable": VARIABLE_LABELS["SCORE_TAG"], "familia": family, "valor": score, "coeficiente": beta, "puntos": -a * beta * FACTOR,
                         "con_historia": (family, score) in seen})
    return pd.DataFrame(rows)


def points_from_table(table: pd.DataFrame, profiles: pd.DataFrame) -> np.ndarray:
    """Puntos de cada perfil sumando las filas de la tabla, como lo haría una persona."""
    lookup = table.set_index(["variable", "familia", "valor"])["puntos"].to_dict()
    family = profiles["STRATEGY"].map(cat.STRATEGY_FAMILY)
    total = np.full(len(profiles), lookup[(BASE, "", "")])
    for column in CATEGORIES:
        values = profiles["VINTAGE"].astype(int).map(cat.booking_month).astype(str) if column == "BOOKING_MONTH" else profiles[column].astype(str)
        total += np.array([lookup[(VARIABLE_LABELS[column], "", v)] for v in values])
    return total + np.array([lookup[(VARIABLE_LABELS["SCORE_TAG"], f, s)] for f, s in zip(family, profiles["SCORE_TAG"])])


def rate_from_points(points: np.ndarray) -> np.ndarray:
    """Tasa que corresponde a unos puntos: 1 / (1 + 2^(puntos / 20))."""
    return 1 / (1 + 2 ** (np.asarray(points, dtype=float) / POINTS_TO_DOUBLE))
