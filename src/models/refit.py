"""Reajusta el S3 vigente con otros datos, sin buscar hiperparámetros de nuevo.

Lo usan S4 (dejar fuera una vintage a la vez) y los rangos de incertidumbre. Sirve para el modelo
publicado y para las reservas, así que activar una reserva no rompe esos pasos.
"""

from typing import Any, Dict

import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.features.engineering import feature_columns
from src.models.glm import LinearGLM
from src.models.predict import S3Model
from src.models.s3_training import dmatrix, expand_binomial
from src.models.scorecard import fit_scorecard
from src.models.tuning import train_booster


def refit_s3(metadata: Dict[str, Any], train: pd.DataFrame) -> S3Model:
    """S3 del mismo tipo, hiperparámetros y calibración que `metadata`, ajustado con `train`.

    Parámetros:
        metadata: metadata.json de una versión de S3 (xgboost, scorecard o glm).
        train: cohortes de modelado (dimensiones, variables, TASA_OVER30, OVER30ACCTS y ENRACCTS).
    """
    kind, hyper = metadata.get("tipo_modelo", "xgboost"), metadata["hiperparametros"]
    if kind == "xgboost":
        model = train_booster(hyper, dmatrix(train), num_rounds=int(metadata["rondas"]))
    elif kind == "scorecard":
        model, _ = fit_scorecard(train, float(hyper["C"]))
    elif kind == "glm":
        X, y, w = expand_binomial(train[feature_columns()].to_numpy(), train["OVER30ACCTS"].to_numpy(), train["ENRACCTS"].to_numpy())
        model = LinearGLM.from_sklearn(LogisticRegression(C=float(hyper["C"]), max_iter=5000).fit(X, y, sample_weight=w), feature_columns(), "logit")
    else:
        raise ValueError(f"Tipo de S3 desconocido: {kind!r}.")
    return S3Model(model, metadata)
