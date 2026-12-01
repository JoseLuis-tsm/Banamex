"""Variables del scorecard de S3 (reserva interpretable): todo por categorías.

- One-hot, con las categorías del catálogo, de estrategia, segmento, producto, canal, edad y mes
  de booking. Como en src/features/engineering.py, no se ajusta nada con los datos.
- El score con **codificación de termómetro** sobre la posición común 0–1 de su familia
  (catalog.score_position), con los cortes de los 8 rangos de Recalibration: t_k = k / 7, k = 1…7.
      x_k = 1 si posición ≥ t_k, si no 0
  Así el coeficiente β_k es el cambio en el logit al cruzar el corte k, y el efecto del score es
  decreciente si y solo si todo β_k ≤ 0. DARIA usa los mismos cortes, por eso hereda el efecto.
"""

from typing import Dict, List

import numpy as np
import pandas as pd

from src.data import catalog as cat
from src.features.engineering import ONE_HOT_SOURCES, one_hot_name

MONTH_COLUMN = "BOOKING_MONTH"
# Dimensiones en one-hot, en el orden de las columnas.
CATEGORIES: Dict[str, List[str]] = {**ONE_HOT_SOURCES, "AGE_TAG": cat.AGE_TAGS, MONTH_COLUMN: [str(m) for m in range(1, 13)]}
N_CUTS = len(cat.SCORES_BY_FAMILY[cat.RECALIBRATION]) - 1
CUTS: List[float] = [k / N_CUTS for k in range(1, N_CUTS + 1)]
TOLERANCE = 1e-9  # las posiciones son fracciones: evita que 3/7 < 3/7 por redondeo


def cut_name(cut: float) -> str:
    """Nombre de la columna de un corte del score, por ejemplo 'SCORE__POS_0.429'."""
    return f"SCORE__POS_{cut:.3f}"


SCORE_COLUMNS: List[str] = [cut_name(c) for c in CUTS]


def scorecard_columns() -> List[str]:
    """Lista fija y ordenada de las variables del scorecard."""
    return [one_hot_name(c, v) for c, values in CATEGORIES.items() for v in values] + SCORE_COLUMNS


def score_steps(position: float) -> List[str]:
    """Columnas del termómetro encendidas para una posición del score (0 a 1)."""
    return [name for name, cut in zip(SCORE_COLUMNS, CUTS) if position >= cut - TOLERANCE]


def build_scorecard_features(df: pd.DataFrame) -> pd.DataFrame:
    """Matriz del scorecard a partir de las 7 dimensiones de la cohorte.

    Parámetros:
        df: VINTAGE, STRATEGY, STRATEGY_SEGMENT, PRODUCT, CHANNEL, AGE_TAG y SCORE_TAG (nombres
            reales). Lanza ValueError si algún valor no está en el catálogo.
    Devuelve: DataFrame float con scorecard_columns(), mismo índice que df.
    """
    values = {c: df[c].astype(str) for c in CATEGORIES if c != MONTH_COLUMN}
    values[MONTH_COLUMN] = df["VINTAGE"].astype(int).map(cat.booking_month).astype(str)
    out: Dict[str, np.ndarray] = {}
    for column, categories in CATEGORIES.items():
        unknown = sorted(set(values[column]) - set(categories))
        if unknown:
            raise ValueError(f"{column} tiene valores fuera de catálogo: {unknown[:5]}")
        for category in categories:
            out[one_hot_name(column, category)] = (values[column] == category).to_numpy(dtype=float)
    family = values["STRATEGY"].map(cat.STRATEGY_FAMILY)
    position = np.array([cat.score_position(s, f) for s, f in zip(df["SCORE_TAG"].astype(str), family)], dtype=float)
    for name, cut in zip(SCORE_COLUMNS, CUTS):
        out[name] = (position >= cut - TOLERANCE).astype(float)
    return pd.DataFrame(out, index=df.index)[scorecard_columns()]
