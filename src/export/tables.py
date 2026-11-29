"""Tablas para personas a partir de un lote ya evaluado (salida de apply_rules).

Solo reorganizan y cuentan cifras ya calculadas por los modelos y las reglas de
consistencia; no estiman nada nuevo. Las columnas llevan nombres en español.
"""

from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.consistency.rules import (
    CONFIDENCE_LEVELS, CONFIDENCE_NOT_APPLICABLE, STATUS_NOT_RISK, STATUS_OK, STATUS_OUT_S1, STATUS_OUT_S3,
)
from src.explain.shap_values import VARIABLE_LABELS
from src.models.metrics import RISK_LEVELS

NO_RATE = "Sin tasa"
WITH_ALERT = "Con alerta"
WITHOUT_ALERT = "Sin alerta"
TOTAL = "Total"

# Indicador → (columna de apply_rules, categorías en el orden en que se muestran).
INDICATORS: Dict[str, Tuple[str, List[str]]] = {
    "Nivel de riesgo": ("nivel_riesgo", RISK_LEVELS + [NO_RATE]),
    "Confianza": ("confianza", CONFIDENCE_LEVELS + [CONFIDENCE_NOT_APPLICABLE]),
    "Estado": ("estado", [STATUS_OK, STATUS_NOT_RISK, STATUS_OUT_S3, STATUS_OUT_S1]),
    "Alerta de revisión": ("alerta", [WITH_ALERT, WITHOUT_ALERT]),
}
# Dimensiones por las que se puede desglosar el resumen.
BREAKDOWNS: List[str] = ["STRATEGY", "PRODUCT", "CHANNEL", "AGE_TAG"]
SUMMARY_COLUMNS: List[str] = ["Dimensión", "Grupo", "Indicador", "Categoría", "Perfiles", "% de perfiles", "Cuentas planeadas"]


def indicator_values(results: pd.DataFrame, indicator: str) -> pd.Series:
    """Categoría de cada perfil en un indicador. El nivel vacío es "Sin tasa"; la alerta, con o sin.

    Lanza ValueError si aparece una categoría que el indicador no conoce: el resumen debe
    cubrir todas las filas.
    """
    column, categories = INDICATORS[indicator]
    if indicator == "Alerta de revisión":
        values = results[column].fillna("").astype(str).ne("").map({True: WITH_ALERT, False: WITHOUT_ALERT})
    else:
        values = results[column].astype(object).where(results[column].notna(), NO_RATE)
    unknown = sorted(set(values) - set(categories))
    if unknown:
        raise ValueError(f"{indicator}: categorías desconocidas {unknown}")
    return values


def supervision_summary(results: pd.DataFrame, by: Optional[str] = None) -> pd.DataFrame:
    """Conteos y porcentajes de perfiles por nivel de riesgo, confianza, estado y alerta.

    Parámetros:
        results: lote evaluado (apply_rules), con cuentas_planeadas.
        by: None para el total del lote, o una de BREAKDOWNS para desglosar por ella.
    Fórmula: % de perfiles = perfiles de la categoría / perfiles del grupo × 100.
    Devuelve: SUMMARY_COLUMNS; todas las categorías aparecen, aunque tengan 0 perfiles.
    """
    if by is None:
        groups = [(TOTAL, "Todos", results)]
    elif by in BREAKDOWNS:
        groups = [(VARIABLE_LABELS[by], str(value), g) for value, g in results.groupby(by, sort=True)]
    else:
        raise ValueError(f"Desglose no disponible: {by!r}. Opciones: {', '.join(BREAKDOWNS)}")
    rows = []
    for dimension, group, g in groups:
        for indicator, (_, categories) in INDICATORS.items():
            values = indicator_values(g, indicator)
            counts = values.value_counts().reindex(categories, fill_value=0)
            accounts = g["cuentas_planeadas"].groupby(values).sum().reindex(categories, fill_value=0)
            for category in categories:
                rows.append({"Dimensión": dimension, "Grupo": group, "Indicador": indicator, "Categoría": category,
                             "Perfiles": int(counts[category]), "% de perfiles": 100 * counts[category] / len(g),
                             "Cuentas planeadas": float(accounts[category])})
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
