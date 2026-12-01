"""Tablas para personas: resultados de un lote, resumen de supervisión y explicaciones.

Solo reorganizan y cuentan cifras ya calculadas por los modelos y las reglas de
consistencia; no estiman nada nuevo. Las columnas llevan nombres en español.
"""

from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.consistency.rules import (
    CONFIDENCE_LEVELS, CONFIDENCE_NOT_APPLICABLE, STATUS_NOT_RISK, STATUS_OK, STATUS_OUT_S1, STATUS_OUT_S3,
)
from src.explain.profile import result_phrase
from src.explain.shap_values import VARIABLE_LABELS
from src.models.metrics import RISK_LEVELS
from src.strategy.s4 import comparison_phrase, suggestion_for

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
    Devuelve: SUMMARY_COLUMNS; todas las categorías aparecen, aunque tengan 0 perfiles. Las
    cuentas planeadas son opcionales: si ningún perfil de la categoría las trae, quedan vacías.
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
            # min_count=1: perfiles sin ninguna cuenta planeada quedan vacíos (no en cero, que sería un valor de relleno).
            accounts = g["cuentas_planeadas"].groupby(values).sum(min_count=1).reindex(categories, fill_value=0)
            for category in categories:
                rows.append({"Dimensión": dimension, "Grupo": group, "Indicador": indicator, "Categoría": category,
                             "Perfiles": int(counts[category]), "% de perfiles": 100 * counts[category] / len(g),
                             "Cuentas planeadas": float(accounts[category])})
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


# ===== Resultados de un lote =====
# Columna de apply_rules (o agregada aquí) → nombre para personas, en el orden del CSV.
RESULT_COLUMNS: Dict[str, str] = {
    "VINTAGE": "Vintage", "STRATEGY": "Estrategia", "STRATEGY_SEGMENT": "Segmento", "PRODUCT": "Producto", "CHANNEL": "Canal",
    "AGE_TAG": "Edad", "SCORE_TAG": "Score",
    "linea_promedio": "Línea promedio esperada", "cuentas_planeadas": "Cuentas planeadas", "monto_total": "Monto total esperado",
    "tasa_impago": "Tasa de impago esperada (fracción)", "nivel_riesgo": "Nivel de riesgo", "alerta": "Alerta de revisión",
    "confianza": "Confianza", "cuentas_similares": "Cuentas en perfiles similares", "estado": "Estado", "motivo": "Motivo",
    "sugerencia": "Estrategia sugerida (S4)", "motivo_sugerencia": "Motivo de la sugerencia", "frase": "Frase de lectura",
    "modelo_s1": "Modelo S1", "modelo_s3": "Modelo S3", "datos_sha256": "Versión de datos (SHA-256)", "horizonte_mob": "Horizonte (MOB)",
}
# Rangos de incertidumbre (Fase 4C, src/models/uncertainty.py): se agregan al final si el lote los trae.
RANGE_COLUMNS: Dict[str, str] = {
    "linea_rango_bajo": "Línea: rango bajo (5%)", "linea_rango_alto": "Línea: rango alto (95%)",
    "tasa_rango_bajo": "Tasa: rango bajo (5%, fracción)", "tasa_rango_alto": "Tasa: rango alto (95%, fracción)",
}


def results_table(results: pd.DataFrame, decision: pd.DataFrame) -> pd.DataFrame:
    """Resultados de un lote para personas: una fila por perfil, columnas RESULT_COLUMNS.

    Parámetros:
        results: lote evaluado (apply_rules).
        decision: decisión de S4 por perfil de comparación (decide; s4_sugerencia.csv).
    Agrega la sugerencia de S4 del perfil (suggestion_for) y la frase de lectura (result_phrase);
    las cifras se copian sin cambios. Si el lote trae los rangos (RANGE_COLUMNS), van al final.
    """
    out = results.reset_index(drop=True).copy()
    out[["sugerencia", "motivo_sugerencia"]] = suggestion_for(out, decision).to_numpy()
    out["frase"] = out.apply(result_phrase, axis=1)
    names = {**RESULT_COLUMNS, **{c: n for c, n in RANGE_COLUMNS.items() if c in out}}
    return out[list(names)].rename(columns=names)


# ===== Explicaciones =====
EXPLANATION_COLUMNS: Dict[str, str] = {
    "fila": "Fila del lote", "VINTAGE": "Vintage", "STRATEGY": "Estrategia", "STRATEGY_SEGMENT": "Segmento", "PRODUCT": "Producto",
    "CHANNEL": "Canal", "AGE_TAG": "Edad", "SCORE_TAG": "Score", "salida": "Salida", "etiqueta": "Característica",
    "valor": "Valor", "contribucion": "Contribución", "factor": "Factor sobre la línea (S1)", "direccion": "Dirección",
    "frase": "Frase de lectura",
}
OUTPUT_NAMES: Dict[str, str] = {"S1": "S1 · línea promedio", "S3": "S3 · tasa de impago"}


def explanations_table(factors: pd.DataFrame, note: str) -> pd.DataFrame:
    """Explicaciones por perfil para personas: una fila por perfil, salida y factor.

    Parámetros:
        factors: explain_profiles(...) (src/explain/profile.py).
        note: nota fija de no causalidad (shap_values.NOTE); va en cada fila.
    La contribución está en log de la línea (S1) o en logit sin calibrar (S3); el factor de S1
    es exp(contribución).
    """
    out = factors.copy()
    out["salida"] = out["salida"].map(OUTPUT_NAMES)
    out = out[list(EXPLANATION_COLUMNS)].rename(columns=EXPLANATION_COLUMNS)
    out["Nota"] = note
    return out


S4_COLUMNS: Dict[str, str] = {
    "PERFIL": "Perfil (producto | canal | edad)", "cohortes_champ": "Cohortes r.Reca champ", "cohortes_daria": "Cohortes DARIA 1.6",
    "tasa_champ": "Tasa observada r.Reca champ (fracción)", "tasa_daria": "Tasa observada DARIA 1.6 (fracción)",
    "diferencia_m1": "Diferencia DARIA − champ (método 1)", "ic_inferior": "Intervalo inferior", "ic_superior": "Intervalo superior",
    "diferencia_m2": "Diferencia predicha (método 2)", "sugerencia": "Estrategia sugerida", "motivo": "Motivo", "frase": "Frase de lectura",
}


def s4_table(decision: pd.DataFrame) -> pd.DataFrame:
    """Comparación de estrategias (S4) para personas: una fila por perfil, con su frase de lectura."""
    out = decision.reset_index(drop=True).copy()
    out["frase"] = out.apply(comparison_phrase, axis=1)
    return out[list(S4_COLUMNS)].rename(columns=S4_COLUMNS)
