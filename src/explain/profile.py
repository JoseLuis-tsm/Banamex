"""Explicación de perfiles para la interfaz: factores, referencias de la línea y frase del resultado.

Reúne por perfil las piezas de la Fase 3 (s1_factors, shap_values y phrases); no calcula nada
nuevo. Lo usan la ficha de un perfil (src/viz/profile.py), la exportación de explicaciones
(src/export/tables.py) y la app (Fase 4).

Cada factor es una fila con: salida (S1 o S3), variable, etiqueta, valor, contribución (en log
para S1, en logit sin calibrar para S3), factor multiplicativo (solo S1: exp(contribución)),
dirección ("sube" o "baja") y su frase de lectura.
"""

from typing import Dict, List

import numpy as np
import pandas as pd

from src.data import catalog as cat
from src.explain import phrases as s3_phrases
from src.explain import s1_factors
from src.explain.shap_values import VARIABLE_LABELS, VARIABLES, shap_by_variable, variable_values
from src.features.engineering import build_features

OUTPUT_S1 = "S1"
OUTPUT_S3 = "S3"
FACTOR_COLUMNS: List[str] = ["salida", "variable", "etiqueta", "valor", "contribucion", "factor", "direccion", "frase"]


def _rows(output: str, up: List[str], down: List[str], phrases: Dict[str, object],
          contrib: pd.Series, values: pd.Series) -> List[dict]:
    """Une cada variable con su frase. `up`/`down` van en el mismo orden que phrases["suben"/"bajan"]."""
    rows = []
    for direction, variables, texts in (("sube", up, phrases["suben"]), ("baja", down, phrases["bajan"])):
        if len(variables) != len(texts):
            raise ValueError(f"{output}: {len(variables)} variables y {len(texts)} frases ({direction}).")
        for var, text in zip(variables, texts):
            c = float(contrib[var])
            rows.append({"salida": output, "variable": var, "etiqueta": VARIABLE_LABELS[var], "valor": values[var],
                         "contribucion": c, "factor": float(np.exp(c)) if output == OUTPUT_S1 else np.nan,
                         "direccion": direction, "frase": text})
    return rows


def s1_factors_of(contrib: pd.Series, values: pd.Series) -> List[dict]:
    """Factores de S1 de un perfil: producto y score con factor distinto de 1 (mismo criterio que sus frases)."""
    used = [v for v in s1_factors.S1_VARIABLES if abs(float(contrib[v])) > s1_factors.MIN_FACTOR_GAP]
    up = [v for v in used if contrib[v] > 0]
    down = [v for v in used if contrib[v] < 0]
    return _rows(OUTPUT_S1, up, down, s1_factors.reading_phrases(contrib, values), contrib, values)


def s3_factors_of(contrib: pd.Series, values: pd.Series) -> List[dict]:
    """Factores de S3 de un perfil: los que más suben y más bajan la tasa (phrases.top_factors)."""
    top = s3_phrases.top_factors(contrib)
    return _rows(OUTPUT_S3, top["suben"], top["bajan"], s3_phrases.reading_phrases(contrib, values), contrib, values)


def line_references(s1_model, profiles: pd.DataFrame) -> pd.DataFrame:
    """Línea del perfil junto a la de su producto y la global, desde la descomposición exacta de S1.

    Fórmulas (s1_factors.decompose): g = exp(VALOR_BASE) es la línea promedio global;
    r_p = exp(VALOR_BASE + contribución del producto) la del producto; la estimada es
    exp(SALIDA_LOG). Si el producto no se vio en entrenamiento, r_p = g.
    Devuelve: linea_global, linea_producto y linea_estimada, mismo índice que profiles.
    """
    dec = s1_factors.decompose(s1_model, profiles)
    return pd.DataFrame({
        "linea_global": np.exp(dec["VALOR_BASE"]),
        "linea_producto": np.exp(dec["VALOR_BASE"] + dec["PRODUCT"]),
        "linea_estimada": np.exp(dec[s1_factors.SALIDA_LOG]),
    }, index=profiles.index)


def explain_profiles(profiles: pd.DataFrame, s1_model, s3_booster, with_line: np.ndarray, with_rate: np.ndarray) -> pd.DataFrame:
    """Factores de S1 y S3 de un lote, en formato largo (una fila por perfil, salida y factor).

    Parámetros:
        profiles: perfiles con las 7 dimensiones de la llave (cat.COHORT_COLUMNS).
        s1_model: el modelo publicado de S1 (RatioBaseline, load_s1(...).model).
        s3_booster: el booster publicado de S3 (load_s3(...).booster).
        with_line, with_rate: qué perfiles tienen línea y tasa (salida de apply_rules); los
            demás no se explican en esa salida.
    Devuelve: fila (posición en profiles), las 7 dimensiones y FACTOR_COLUMNS.
    """
    profiles = profiles.reset_index(drop=True)
    # Listas de diccionarios en vez de .loc por fila: mismo resultado, mucho más rápido en lotes grandes.
    values = variable_values(profiles).to_dict(orient="records")
    rows: List[dict] = []
    s1_idx = np.flatnonzero(np.asarray(with_line, dtype=bool))
    if len(s1_idx):
        dec = s1_factors.decompose(s1_model, profiles.iloc[s1_idx])
        for i, contrib in zip(s1_idx, dec[VARIABLES].to_dict(orient="records")):
            rows += [{"fila": i, **r} for r in s1_factors_of(contrib, values[i])]
    s3_idx = np.flatnonzero(np.asarray(with_rate, dtype=bool))
    if len(s3_idx):
        grouped = shap_by_variable(s3_booster, build_features(profiles.iloc[s3_idx][cat.COHORT_COLUMNS]))
        for i, contrib in zip(s3_idx, grouped[VARIABLES].to_dict(orient="records")):
            rows += [{"fila": i, **r} for r in s3_factors_of(contrib, values[i])]
    factors = pd.DataFrame(rows, columns=["fila"] + FACTOR_COLUMNS)
    keys = profiles[cat.COHORT_COLUMNS].iloc[factors["fila"].to_numpy()].reset_index(drop=True)
    out = pd.concat([factors[["fila"]], keys, factors[FACTOR_COLUMNS]], axis=1)
    return out.sort_values(["fila", "salida"], kind="mergesort").reset_index(drop=True)


def _text(value) -> str:
    """Texto de una celda; vacío si es nulo (al leer un CSV, las celdas vacías llegan como NaN)."""
    return "" if pd.isna(value) else str(value)


def result_phrase(row: pd.Series) -> str:
    """Frase de lectura del resultado de un perfil (fila de apply_rules), por plantilla.

    Ejemplo: "Línea promedio esperada de 37,681; con 17 cuentas, el monto total esperado es
    640,577. Tasa de impago esperada a 6 meses de 6.3%: riesgo Bajo, confianza Alta."
    """
    parts = []
    line = row.get("linea_promedio")
    if pd.notna(line):
        text = f"Línea promedio esperada de {line:,.0f}"
        if pd.notna(row.get("monto_total")):
            text += f"; con {row['cuentas_planeadas']:,.0f} cuentas, el monto total esperado es {row['monto_total']:,.0f}"
        parts.append(text + ".")
    rate = row.get("tasa_impago")
    if pd.notna(rate):
        parts.append(f"Tasa de impago esperada a {int(row['horizonte_mob'])} meses de {rate:.1%}: "
                     f"riesgo {row['nivel_riesgo']}, confianza {row['confianza']}.")
    reason = _text(row.get("motivo"))
    if reason:
        parts.append(f"{_text(row['estado']).capitalize()}: {reason}.")
    alert = _text(row.get("alerta"))
    if alert:
        parts.append(alert)
    return " ".join(parts)
