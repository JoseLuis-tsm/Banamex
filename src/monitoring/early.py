"""Lectura temprana: ¿cómo van las vintages que todavía no llegan a 6 meses?

Para una vintage inmadura v con último MOB m, y cada estrategia:
    observado_v = Σ OVER30ACCTS de sus cohortes en MOB m
    esperado_v  = Σ ENRACCTS_c · tasa_ref(grupo_c, m), con tasa_ref la tasa acumulada de
                  Over30 en MOB m del mismo grupo producto × score en las vintages maduras de
                  la estrategia
    O/E_v       = observado_v / esperado_v
Es decir: cuánto impago lleva la vintage contra lo que llevaban a su misma edad los perfiles
parecidos del pasado, con su propia mezcla (estandarización indirecta). Solo se comparan las
cohortes con grupo de referencia; la cobertura dice qué fracción de cuentas expuestas entró.

Por qué producto × score (la agrupación de las líneas base de S1 y S3) y no el perfil
completo: por perfil completo las cohortes en MOB 1–5 son muy chicas (mediana de 10 cuentas
expuestas, 47% sin ningún Over30 en r.Reca champ, MOB 5), y el O/E de las propias vintages
maduras salía sesgado hacia arriba (1.05 a 1.11). Con producto × score queda alrededor de 1.

Rango habitual: el mismo O/E calculado para cada vintage madura contra las demás maduras
(dejando fuera a ella misma), percentiles 5 a 95. Lectura:
    O/E > p95 → "Por encima de lo habitual"; O/E < p5 → "Por debajo de lo habitual"; si no, "En línea".
Sin datos suficientes, la lectura es "Sin evidencia suficiente" con su motivo; DARIA 2.0 es
"No evaluable en riesgo" (docs/especificacion.md §2.12). No afirma causas.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.data import catalog as cat
from src.monitoring.health import NO_EVIDENCE

PROFILE: List[str] = ["PRODUCT", "SCORE_TAG"]  # grupo de referencia (ver el docstring)
ABOVE = "Por encima de lo habitual"
IN_LINE = "En línea con lo habitual"
BELOW = "Por debajo de lo habitual"
NOT_EVALUABLE = "No evaluable en riesgo"
READINGS: List[str] = [ABOVE, IN_LINE, BELOW, NO_EVIDENCE, NOT_EVALUABLE]
BAND = (0.05, 0.95)


def actual_vs_expected(cohorts: pd.DataFrame, reference: pd.DataFrame) -> Dict[str, float]:
    """O/E de un conjunto de cohortes (un MOB) contra las cohortes de referencia (el mismo MOB).

    Devuelve: observado, esperado, O/E (NaN si no hay impago esperado), expuestas y cobertura
    (fracción de ENRACCTS con grupo de referencia).
    """
    ref = reference.groupby(PROFILE, observed=True)[["OVER30ACCTS", "ENRACCTS"]].sum()
    ref_rate = (ref["OVER30ACCTS"] / ref["ENRACCTS"]).rename("tasa_ref")
    d = cohorts.join(ref_rate, on=PROFILE)
    matched = d["tasa_ref"].notna() & (d["ENRACCTS"] > 0)
    exposed = float(d["ENRACCTS"].sum())
    observed = float(d.loc[matched, "OVER30ACCTS"].sum())
    expected = float((d.loc[matched, "ENRACCTS"] * d.loc[matched, "tasa_ref"]).sum())
    return {"observado": observed, "esperado": expected, "oe": observed / expected if expected > 0 else np.nan,
            "expuestas": exposed, "cobertura": float(d.loc[matched, "ENRACCTS"].sum()) / exposed if exposed > 0 else 0.0}


def usual_band(at_mob: pd.DataFrame, mature: List[int], band: Tuple[float, float] = BAND) -> Tuple[float, float, int]:
    """Rango habitual del O/E: cada vintage madura contra las demás maduras (sin ella), percentiles `band`.

    Parámetros:
        at_mob: cohortes de UNA estrategia en un MOB, con VINTAGE.
        mature: vintages maduras que sirven de referencia.
    Devuelve: (p_bajo, p_alto, número de vintages maduras con O/E definido).
    """
    values = []
    for u in mature:
        own = at_mob[at_mob["VINTAGE"] == u]
        others = at_mob[at_mob["VINTAGE"].isin(mature) & (at_mob["VINTAGE"] != u)]
        if own.empty or others.empty:
            continue
        oe = actual_vs_expected(own, others)["oe"]
        if np.isfinite(oe):
            values.append(oe)
    if not values:
        return np.nan, np.nan, 0
    lo, hi = np.quantile(values, band)
    return float(lo), float(hi), len(values)


def reading(oe: float, lo: float, hi: float) -> str:
    """Lectura del O/E contra su rango habitual."""
    return ABOVE if oe > hi else BELOW if oe < lo else IN_LINE


def early_reading(base: pd.DataFrame, vintages: List[int], mature: List[int], thresholds: Dict,
                  cutoff: int = cat.VINTAGE_MAX) -> pd.DataFrame:
    """Lectura temprana por vintage inmadura y estrategia.

    Parámetros:
        base: cohortes de la base (dimensiones, MOB, ENRACCTS, OVER30ACCTS), al menos hasta MOB 5.
        vintages: vintages inmaduras a leer; mature: vintages maduras de referencia.
        thresholds: bloque "monitoreo" (min_expuestas, min_vintages_referencia).
    Devuelve: una fila por (vintage, estrategia) con MOB, O/E, rango habitual, lectura y motivo.
    """
    rows = []
    for v in vintages:
        m = cat.max_mob(v, cutoff)
        for strategy in sorted(base.loc[base["VINTAGE"] == v, "STRATEGY"].unique()):
            row = {"VINTAGE": v, "STRATEGY": strategy, "MOB": m, "observado": np.nan, "esperado": np.nan, "oe": np.nan,
                   "rango_bajo": np.nan, "rango_alto": np.nan, "expuestas": np.nan, "cobertura": np.nan}
            state, why = _evaluate(base, v, m, strategy, mature, thresholds, row)
            rows.append({**row, "lectura": state, "motivo": why})
    return pd.DataFrame(rows)


def _evaluate(base: pd.DataFrame, v: int, m: int, strategy: str, mature: List[int], thresholds: Dict,
              row: Dict) -> Tuple[str, str]:
    """Llena `row` con las cifras de (v, estrategia) y devuelve (lectura, motivo)."""
    if strategy in cat.NOT_RISK_EVALUABLE:
        return NOT_EVALUABLE, f"{strategy} solo tiene MOB 0 y 1: sin desempeño de riesgo comparable"
    if m < 1:
        return NO_EVIDENCE, "la vintage está en su mes de apertura (MOB 0): todavía no puede haber Over30"
    s = base[(base["STRATEGY"] == strategy) & (base["MOB"] == m)]
    ref_vintages = [u for u in mature if u in set(s["VINTAGE"])]
    if len(ref_vintages) < thresholds["min_vintages_referencia"]:
        return NO_EVIDENCE, (f"solo {len(ref_vintages)} vintages maduras de {strategy} como referencia "
                             f"(se piden {thresholds['min_vintages_referencia']})")
    result = actual_vs_expected(s[s["VINTAGE"] == v], s[s["VINTAGE"].isin(ref_vintages)])
    row.update({k: result[k] for k in ("observado", "esperado", "oe", "expuestas", "cobertura")})
    if result["expuestas"] < thresholds["min_expuestas"]:
        return NO_EVIDENCE, f"menos de {thresholds['min_expuestas']:,} cuentas expuestas en MOB {m}"
    if not np.isfinite(result["oe"]):
        return NO_EVIDENCE, f"los perfiles de referencia no tenían impago en MOB {m}"
    lo, hi, n = usual_band(s, ref_vintages)
    if n < thresholds["min_vintages_referencia"]:
        return NO_EVIDENCE, f"el rango habitual solo se pudo calcular con {n} vintages"
    row.update({"rango_bajo": lo, "rango_alto": hi})
    state = reading(result["oe"], lo, hi)
    return state, (f"En MOB {m}, lleva {result['oe']:.2f} veces el Over30 que tenían a esa edad los mismos productos y scores en "
                   f"{len(ref_vintages)} vintages maduras de {strategy} (rango habitual {lo:.2f} a {hi:.2f}; "
                   f"{result['cobertura']:.0%} de las cuentas expuestas con referencia).")


def coverage_note(table: pd.DataFrame) -> Optional[str]:
    """Aviso si alguna lectura se hizo con menos del 90% de las cuentas expuestas con referencia."""
    low = table[table["cobertura"] < 0.9]
    if low.empty:
        return None
    return "Cobertura menor a 90% en: " + ", ".join(f"{r.VINTAGE} {r.STRATEGY} ({r.cobertura:.0%})" for r in low.itertuples())
