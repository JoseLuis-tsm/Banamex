"""Salud del modelo de S3: ¿sigue funcionando con las vintages nuevas?

Tres medidas por vintage, cada una con su estado (Estable, Revisar o Reentrenar):
- Calibración: tasa observada / tasa predicha en las cohortes ya maduras a 6 meses.
- Cambio en la mezcla: PSI de la mezcla de cuentas (producto, canal, edad y score) contra la
  del entrenamiento. No necesita el resultado, así que también aplica a vintages inmaduras.
- Perfiles raros: fracción de cuentas en combinaciones (familia, segmento, producto, canal)
  que el entrenamiento no tiene (fuera de dominio, src/consistency/rules.py).
El estado de la vintage es el peor de los tres. Si una medida no tiene datos suficientes,
sale "Sin evidencia suficiente" con su motivo (docs/especificacion.md §2.12), nunca un valor de relleno.

Solo reporta; no reentrena ni activa reservas.
"""

from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from src.consistency.rules import in_domain
from src.data import catalog as cat

STABLE = "Estable"
REVIEW = "Revisar"
RETRAIN = "Reentrenar o activar reserva"
NO_EVIDENCE = "Sin evidencia suficiente"
STATUSES: List[str] = [STABLE, REVIEW, RETRAIN, NO_EVIDENCE]
SEVERITY: Dict[str, int] = {STABLE: 0, REVIEW: 1, RETRAIN: 2}

MEASURES: Dict[str, str] = {"calibracion": "Calibración", "mezcla": "Cambio en la mezcla", "raros": "Perfiles raros"}
MIX_COLUMNS: List[str] = ["PRODUCT", "CHANNEL", "AGE_TAG", "SCORE_BIN"]
MIX_LABELS: Dict[str, str] = {"PRODUCT": "producto", "CHANNEL": "canal", "AGE_TAG": "edad", "SCORE_BIN": "score"}
SCORE_EDGES: List[float] = [0.0, 0.25, 0.5, 0.75, 1.0]
PSI_FLOOR = 1e-4  # participación mínima, para que log(0) no aparezca en el PSI


# ===== Medidas =====
def score_bin(df: pd.DataFrame) -> pd.Series:
    """Cuartil de la posición del score en su familia (0–0.25, …, 0.75–1).

    Por qué la posición y no el rango: Recalibration tiene 8 rangos y DARIA 9; la posición
    0–1 (la misma variable que usan los modelos) permite comparar las dos familias.
    """
    family = df["STRATEGY"].map(cat.STRATEGY_FAMILY)
    pos = [cat.score_position(s, f) for s, f in zip(df["SCORE_TAG"], family)]
    labels = [f"{a:.2f}–{b:.2f}" for a, b in zip(SCORE_EDGES[:-1], SCORE_EDGES[1:])]
    return pd.cut(pos, SCORE_EDGES, labels=labels, include_lowest=True).astype(str)


def psi(reference: pd.Series, current: pd.Series, floor: float = PSI_FLOOR) -> float:
    """Índice de estabilidad de la población entre dos mezclas (participaciones por categoría).

    Fórmula: PSI = Σ_c (a_c − e_c) · ln(a_c / e_c), con e_c = `reference` (entrenamiento) y
    a_c = `current` (vintage), sobre la unión de categorías; las participaciones menores a
    `floor` se suben a `floor` para que el logaritmo exista.
    """
    cats = reference.index.union(current.index)
    e = reference.reindex(cats, fill_value=0.0).clip(lower=floor).to_numpy(float)
    a = current.reindex(cats, fill_value=0.0).clip(lower=floor).to_numpy(float)
    return float(np.sum((a - e) * np.log(a / e)))


def shares(df: pd.DataFrame, column: str, weight: str = "ACCOUNTS") -> pd.Series:
    """Participación de cada categoría de `column` en el total de `weight`."""
    totals = df.groupby(column, observed=True)[weight].sum()
    return totals / totals.sum()


def mix_shift(reference: pd.DataFrame, recent: pd.DataFrame, columns: List[str] = MIX_COLUMNS) -> pd.DataFrame:
    """PSI por vintage de `recent` contra `reference`, en cada columna de mezcla.

    Parámetros:
        reference, recent: cohortes en MOB 0 con las dimensiones, SCORE_BIN y ACCOUNTS.
    Devuelve: VINTAGE, psi_<columna> por columna, psi_max y la columna con el PSI máximo.
    """
    ref = {c: shares(reference, c) for c in columns}
    rows = []
    for vintage, g in recent.groupby("VINTAGE"):
        row = {"VINTAGE": int(vintage), **{f"psi_{c}": psi(ref[c], shares(g, c)) for c in columns}}
        top = max(columns, key=lambda c: row[f"psi_{c}"])
        rows.append({**row, "psi_max": row[f"psi_{top}"], "psi_variable": top})
    return pd.DataFrame(rows)


def rare_share(recent: pd.DataFrame, keys: Set[Tuple[str, ...]]) -> pd.DataFrame:
    """Fracción de cuentas de cada vintage en combinaciones fuera de dominio.

    Fórmula: raros_v = Σ ACCOUNTS de las cohortes de v fuera de `keys` / Σ ACCOUNTS de v.
    También devuelve la estrategia con más cuentas raras (vacía si no hay), para el motivo.
    """
    out = recent.assign(_fuera=~in_domain(recent, keys))
    rare = out[out["_fuera"]]
    by_strategy = rare.groupby(["VINTAGE", "STRATEGY"], observed=True)["ACCOUNTS"].sum().reset_index()
    top = by_strategy.sort_values("ACCOUNTS", ascending=False, kind="mergesort").drop_duplicates("VINTAGE")
    table = pd.DataFrame({
        "cuentas": out.groupby("VINTAGE")["ACCOUNTS"].sum(),
        "cuentas_raras": rare.groupby("VINTAGE")["ACCOUNTS"].sum(),
    }).fillna(0.0)
    table["fraccion_raros"] = table["cuentas_raras"] / table["cuentas"]
    table["estrategia_raros"] = top.set_index("VINTAGE")["STRATEGY"].reindex(table.index).fillna("").astype(str)
    return table.reset_index()


def calibration_by_vintage(frame: pd.DataFrame, pred: str, by: Optional[str] = None) -> pd.DataFrame:
    """Tasa observada contra predicha por vintage (y por `by`, si se pide).

    Fórmula (por grupo g): observada = Σ OVER30ACCTS / Σ ENRACCTS;
    predicha = Σ ENRACCTS · p / Σ ENRACCTS; obs/pred = Σ OVER30ACCTS / Σ ENRACCTS · p,
    con p = frame[pred]. Es la misma razón observado/predicho del criterio de S3.
    """
    keys = ["VINTAGE"] + ([by] if by else [])
    d = frame.assign(_esperados=frame["ENRACCTS"] * frame[pred])
    g = d.groupby(keys, observed=True).agg(expuestas=("ENRACCTS", "sum"), eventos=("OVER30ACCTS", "sum"),
                                           esperados=("_esperados", "sum")).reset_index()
    g["tasa_observada"] = g["eventos"] / g["expuestas"]
    g["tasa_predicha"] = g["esperados"] / g["expuestas"]
    g["obs_pred"] = g["eventos"] / g["esperados"]
    return g


# ===== Estados =====
def calibration_status(obs_pred: float, exposed: float, thresholds: Dict) -> Tuple[str, str]:
    """Estado y motivo de la calibración de una vintage."""
    if not np.isfinite(exposed) or exposed < thresholds["min_expuestas"]:
        return NO_EVIDENCE, (f"menos de {thresholds['min_expuestas']:,} cuentas expuestas maduras"
                             if np.isfinite(exposed) and exposed > 0 else "la vintage aún no llega a 6 meses")
    lo, hi = thresholds["obs_pred_estable"]
    rlo, rhi = thresholds["obs_pred_revisar"]
    state = STABLE if lo <= obs_pred <= hi else REVIEW if rlo <= obs_pred <= rhi else RETRAIN
    return state, f"observado/predicho {obs_pred:.3f}"


def upper_status(value: float, review: float, retrain: float) -> str:
    """Estado para una medida en la que más es peor: < review Estable; ≤ retrain Revisar; si no, Reentrenar."""
    return STABLE if value < review else REVIEW if value <= retrain else RETRAIN


def worst(states: List[str]) -> str:
    """El peor estado entre los que tienen evidencia; Sin evidencia suficiente si ninguno la tiene."""
    known = [s for s in states if s in SEVERITY]
    return max(known, key=SEVERITY.get) if known else NO_EVIDENCE


def health_table(calibration: pd.DataFrame, mix: pd.DataFrame, rare: pd.DataFrame, vintages: List[int],
                 thresholds: Dict) -> pd.DataFrame:
    """Una fila por vintage: las tres medidas, su estado, el estado global y el motivo en frase.

    Parámetros:
        calibration: calibration_by_vintage(...) sin desglose (solo vintages maduras).
        mix: mix_shift(...); rare: rare_share(...).
        vintages: las vintages a reportar (las que siguen al entrenamiento).
        thresholds: bloque "monitoreo" de configs/config.json.
    """
    cal = calibration.set_index("VINTAGE")
    mix, rare = mix.set_index("VINTAGE"), rare.set_index("VINTAGE")
    rows = []
    for v in vintages:
        exposed = float(cal.at[v, "expuestas"]) if v in cal.index else float("nan")
        obs_pred = float(cal.at[v, "obs_pred"]) if v in cal.index else float("nan")
        s_cal, why_cal = calibration_status(obs_pred, exposed, thresholds)
        p, var = float(mix.at[v, "psi_max"]), mix.at[v, "psi_variable"]
        s_mix = upper_status(p, thresholds["psi_revisar"], thresholds["psi_reentrenar"])
        r = float(rare.at[v, "fraccion_raros"])
        s_rare = upper_status(r, thresholds["raros_revisar"], thresholds["raros_reentrenar"])
        main = rare.at[v, "estrategia_raros"]
        state = worst([s_cal, s_mix, s_rare])
        reason = (f"Calibración: {why_cal} ({s_cal}). Mezcla: PSI máximo {p:.3f}, en {MIX_LABELS[var]} ({s_mix}). "
                  f"Perfiles raros: {r:.1%} de las cuentas en combinaciones sin historia"
                  + (f", sobre todo de {main}" if main else "") + f" ({s_rare}).")
        rows.append({"VINTAGE": v, "expuestas_maduras": exposed, "obs_pred": obs_pred, "estado_calibracion": s_cal,
                     "psi_max": p, "psi_variable": MIX_LABELS[var], "estado_mezcla": s_mix,
                     "fraccion_raros": r, "estrategia_raros": main, "estado_raros": s_rare, "estado": state,
                     "motivo": reason})
    return pd.DataFrame(rows)
