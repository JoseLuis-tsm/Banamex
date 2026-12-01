"""Cifras y frases del reporte ejecutivo de un lote (Fase 4C).

- key_numbers y tiles: las cifras clave y su texto (perfiles, crédito total, tasa del lote,
  alertas, sugerencias de S4, salud del modelo y lectura temprana).
- decision_for: las comparaciones de S4 que corresponden a los perfiles del lote.
- group_table y level_shares: el lote agregado por grupo y por nivel de riesgo.
- findings: las frases de «lo que hay que saber», por plantilla.
No estima nada: suma y promedia cifras ya calculadas (summarize_mix y las tablas de origen).
La página se arma en src/viz/report_page.py y sus gráficas en src/viz/report_charts.py.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.explain.shap_values import VARIABLE_LABELS
from src.models.metrics import RISK_LEVELS
from src.monitoring.early import ABOVE, BELOW, IN_LINE
from src.monitoring.health import RETRAIN, REVIEW, STABLE
from src.strategy.portfolio import NO_RATE, PER, summarize_mix
from src.strategy.s4 import CHALLENGER, CHAMPION, NO_CONCLUSIVE, profile_id, suggestion_for


NO_HEALTH = "El monitoreo del modelo todavía no se ha calculado (01_monitoreo_modelo.py)."
NO_EARLY = "La lectura temprana todavía no se ha calculado (03_lectura_temprana.py)."
NO_ACCOUNTS = "El lote no trae cuentas planeadas."
NO_DATA = "Sin dato"

# Dimensiones por las que el reporte desglosa el lote, en el orden de las pestañas.
DIMENSIONS: Dict[str, str] = {c: VARIABLE_LABELS[c] for c in ("PRODUCT", "CHANNEL", "AGE_TAG", "STRATEGY", "STRATEGY_SEGMENT")}


# ===== 1. Formato =====
def money(value: float, short: bool = False) -> str:
    """Monto con separador de miles; `short` lo da en millones si llega a un millón. Vacío: "Sin dato"."""
    if value is None or not np.isfinite(value):
        return NO_DATA
    if short and value >= 1e6:
        return f"${value / 1e6:,.0f} millones" if value >= 1e7 else f"${value / 1e6:,.1f} millones"
    return f"${value:,.0f}"


def count_text(value: float, singular: str, plural: str) -> str:
    """"1 perfil", "1,893 perfiles": la cifra con la palabra que le corresponde."""
    return f"{value:,.0f} {singular if value == 1 else plural}"


def has_alert(batch: pd.DataFrame) -> pd.Series:
    """True en los perfiles con alerta de revisión."""
    return batch["alerta"].fillna("").astype(str) != ""


# ===== 2. Cifras clave =====
def decision_for(batch: pd.DataFrame, decision: pd.DataFrame) -> pd.DataFrame:
    """Filas de S4 (s4_sugerencia) de los perfiles de comparación (producto, canal y edad) que están en el lote."""
    return decision[decision["PERFIL"].isin(set(profile_id(batch)))].reset_index(drop=True)


def key_numbers(batch: pd.DataFrame, decision: pd.DataFrame, health: Optional[pd.DataFrame],
                early: Optional[pd.DataFrame]) -> Dict[str, float]:
    """Cifras clave del reporte, cada una de su tabla de origen.

    Parámetros:
        batch: lote evaluado (apply_rules, con cuentas planeadas); decision: s4_sugerencia, ya
        filtrada a los perfiles del lote (decision_for); health: salud_modelo (01);
        early: lectura_temprana (03). None si esa fuente no está: sus cifras no se incluyen y su
        tarjeta lo dice.
    """
    mix = summarize_mix(batch)
    return {
        **mix,
        "alertas": float(has_alert(batch).sum()),
        "fraccion_con_tasa": mix["cuentas_con_tasa"] / mix["cuentas_planeadas"] if mix["cuentas_planeadas"] > 0 else np.nan,
        "s4_champ": float((decision["sugerencia"] == CHAMPION).sum()),
        "s4_daria": float((decision["sugerencia"] == CHALLENGER).sum()),
        "s4_sin_diferencia": float((decision["sugerencia"] == NO_CONCLUSIVE).sum()),
        "s4_perfiles": float(len(decision)),
        **(_health_numbers(health) if health is not None else {}),
        **({f"temprana_{k}": float((early["lectura"] == s).sum()) for k, s in (("encima", ABOVE), ("linea", IN_LINE), ("debajo", BELOW))}
           if early is not None else {}),
    }


def _health_numbers(health: pd.DataFrame) -> Dict[str, float]:
    """Cifras de la salud del modelo: la última vintage, los conteos por estado y qué modelo se midió."""
    last = health.sort_values("VINTAGE").iloc[-1]
    return {
        "salud_ultima_vintage": float(last["VINTAGE"]),
        "salud_ultimo_estado": last["estado"],
        **{f"salud_{k}": float((health["estado"] == s).sum()) for k, s in (("estable", STABLE), ("revisar", REVIEW), ("reentrenar", RETRAIN))},
        "salud_vintages": float(len(health)),
        "salud_modelo": str(last["modelo_monitoreado"]), "salud_entrenado_hasta": float(last["entrenado_hasta"]),
    }


def tiles(n: Dict[str, float]) -> List[Tuple[str, str, str]]:
    """Tarjetas (título, cifra, nota) en español llano a partir de key_numbers."""
    planned = n["cuentas_planeadas"] > 0  # False también si es NaN
    rate = (f"{n['tasa_mezcla']:.1%}", f"De cada {PER:,} cuentas expuestas, alrededor de {n['over30_por_1000']:,.0f} en Over30. "
            + (f"Describe el {n['fraccion_con_tasa']:.0%} de las cuentas; el resto no tiene tasa." if n["fraccion_con_tasa"] < 1
               else "Todas las cuentas tienen tasa.")) if np.isfinite(n["tasa_mezcla"]) \
        else (NO_DATA, "Ningún perfil con cuentas planeadas tiene tasa de impago." if planned else NO_ACCOUNTS)
    credit = (money(n["credito_total"]), f"Línea promedio de {money(n['linea_promedio'])} por cuenta.") if np.isfinite(n["credito_total"]) \
        else (NO_DATA, "Ningún perfil con cuentas planeadas tiene línea." if planned else NO_ACCOUNTS)
    health = (n["salud_ultimo_estado"],
              f"Última vintage ({n['salud_ultima_vintage']:.0f}). De {n['salud_vintages']:.0f} vintages: {n['salud_estable']:.0f} Estable, "
              f"{n['salud_revisar']:.0f} Revisar, {n['salud_reentrenar']:.0f} Reentrenar. Medido sobre {n['salud_modelo']}, "
              f"entrenado hasta {n['salud_entrenado_hasta']:.0f}.") if "salud_ultimo_estado" in n else (NO_DATA, NO_HEALTH)
    early = (f"{n['temprana_encima']:.0f} por encima",
             f"Vintages que aún no cumplen 6 meses: {n['temprana_linea']:.0f} en línea y {n['temprana_debajo']:.0f} por debajo "
             "de lo habitual.") if "temprana_encima" in n else (NO_DATA, NO_EARLY)
    return [
        ("Perfiles del lote", f"{n['perfiles']:,.0f}", f"{n['cuentas_planeadas']:,.0f} cuentas planeadas." if planned else NO_ACCOUNTS),
        ("Crédito total esperado",) + credit,
        ("Tasa de impago esperada del lote",) + rate,
        ("Alertas de revisión", f"{n['alertas']:,.0f}", "Perfiles con riesgo Crítico. La herramienta no aprueba ni rechaza."),
        ("Perfiles con estrategia sugerida (S4)", f"{n['s4_champ'] + n['s4_daria']:,.0f} de {n['s4_perfiles']:,.0f}",
         f"{CHAMPION} tuvo menos impago en {n['s4_champ']:,.0f} y {CHALLENGER} en {n['s4_daria']:,.0f}; "
         f"{n['s4_sin_diferencia']:,.0f} sin diferencia concluyente; el resto, sin evidencia o no evaluables."),
        ("Salud del modelo",) + health,
        ("Lectura temprana",) + early,
    ]


# ===== 3. Desgloses del lote =====
def level_shares(batch: pd.DataFrame) -> pd.DataFrame:
    """Por nivel de riesgo (y "Sin tasa"): perfiles, cuentas y crédito, su fracción del lote y la tasa esperada."""
    level = batch["nivel_riesgo"].astype(object).where(batch["nivel_riesgo"].notna(), NO_RATE)
    rows = []
    for name in RISK_LEVELS + [NO_RATE]:
        g = batch[level == name]
        # min_count=1: con perfiles pero sin ninguna cifra, el total queda vacío (no en cero).
        need = min(1, len(g))
        rows.append({"nivel": name, "perfiles": len(g), "cuentas": float(g["cuentas_planeadas"].sum(min_count=need)),
                     "credito": float(g["monto_total"].sum(min_count=need)), "tasa": summarize_mix(g)["tasa_mezcla"] if len(g) else np.nan})
    out = pd.DataFrame(rows)
    for column in ("perfiles", "cuentas", "credito"):
        total = out[column].sum()
        out[f"fraccion_{column}"] = out[column] / total if total > 0 else np.nan
    return out


def group_table(batch: pd.DataFrame, by: str) -> pd.DataFrame:
    """El lote agregado por una dimensión, de mayor a menor crédito.

    Fórmulas por grupo: las de summarize_mix aplicadas al grupo (crédito = Σ monto_i;
    tasa = Σ n_i·tasa_i / Σ n_i sobre los perfiles con tasa, con n_i = cuentas planeadas), más
    alertas = perfiles con alerta de revisión, y por nivel de riesgo la fracción de las cuentas
    del grupo (de los perfiles, si el lote no trae cuentas).
    """
    rows = []
    for value, g in batch.groupby(by, sort=True):
        mix, shares = summarize_mix(g), level_shares(g).set_index("nivel")
        share = shares["fraccion_cuentas"] if shares["cuentas"].sum() > 0 else shares["fraccion_perfiles"]
        rows.append({"grupo": str(value), "alertas": int(has_alert(g).sum()), **share.to_dict(),
                     **{k: mix[k] for k in ("perfiles", "cuentas_planeadas", "credito_total", "linea_promedio", "tasa_mezcla")}})
    return pd.DataFrame(rows).sort_values(["credito_total", "perfiles"], ascending=False, kind="mergesort").reset_index(drop=True)


# ===== 4. Lo que hay que saber =====
def findings(batch: pd.DataFrame, decision: pd.DataFrame, n: Dict[str, float]) -> List[Dict[str, str]]:
    """Frases de lectura del lote, por plantilla y sin lenguaje causal.

    Parámetros:
        batch, decision: como en key_numbers; n: key_numbers(...).
    Devuelve una lista de {titulo, texto, seccion, tono}; `tono` es "bien", "atencion", "alerta" o
    "info". Una frase solo aparece si sus cifras existen.
    """
    out: List[Dict[str, str]] = []

    def add(title: str, text: str, section: str, tone: str) -> None:
        out.append({"titulo": title, "texto": text, "seccion": section, "tono": tone})

    products = group_table(batch, "PRODUCT")
    if n["credito_total"] > 0 and len(products) > 1:
        top = products.head(min(3, len(products) - 1))
        amount = top["credito_total"].sum()
        add(f"{', '.join(top['grupo'])}: {amount / n['credito_total']:.0%} del crédito",
            f"{count_text(len(top), 'producto concentra', 'productos concentran')} {money(amount, True)} de los "
            f"{money(n['credito_total'], True)} esperados.", "credito", "info")
    rated = products[products["tasa_mezcla"].notna()]
    if len(rated) > 1:
        high, low = rated.loc[rated["tasa_mezcla"].idxmax()], rated.loc[rated["tasa_mezcla"].idxmin()]
        add(f"{high['grupo']} tiene la tasa esperada más alta: {high['tasa_mezcla']:.1%}",
            f"Son {count_text(high['cuentas_planeadas'], 'cuenta planeada', 'cuentas planeadas')}. La más baja es la de {low['grupo']}, "
            f"con {low['tasa_mezcla']:.1%}; el lote completo está en {n['tasa_mezcla']:.1%}.", "riesgo", "atencion")
    if n["alertas"] > 0:
        critical = level_shares(batch).set_index("nivel").loc["Crítico"]
        where = batch.loc[has_alert(batch), "PRODUCT"].value_counts()
        share = (f"Suman el {critical['fraccion_cuentas']:.1%} de las cuentas y {money(critical['credito'], True)} de crédito. "
                 if np.isfinite(critical["fraccion_cuentas"]) else "")
        add(f"{count_text(n['alertas'], 'perfil pide', 'perfiles piden')} revisión",
            f"{share}Donde más hay es en {where.index[0]} ({where.iloc[0]:,}).", "revision", "alerta")
    elif batch["tasa_impago"].notna().any():
        add("Ningún perfil pide revisión", "Ninguno de los perfiles con tasa tiene riesgo Crítico.", "revision", "bien")
    if n["s4_champ"] + n["s4_daria"] > 0:
        other = _accounts_on_other_strategy(batch, decision)
        detail = (f" En el lote, {count_text(other, 'cuenta planeada va', 'cuentas planeadas van')} con la otra estrategia."
                  if other > 0 else "")
        add(f"{count_text(n['s4_champ'] + n['s4_daria'], 'comparación tiene', 'comparaciones tienen')} estrategia sugerida",
            f"De {count_text(n['s4_perfiles'], 'combinación', 'combinaciones')} de producto, canal y edad: {CHAMPION} en "
            f"{n['s4_champ']:,.0f} y {CHALLENGER} en {n['s4_daria']:,.0f}.{detail}", "estrategias", "info")
    missing = 1 - n["fraccion_con_tasa"]
    if missing > 0:
        add(f"{'Menos del 1%' if missing < 0.01 else f'El {missing:.0%}'} de las cuentas no tiene tasa de impago",
            "No se rellenan: quedan fuera de la tasa del lote. Los motivos están en «Alcance».", "alcance", "atencion")
    if n["perfiles_sin_cuentas"] > 0:
        add(f"{count_text(n['perfiles_sin_cuentas'], 'perfil', 'perfiles')} sin cuentas planeadas",
            "No entran en el crédito ni en la tasa del lote.", "alcance", "atencion")
    if "salud_ultimo_estado" in n:
        tone = {STABLE: "bien", REVIEW: "atencion", RETRAIN: "alerta"}.get(n["salud_ultimo_estado"], "info")
        add(f"Salud del modelo de impago: {n['salud_ultimo_estado']}",
            f"Es el estado de la vintage más reciente ({n['salud_ultima_vintage']:.0f}). En Estable: "
            f"{n['salud_estable']:.0f} de {count_text(n['salud_vintages'], 'vintage', 'vintages')}.", "modelo", tone)
    if "temprana_encima" in n and n["temprana_encima"] + n["temprana_linea"] + n["temprana_debajo"] > 0:
        above = n["temprana_encima"]
        add(f"{count_text(above, 'lectura temprana va', 'lecturas tempranas van')} por encima de lo habitual" if above
            else "Ninguna lectura temprana va por encima de lo habitual",
            f"En las vintages que aún no cumplen 6 meses: {n['temprana_linea']:.0f} en línea y {n['temprana_debajo']:.0f} por debajo.",
            "modelo", "alerta" if above else "bien")
    return out


def _accounts_on_other_strategy(batch: pd.DataFrame, decision: pd.DataFrame) -> float:
    """Cuentas planeadas de las dos estrategias comparadas cuya fila no lleva la que S4 sugiere para su perfil."""
    compared = [CHAMPION, CHALLENGER]
    suggested = suggestion_for(batch, decision)["sugerencia"].to_numpy()
    strategy = batch["STRATEGY"].to_numpy()
    other = np.isin(suggested, compared) & np.isin(strategy, compared) & (suggested != strategy)
    return float(batch.loc[other, "cuentas_planeadas"].sum())
