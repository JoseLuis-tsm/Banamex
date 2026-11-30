"""Reporte ejecutivo de un lote (Fase 4C): una página HTML para la gerencia.

Junta lo que ya calculan la 4B y la 4C:
- cifras clave en tarjetas: perfiles, crédito total, tasa del lote, alertas, sugerencias de S4,
  salud del modelo y lectura temprana;
- las gráficas del lote, de S4, del monitoreo y de la lectura temprana.
No calcula nada nuevo: las cifras de las tarjetas salen de summarize_mix y de conteos de las
tablas de origen.
"""

from html import escape
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.monitoring.early import ABOVE, BELOW, IN_LINE
from src.monitoring.health import RETRAIN, REVIEW, STABLE
from src.strategy.portfolio import PER, summarize_mix
from src.strategy.s4 import CHALLENGER, CHAMPION, NO_CONCLUSIVE
from src.utils.charts import GRID, TEXT_PRIMARY, TEXT_SECONDARY


NO_HEALTH = "El monitoreo del modelo todavía no se ha calculado (01_monitoreo_modelo.py)."
NO_EARLY = "La lectura temprana todavía no se ha calculado (03_lectura_temprana.py)."


def key_numbers(batch: pd.DataFrame, decision: pd.DataFrame, health: Optional[pd.DataFrame],
                early: Optional[pd.DataFrame]) -> Dict[str, float]:
    """Cifras clave del reporte, cada una de su tabla de origen.

    Parámetros:
        batch: lote evaluado (apply_rules, con cuentas planeadas); decision: s4_sugerencia;
        health: salud_modelo (01); early: lectura_temprana (03). None si esa fuente no está: sus
        cifras no se incluyen y su tarjeta lo dice.
    """
    mix = summarize_mix(batch)
    return {
        **mix,
        "alertas": float((batch["alerta"].fillna("") != "").sum()),
        "fraccion_con_tasa": mix["cuentas_con_tasa"] / mix["cuentas_planeadas"],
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
    rate = (f"{n['tasa_mezcla']:.1%}", f"De cada {PER:,} cuentas expuestas, alrededor de {n['over30_por_1000']:,.0f} en Over30. "
            f"Describe el {n['fraccion_con_tasa']:.0%} de las cuentas; el resto no tiene tasa.") if np.isfinite(n["tasa_mezcla"]) \
        else ("Sin dato", "Ningún perfil del lote tiene tasa de impago.")
    health = (n["salud_ultimo_estado"],
              f"Última vintage ({n['salud_ultima_vintage']:.0f}). De {n['salud_vintages']:.0f} vintages: {n['salud_estable']:.0f} Estable, "
              f"{n['salud_revisar']:.0f} Revisar, {n['salud_reentrenar']:.0f} Reentrenar. Medido sobre {n['salud_modelo']}, "
              f"entrenado hasta {n['salud_entrenado_hasta']:.0f}.") if "salud_ultimo_estado" in n else ("Sin dato", NO_HEALTH)
    early = (f"{n['temprana_encima']:.0f} por encima",
             f"Vintages que aún no cumplen 6 meses: {n['temprana_linea']:.0f} en línea y {n['temprana_debajo']:.0f} por debajo "
             "de lo habitual.") if "temprana_encima" in n else ("Sin dato", NO_EARLY)
    return [
        ("Perfiles del lote", f"{n['perfiles']:,.0f}", f"{n['cuentas_planeadas']:,.0f} cuentas planeadas."),
        ("Crédito total esperado", f"{n['credito_total']:,.0f}", f"Línea promedio de {n['linea_promedio']:,.0f} por cuenta."),
        ("Tasa de impago esperada del lote",) + rate,
        ("Alertas de revisión", f"{n['alertas']:,.0f}", "Perfiles con riesgo Crítico. La herramienta no aprueba ni rechaza."),
        ("Perfiles con estrategia sugerida (S4)", f"{n['s4_champ'] + n['s4_daria']:,.0f} de {n['s4_perfiles']:,.0f}",
         f"{CHAMPION} tuvo menos impago en {n['s4_champ']:,.0f} y {CHALLENGER} en {n['s4_daria']:,.0f}; "
         f"{n['s4_sin_diferencia']:,.0f} sin diferencia concluyente; el resto, sin evidencia o no evaluables."),
        ("Salud del modelo",) + health,
        ("Lectura temprana",) + early,
    ]


def tiles_html(items: List[Tuple[str, str, str]]) -> str:
    """Rejilla de tarjetas en HTML (texto escapado)."""
    cards = "".join(
        f'<div style="border:1px solid {GRID};border-radius:8px;padding:12px 14px;background:#ffffff">'
        f'<div style="font-size:13px;color:{TEXT_SECONDARY}">{escape(title)}</div>'
        f'<div style="font-size:24px;font-weight:600;color:{TEXT_PRIMARY};margin:4px 0">{escape(value)}</div>'
        f'<div style="font-size:12px;color:{TEXT_SECONDARY}">{escape(note)}</div></div>'
        for title, value, note in items)
    return (f'<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:12px;margin:8px 0 20px">'
            f"{cards}</div>\n")


def intro_html(lines: List[str], items: List[Tuple[str, str, str]]) -> str:
    """Encabezado del reporte: párrafos de contexto y las tarjetas."""
    text = "".join(f'<p style="font-size:13px;color:{TEXT_SECONDARY};margin:4px 0">{escape(line)}</p>' for line in lines)
    return text + tiles_html(items)
