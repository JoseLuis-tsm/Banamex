"""Gráficas del planeador de colocación (Fase 4C).

- comparison_chart: tabla con los indicadores de cada escenario lado a lado.
- levels_chart: cómo se reparten las cuentas planeadas por nivel de riesgo en cada escenario.

Solo muestran lo calculado en src/strategy/portfolio.py.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.models.metrics import RISK_LEVELS
from src.strategy.portfolio import NO_RATE, PER, SUMMARY_LABELS
from src.utils.charts import TEXT_PRIMARY, style
from src.viz.glossary import define
from src.viz.profile import NEUTRAL, RISK_COLORS, RISK_TEXT_COLORS, footer, wrap

LEVEL_COLORS = {**RISK_COLORS, NO_RATE: NEUTRAL}
LEVEL_TEXT_COLORS = {**RISK_TEXT_COLORS, NO_RATE: TEXT_PRIMARY}
RATE_ROWS = {SUMMARY_LABELS["tasa_mezcla"]}


def _format(indicator: str, value, signed: bool = False) -> str:
    """Cifra para la tabla: tasas en %, lo demás con separador de miles; vacío como "Sin dato".

    `signed` pone el signo (+/−), para la columna de diferencia.
    """
    if isinstance(value, str):
        return value
    if value is None or not np.isfinite(value):
        return "Sin dato"
    sign = "+" if signed else ""
    return f"{value:{sign}.2%}" if indicator in RATE_ROWS else f"{value:{sign},.0f}"


def comparison_chart(table: pd.DataFrame) -> go.Figure:
    """Tabla: indicadores por escenario (y su diferencia), con las tasas en porcentaje."""
    cols = [c for c in table.columns if c != "Indicador"]
    values = [table["Indicador"].tolist()]
    for c in cols:
        values.append([_format(ind, v, signed=c.startswith("Diferencia")) for ind, v in zip(table["Indicador"], table[c])])
    fig = go.Figure(go.Table(
        columnwidth=[2.2] + [1.2] * len(cols),
        header={"values": ["<b>Indicador</b>"] + [f"<b>{c}</b>" for c in cols], "fill_color": "#efeee9", "align": "left",
                "font": {"color": TEXT_PRIMARY, "size": 13}, "height": 34},
        cells={"values": values, "align": ["left"] + ["right"] * len(cols), "height": 30,
               "font": {"color": TEXT_PRIMARY, "size": 13}, "fill_color": "#fcfcfb"},
    ))
    style(fig, "¿Cuánto crédito y cuánto impago implica cada escenario de colocación?")
    fig.update_layout(height=170 + 32 * len(table), margin={"l": 10, "r": 10, "t": 70, "b": 110})
    return footer(fig, [wrap(define("tasa_impago"), 170),
                        f"La tasa de la mezcla es el promedio de la tasa de cada perfil, ponderado por sus cuentas planeadas. "
                        f"Las cuentas en Over30 se dan de cada {PER:,} cuentas expuestas, porque no todas las cuentas abiertas quedan expuestas.",
                        "Los perfiles sin tasa (no evaluables en riesgo o fuera de dominio) no entran en la tasa de la mezcla; "
                        "se reportan aparte. Es un escenario, no una recomendación."], gap=20)


def levels_chart(levels: pd.DataFrame) -> go.Figure:
    """Barras apiladas al 100%: % de cuentas planeadas por nivel de riesgo, una barra por escenario."""
    d = levels[levels["Indicador"] == "Nivel de riesgo"]
    names = list(dict.fromkeys(d["Escenario"]))
    fig = go.Figure()
    for level in RISK_LEVELS + [NO_RATE]:
        s = d[d["Categoría"] == level].set_index("Escenario").reindex(names)
        fig.add_bar(y=names, x=s["% de cuentas"], orientation="h", name=level, marker_color=LEVEL_COLORS[level],
                    text=[f"{level} {v:.0f}%" if v >= 6 else "" for v in s["% de cuentas"]], textposition="inside",
                    insidetextanchor="middle", textfont={"color": LEVEL_TEXT_COLORS[level]},
                    customdata=s[["Cuentas planeadas"]].to_numpy(),
                    hovertemplate="%{y}<br>" + level + ": %{x:.1f}% de las cuentas (%{customdata[0]:,.0f})<extra></extra>")
    fig.update_layout(barmode="stack", height=200 + 60 * len(names))
    fig.update_xaxes(range=[0, 100], ticksuffix="%")
    fig.update_yaxes(autorange="reversed")  # el primer escenario arriba
    style(fig, "¿Cómo se reparten las cuentas planeadas por nivel de riesgo?", "% de las cuentas planeadas", "")
    fig.update_layout(legend={"orientation": "h", "y": 1.0, "yanchor": "bottom", "x": 0, "traceorder": "normal"})
    return footer(fig, [wrap(define("nivel_riesgo"), 170)], gap=60)
