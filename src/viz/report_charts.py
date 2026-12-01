"""Gráficas Plotly del reporte ejecutivo (src/viz/report_page.py).

- thousand_accounts: de cada 1,000 cuentas expuestas, cuántas se esperan en Over30.
- credit_map: dónde está el crédito (área) y qué tasa se espera ahí (color).
- level_bars: perfiles, cuentas y crédito por nivel de riesgo.
- confidence_bars: con cuánta confianza se estimó cada perfil.
- bare: deja sin título ni notas una gráfica de otra vista; en el reporte van como texto de la página.

La tasa usa siempre la misma rampa de un solo tono (naranja); los colores de estado (verde a rojo)
quedan para los niveles de riesgo y el semáforo, y nunca van sin su nombre.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import sample_colorscale

from src.consistency.rules import CONFIDENCE_LEVELS, CONFIDENCE_NOT_APPLICABLE
from src.strategy.portfolio import NO_RATE, PER, summarize_mix
from src.utils.charts import TEXT_PRIMARY, TEXT_SECONDARY
from src.viz.batch import CONFIDENCE_COLORS, rate_heatmap
from src.viz.profile import NEUTRAL, RISK_COLORS, RISK_TEXT_COLORS
from src.viz.report import money

FONT = "Segoe UI, Helvetica, Arial, sans-serif"
# Rampa de la tasa: un solo tono, de claro a oscuro.
RATE_SCALE = [[0.0, "#fff1e6"], [0.35, "#fdbb84"], [0.7, "#e0622a"], [1.0, "#8f2d0a"]]
WAFFLE_OFF, WAFFLE_ON = "#2f6a78", "#ffb066"
WAFFLE_ROWS = 20
ROOT = "Lote"


def bare(fig: go.Figure, height: int, top: int = 10, bottom: int = 60, left: int = 60) -> go.Figure:
    """Quita título y notas, y ajusta márgenes y altura: la página pone el título y la explicación."""
    fig.update_layout(title=None, annotations=[], height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin={"l": left, "r": 10, "t": top, "b": bottom}, font={"family": FONT, "size": 12, "color": TEXT_SECONDARY})
    return fig


def thousand_accounts(per_thousand: float) -> Optional[go.Figure]:
    """Cuadrícula de 1,000 cuentas expuestas con las esperadas en Over30 resaltadas. None si no hay tasa."""
    if not np.isfinite(per_thousand):
        return None
    filled = int(round(per_thousand))
    columns = PER // WAFFLE_ROWS
    # Se llena por columnas, de izquierda a derecha: 1 = en Over30, 0 = el resto.
    grid = (np.arange(PER) < filled).astype(int).reshape(columns, WAFFLE_ROWS).T
    label = np.where(grid == 1, f"{filled:,} de cada {PER:,}: en Over30", f"{PER - filled:,} de cada {PER:,}: sin llegar a Over30")
    fig = go.Figure(go.Heatmap(z=grid, customdata=label, colorscale=[[0, WAFFLE_OFF], [1, WAFFLE_ON]], zmin=0, zmax=1,
                               showscale=False, xgap=2, ygap=2, hovertemplate="%{customdata}<extra></extra>"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, autorange="reversed")
    return bare(fig, 240, 0, 0, 0).update_layout(margin={"r": 0})


def rate_range(batch: pd.DataFrame) -> tuple:
    """(mínimo, máximo) de la tasa esperada por producto y por producto × canal: la escala de color de credit_map."""
    rates = [summarize_mix(g)["tasa_mezcla"] for keys in (["PRODUCT"], ["PRODUCT", "CHANNEL"]) for _, g in batch.groupby(keys)]
    rates = [r for r in rates if np.isfinite(r)]
    return (min(rates), max(rates)) if rates else (np.nan, np.nan)


def credit_map(batch: pd.DataFrame) -> Optional[go.Figure]:
    """Mapa de rectángulos: crédito por producto y canal (área) con su tasa esperada (color). None si no hay crédito.

    Los grupos sin tasa van en gris y lo dicen; no se les asigna un color de la rampa.
    """
    d = batch[batch["monto_total"].notna()]
    if d.empty or not d["monto_total"].sum() > 0:
        return None
    low, high = rate_range(d)
    nodes = [(ROOT, ROOT, "", d)]
    nodes += [(p, p, ROOT, g) for p, g in d.groupby("PRODUCT")]
    nodes += [(f"{p}/{c}", c, p, g) for (p, c), g in d.groupby(["PRODUCT", "CHANNEL"])]
    rows: Dict[str, list] = {k: [] for k in ("ids", "labels", "parents", "values", "colors", "text", "hover")}
    for node_id, label, parent, g in nodes:
        mix = summarize_mix(g)
        rate, credit = mix["tasa_mezcla"], mix["credito_total"]
        if np.isfinite(rate):
            position = (rate - low) / (high - low) if high > low else 0.5
            color, rate_text = sample_colorscale(RATE_SCALE, float(np.clip(position, 0, 1)))[0], f"{rate:.1%}"
        else:
            color, rate_text = NEUTRAL, NO_RATE
        for key, value in zip(rows, (node_id, label, parent, credit, "#ffffff" if node_id == ROOT else color, f"{money(credit, True)}<br>{rate_text}",
                                     f"{money(credit)} de crédito · tasa esperada: {rate_text}<br>{mix['cuentas_planeadas']:,.0f} cuentas planeadas en {mix['perfiles']:,.0f} perfiles")):
            rows[key].append(value)
    fig = go.Figure(go.Treemap(
        ids=rows["ids"], labels=rows["labels"], parents=rows["parents"], values=rows["values"], text=rows["text"], customdata=rows["hover"],
        branchvalues="total", texttemplate="<b>%{label}</b><br>%{text}", hovertemplate="<b>%{label}</b><br>%{customdata}<extra></extra>",
        marker={"colors": rows["colors"], "line": {"color": "#ffffff", "width": 2}, "pad": {"t": 22, "l": 3, "r": 3, "b": 3}},
        tiling={"packing": "squarify", "pad": 2}, pathbar={"visible": False}, root={"color": "#ffffff"},
    ))
    return bare(fig, 520, 0, 0, 0).update_layout(margin={"r": 0}, uniformtext={"minsize": 10, "mode": "hide"})


def level_bars(levels: pd.DataFrame) -> go.Figure:
    """Barras al 100%: cómo se reparten perfiles, cuentas y crédito por nivel de riesgo (level_shares)."""
    measures = [(name, c) for name, c in (("Crédito", "credito"), ("Cuentas", "cuentas"), ("Perfiles", "perfiles"))
                if levels[f"fraccion_{c}"].notna().any()]
    fig = go.Figure()
    for row in levels.itertuples():
        values = [getattr(row, f"fraccion_{c}") for _, c in measures]
        color = RISK_COLORS.get(row.nivel, NEUTRAL)
        amounts = [money(row.credito, True) if c == "credito" else f"{getattr(row, c):,.0f} {c}" for _, c in measures]
        fig.add_bar(y=[name for name, _ in measures], x=values, orientation="h", name=row.nivel, marker={"color": color, "line": {"color": "#ffffff", "width": 2}},
                    text=[f"{v:.0%}" if v >= 0.05 else "" for v in values], textposition="inside", insidetextanchor="middle", textangle=0,
                    textfont={"color": RISK_TEXT_COLORS.get(row.nivel, TEXT_PRIMARY), "size": 13}, customdata=amounts,
                    hovertemplate=f"{row.nivel}<br>%{{y}}: %{{x:.1%}} (%{{customdata}})<extra></extra>")
    fig.update_xaxes(range=[0, 1], tickformat=".0%", showgrid=False)
    fig.update_yaxes(tickfont={"size": 13, "color": TEXT_PRIMARY})
    bare(fig, 110 + 62 * len(measures), 40, 30, 70)
    return fig.update_layout(barmode="stack", bargap=0.28, legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0, "traceorder": "normal"})


def confidence_bars(batch: pd.DataFrame) -> go.Figure:
    """Barras: perfiles por nivel de confianza, con su número y porcentaje."""
    order = CONFIDENCE_LEVELS + [CONFIDENCE_NOT_APPLICABLE]
    counts = batch["confianza"].value_counts().reindex(order, fill_value=0)
    fig = go.Figure(go.Bar(
        y=order, x=counts, orientation="h", marker_color=[CONFIDENCE_COLORS[c] for c in order], cliponaxis=False,
        text=[f"{v:,} ({v / len(batch):.0%})" for v in counts], textposition="outside", textfont={"color": TEXT_PRIMARY, "size": 13},
        hovertemplate="Confianza %{y}: %{x:,} perfiles<extra></extra>"))
    fig.update_xaxes(visible=False, range=[0, counts.max() * 1.45])
    fig.update_yaxes(autorange="reversed", tickfont={"size": 13, "color": TEXT_PRIMARY}, showgrid=False)
    return bare(fig, 296, 40, 30, 80).update_layout(showlegend=False, bargap=0.35)


def heatmap(batch: pd.DataFrame) -> Optional[go.Figure]:
    """Tasa esperada por producto y canal (rate_heatmap) con la rampa del reporte. None si no hay tasas ponderables."""
    weighted = batch[batch["tasa_impago"].notna() & (batch["cuentas_planeadas"] > 0)]
    if weighted.empty:
        return None
    fig = rate_heatmap(weighted)
    rows = weighted["PRODUCT"].nunique()
    fig.update_traces(colorscale=RATE_SCALE, showscale=False)
    fig.update_xaxes(side="top", title="", tickangle=-30, showline=False, ticks="", tickfont={"color": TEXT_PRIMARY})
    fig.update_yaxes(title="", showline=False, ticks="", tickfont={"color": TEXT_PRIMARY}, gridcolor="rgba(0,0,0,0)")
    return bare(fig, 110 + 36 * rows, 90, 10, 90)
