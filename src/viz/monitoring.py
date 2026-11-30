"""Gráficas del monitoreo (Fase 4C): el semáforo de salud del modelo y la calibración por vintage.

- health_table_chart: una fila por vintage con sus tres medidas y su estado, con color y texto.
- calibration_chart: razón observado/predicho por vintage, total y por estrategia, contra
  las bandas de Estable y Revisar.

Solo muestran lo calculado en src/monitoring/health.py.
"""

from typing import Dict

import pandas as pd
import plotly.graph_objects as go

from src.monitoring.health import MEASURES, NO_EVIDENCE, RETRAIN, REVIEW, STABLE
from src.utils.charts import STRATEGY_COLORS, SURFACE, TEXT_PRIMARY, TEXT_SECONDARY, style
from src.viz.glossary import define
from src.viz.profile import NEUTRAL, RISK_COLORS, footer, wrap

# Mismos colores de estado que los niveles de riesgo (verde, amarillo, rojo) y gris sin evidencia.
HEALTH_COLORS: Dict[str, str] = {STABLE: RISK_COLORS["Bajo"], REVIEW: RISK_COLORS["Medio"], RETRAIN: RISK_COLORS["Crítico"],
                                 NO_EVIDENCE: NEUTRAL}
HEALTH_TEXT_COLORS: Dict[str, str] = {STABLE: "#ffffff", REVIEW: TEXT_PRIMARY, RETRAIN: "#ffffff", NO_EVIDENCE: TEXT_PRIMARY}
TOTAL = "Total"
# Etiqueta corta en las celdas de cada medida, para que quepan en un renglón.
SHORT = {RETRAIN: "Reentrenar"}


def health_table_chart(health: pd.DataFrame) -> go.Figure:
    """Tabla con color: por vintage, calibración, mezcla, perfiles raros y estado global."""
    cal = [f"{v:.3f} · {SHORT.get(s, s)}" if s != NO_EVIDENCE else s for v, s in zip(health["obs_pred"], health["estado_calibracion"])]
    mix = [f"{v:.3f} ({var}) · {SHORT.get(s, s)}" for v, var, s in zip(health["psi_max"], health["psi_variable"], health["estado_mezcla"])]
    rare = [f"{v:.1%} · {SHORT.get(s, s)}" for v, s in zip(health["fraccion_raros"], health["estado_raros"])]
    columns = [health["VINTAGE"].astype(str).tolist(), cal, mix, rare, health["estado"].tolist()]
    states = [None, health["estado_calibracion"], health["estado_mezcla"], health["estado_raros"], health["estado"]]
    fill = [[SURFACE] * len(health) if s is None else [HEALTH_COLORS[x] for x in s] for s in states]
    font = [[TEXT_PRIMARY] * len(health) if s is None else [HEALTH_TEXT_COLORS[x] for x in s] for s in states]
    fig = go.Figure(go.Table(
        columnwidth=[0.7, 1.4, 1.6, 1.3, 1.6],
        header={"values": ["<b>Vintage</b>", f"<b>{MEASURES['calibracion']}</b> (observado/predicho)",
                           f"<b>{MEASURES['mezcla']}</b> (PSI máximo)", f"<b>{MEASURES['raros']}</b> (% de cuentas)",
                           "<b>Estado del modelo</b>"],
                "fill_color": "#efeee9", "align": "left", "font": {"color": TEXT_PRIMARY, "size": 13}, "height": 34},
        cells={"values": columns, "fill_color": fill, "font": {"color": font, "size": 13}, "align": "left", "height": 30},
    ))
    style(fig, "¿El modelo de impago sigue funcionando con las vintages nuevas?")
    fig.update_layout(height=240 + 32 * len(health), margin={"l": 10, "r": 10, "t": 70, "b": 150})
    return footer(fig, [wrap(define("salud_modelo"), 170), wrap(define("calibracion"), 170), wrap(define("cambio_mezcla"), 170),
                        wrap(define("perfiles_raros"), 170),
                        "El estado del modelo es el peor de las tres medidas. Las vintages que aún no llegan a 6 meses "
                        "solo se miden por mezcla y perfiles raros."], gap=20)


def calibration_chart(by_strategy: pd.DataFrame, total: pd.DataFrame, thresholds: Dict) -> go.Figure:
    """Líneas: observado/predicho por vintage madura, total y por estrategia, con las bandas del semáforo.

    Parámetros:
        by_strategy: calibration_by_vintage(..., by="STRATEGY"); total: sin desglose.
        thresholds: bloque "monitoreo" de configs/config.json.
    """
    fig = go.Figure()
    x_all = sorted(total["VINTAGE"].astype(str))
    (lo, hi), (rlo, rhi) = thresholds["obs_pred_estable"], thresholds["obs_pred_revisar"]
    for y0, y1, state in ((rlo, lo, REVIEW), (hi, rhi, REVIEW), (lo, hi, STABLE)):
        fig.add_hrect(y0=y0, y1=y1, fillcolor=HEALTH_COLORS[state], opacity=0.12, line_width=0)
    fig.add_hline(y=1, line_dash="dot", line_color=TEXT_SECONDARY, line_width=1)
    series = [(TOTAL, total, TEXT_PRIMARY)] + [(s, g, STRATEGY_COLORS[s]) for s, g in by_strategy.groupby("STRATEGY", observed=True)]
    for name, g, color in series:
        g = g.sort_values("VINTAGE")
        fig.add_scatter(x=g["VINTAGE"].astype(str), y=g["obs_pred"], mode="lines+markers", name=name, line_color=color,
                        line_width=3 if name == TOTAL else 2, marker_size=8, customdata=g[["expuestas"]].to_numpy(),
                        hovertemplate=name + "<br>Vintage %{x}: observado/predicho %{y:.3f}<br>%{customdata[0]:,.0f} cuentas expuestas<extra></extra>")
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=x_all)
    fig.update_layout(height=460)
    style(fig, "¿La tasa de impago observada se parece a la estimada? (vintages ya maduras)", "Vintage", "Observado / predicho")
    fig.update_layout(legend={"orientation": "h", "y": 1.0, "yanchor": "bottom", "x": 0})
    return footer(fig, [f"Banda verde: Estable ({lo:.2f} a {hi:.2f}). Bandas amarillas: Revisar ({rlo:.2f} a {rhi:.2f}). "
                        "Fuera de ellas: Reentrenar o activar reserva.",
                        "Arriba de 1, se observó más impago del estimado; abajo de 1, menos."], gap=60)
