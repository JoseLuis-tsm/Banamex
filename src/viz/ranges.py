"""Gráficas de los rangos de incertidumbre (Fase 4C).

- range_examples: la tasa de impago de varios perfiles con su rango (5% a 95%).
- width_by_confidence: qué tan ancho es el rango, en % de la tasa, según la confianza del perfil.

Solo muestran lo calculado en src/models/uncertainty.py.
"""

import pandas as pd
import plotly.graph_objects as go

from src.consistency.rules import CONFIDENCE_LEVELS
from src.utils.charts import style
from src.viz.batch import CONFIDENCE_COLORS
from src.viz.glossary import define
from src.viz.profile import RISK_COLORS, footer, wrap


def profile_label(row: pd.Series) -> str:
    """Etiqueta corta del perfil: estrategia · producto · canal · score (confianza)."""
    return f"{row['STRATEGY']} · {row['PRODUCT']} · {row['CHANNEL']} · score {row['SCORE_TAG']} (confianza {row['confianza']})"


def range_examples(rows: pd.DataFrame) -> go.Figure:
    """Puntos con barra: tasa esperada de cada perfil y su rango, coloreados por nivel de riesgo (con texto)."""
    d = rows.reset_index(drop=True)
    labels = [f"{i + 1}. {profile_label(r)}" for i, r in d.iterrows()]
    fig = go.Figure()
    for level, color in RISK_COLORS.items():
        s = d[d["nivel_riesgo"] == level]
        if s.empty:
            continue
        fig.add_scatter(
            x=s["tasa_impago"], y=[labels[i] for i in s.index], mode="markers", name=level, marker={"color": color, "size": 11},
            error_x={"type": "data", "symmetric": False, "array": s["tasa_rango_alto"] - s["tasa_impago"],
                     "arrayminus": s["tasa_impago"] - s["tasa_rango_bajo"], "color": color, "thickness": 2, "width": 6},
            customdata=s[["tasa_rango_bajo", "tasa_rango_alto", "confianza"]].to_numpy(),
            hovertemplate="%{y}<br>Tasa esperada %{x:.1%}<br>Rango %{customdata[0]:.1%} a %{customdata[1]:.1%}"
                          "<br>Confianza %{customdata[2]}<extra></extra>",
        )
    fig.update_xaxes(tickformat=".0%", rangemode="tozero")
    fig.update_yaxes(autorange="reversed", categoryorder="array", categoryarray=labels)
    fig.update_layout(height=200 + 34 * len(d))
    style(fig, "¿Entre qué valores podría moverse la tasa de impago estimada de cada perfil?", "Tasa de impago esperada a 6 meses", "")
    fig.update_layout(legend={"orientation": "h", "y": 1.0, "yanchor": "bottom", "x": 0, "title": {"text": "Nivel de riesgo: "}},
                      margin={"l": 470})
    return footer(fig, [wrap(define("rango_estimacion"), 100)], gap=60)


def width_by_confidence(batch: pd.DataFrame) -> go.Figure:
    """Cajas: ancho del rango de la tasa (alto − bajo) como % de la tasa, por nivel de confianza."""
    d = batch[batch["tasa_impago"].notna() & batch["tasa_rango_alto"].notna()]
    width = 100 * (d["tasa_rango_alto"] - d["tasa_rango_bajo"]) / d["tasa_impago"]
    fig = go.Figure()
    for level in CONFIDENCE_LEVELS:
        w = width[d["confianza"] == level]
        if w.empty:
            continue
        fig.add_box(y=w, name=f"{level} ({len(w):,} perfiles)", marker_color=CONFIDENCE_COLORS[level], boxpoints=False,
                    hovertemplate=f"Confianza {level}<br>%{{y:.0f}}% de la tasa<extra></extra>")
    fig.update_layout(height=440, showlegend=False)
    style(fig, "¿Qué tan ancho es el rango según la confianza del perfil?", "Confianza", "Ancho del rango (% de la tasa estimada)")
    return footer(fig, [wrap(define("confianza"), 150),
                        "Ancho del rango = (rango alto − rango bajo) / tasa estimada. La caja va del 25% al 75% de los perfiles; "
                        "la línea de en medio es la mediana."], gap=60)
