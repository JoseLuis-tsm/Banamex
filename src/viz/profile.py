"""Ficha de un perfil: gráficas Plotly para personas sin conocimientos de riesgo ni de datos.

Cuatro piezas, cada una es una función que recibe cifras ya calculadas (apply_rules,
line_references y los factores de src/explain/profile.py):

- risk_traffic_light: la tasa del perfil contra las bandas Bajo, Medio, Alto y Crítico.
- line_comparison: la línea del perfil junto a la de su producto y la global.
- factor_chart: los factores que suben y bajan la línea (S1) o la tasa (S3), con sus frases.
- result_table: qué se estimó, qué valor salió y qué significa (definición del glosario).

El título de cada gráfica es la pregunta que responde; los niveles llevan color y texto.
"""

import textwrap
from typing import Dict, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.explain.plots import DOWN_COLOR, UP_COLOR
from src.explain.shap_values import NOTE
from src.models.metrics import RISK_LEVELS
from src.utils.charts import CATEGORICAL, GRID, SURFACE, TEXT_PRIMARY, TEXT_SECONDARY, style
from src.viz.glossary import define

# Colores de estado (paleta de estado de referencia), reservados para los niveles de riesgo.
# Nunca van solos: cada banda lleva su nombre escrito.
RISK_COLORS: Dict[str, str] = {"Bajo": "#0ca30c", "Medio": "#fab219", "Alto": "#ec835a", "Crítico": "#d03b3b"}
RISK_TEXT_COLORS: Dict[str, str] = {"Bajo": "#ffffff", "Medio": TEXT_PRIMARY, "Alto": "#ffffff", "Crítico": "#ffffff"}
NEUTRAL = "#b5b4ae"
WRAP = 70  # caracteres por renglón en textos largos al pasar el cursor


def wrap(text: str, width: int = WRAP) -> str:
    """Parte un texto en renglones <br> para el hover de Plotly."""
    return "<br>".join(textwrap.wrap(text, width))


def footer(fig: go.Figure, lines: list, gap: int = 60) -> go.Figure:
    """Notas al pie de la gráfica, `gap` píxeles bajo el área de datos (no se enciman con ejes ni barras)."""
    fig.add_annotation(text="<br>".join(lines), xref="paper", yref="paper", x=0, y=0, yanchor="top", yshift=-gap,
                       showarrow=False, align="left", font={"size": 11, "color": TEXT_SECONDARY})
    n = sum(line.count("<br>") + 1 for line in lines)  # renglones reales, contando los partidos con wrap()
    fig.update_layout(margin={"b": gap + 10 + 16 * n}, height=(fig.layout.height or 300) + 16 * n)
    return fig


def message_figure(title: str, message: str) -> go.Figure:
    """Figura sin datos, con un mensaje: se usa cuando una salida no se estima (con su motivo)."""
    fig = go.Figure()
    fig.add_annotation(text=wrap(message, 90), xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
                       font={"size": 15, "color": TEXT_SECONDARY})
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(height=220)
    return style(fig, title)


def risk_bands(thresholds: Dict[str, float], upper: float) -> pd.DataFrame:
    """Bandas de riesgo (inicio, fin] en tasa, como en metadata.json: Bajo ≤ P50 < Medio ≤ P80 < Alto ≤ P95 < Crítico."""
    edges = [0.0, thresholds["p50"], thresholds["p80"], thresholds["p95"], upper]
    return pd.DataFrame({"nivel": RISK_LEVELS, "inicio": edges[:-1], "fin": edges[1:]})


def risk_traffic_light(rate: float, level: Optional[str], thresholds: Dict[str, float], reason: str = "",
                       horizon: int = 6) -> go.Figure:
    """Semáforo: barra con las cuatro bandas de riesgo y una marca en la tasa del perfil.

    Parámetros:
        rate, level: tasa_impago y nivel_riesgo del perfil (apply_rules); NaN/None si no se estima.
        thresholds: {"p50", "p80", "p95"} del metadata.json de S3.
        reason: motivo de apply_rules, que se muestra si la tasa no se estima.
    """
    title = "¿Qué tan alto es el riesgo de impago de este perfil?"
    if rate is None or pd.isna(rate):
        return message_figure(title, f"No se estima la tasa de impago: {reason or 'sin motivo registrado'}.")
    # El eje termina un poco después de P95 o de la tasa, lo que sea mayor, para que la marca quepa.
    upper = max(thresholds["p95"] * 1.5, rate * 1.15)
    bands = risk_bands(thresholds, upper)
    fig = go.Figure()
    for b in bands.itertuples():
        here = b.nivel == level
        label = f"{b.nivel} (este perfil)" if here else b.nivel
        fig.add_bar(
            y=[0], x=[b.fin - b.inicio], base=[b.inicio], orientation="h", name=b.nivel, width=0.6,
            marker={"color": RISK_COLORS[b.nivel], "opacity": 1.0 if here else 0.35},
            text=[label], textposition="inside", insidetextanchor="middle",
            textfont={"color": RISK_TEXT_COLORS[b.nivel] if here else TEXT_PRIMARY, "size": 14},
            hovertemplate=f"<b>{b.nivel}</b>: tasa de {b.inicio:.1%} a {b.fin:.1%}<br>" + wrap(define("nivel_riesgo")) + "<extra></extra>",
            showlegend=False,
        )
    fig.add_scatter(
        x=[rate], y=[0.42], mode="markers+text", marker={"symbol": "triangle-down", "size": 18, "color": TEXT_PRIMARY,
                                                         "line": {"color": SURFACE, "width": 2}},
        text=[f"Este perfil: {rate:.1%}"], textposition="top center", textfont={"size": 14, "color": TEXT_PRIMARY},
        hovertemplate=f"Tasa de impago esperada a {horizon} meses: {rate:.2%}<br>" + wrap(define("tasa_impago")) + "<extra></extra>",
        showlegend=False,
    )
    ticks = [0.0, thresholds["p50"], thresholds["p80"], thresholds["p95"]]
    fig.update_xaxes(range=[0, upper], tickvals=ticks, ticktext=[f"{t:.1%}" for t in ticks])
    fig.update_layout(height=300, barmode="overlay")
    style(fig, title, f"Tasa de impago esperada a {horizon} meses (fracción de cuentas en Over30)")
    fig.update_yaxes(showgrid=False, showticklabels=False, zeroline=False, range=[-0.4, 0.85])
    return fig


def line_comparison(line: float, product_line: float, global_line: float, product: str, reason: str = "") -> go.Figure:
    """Barras: línea promedio del perfil, la de su producto y la global (cifras de line_references)."""
    title = "¿Cómo se compara la línea de este perfil con su producto y con el promedio?"
    if line is None or pd.isna(line):
        return message_figure(title, f"No se estima la línea: {reason or 'sin motivo registrado'}.")
    names = ["Este perfil", f"Producto {product}", "Promedio general"]
    values = [line, product_line, global_line]
    colors = [CATEGORICAL[0], NEUTRAL, NEUTRAL]
    hover = wrap(define("linea"))
    fig = go.Figure(go.Bar(
        y=names[::-1], x=values[::-1], orientation="h", marker_color=colors[::-1],
        text=[f"{v:,.0f}" for v in values[::-1]], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:,.0f}<br>" + hover + "<extra></extra>", showlegend=False,
    ))
    fig.update_xaxes(range=[0, max(values) * 1.18], tickformat=",.0f")
    fig.update_layout(height=280)
    return style(fig, title, "Línea promedio esperada (límite de crédito por cuenta)")


def factor_chart(factors: pd.DataFrame, output: str, scale_note: str, reason: str = "") -> go.Figure:
    """Barras horizontales: factores que suben (rojo) y bajan (azul) la estimación, con su frase.

    Parámetros:
        factors: filas de s1_factors_of o s3_factors_of (src/explain/profile.py) de un perfil.
        output: "S1" (línea) o "S3" (tasa).
        scale_note: nota de escala que va al pie junto a la de no causalidad.
        reason: motivo si la salida no se estima (factors vacío).
    """
    what = "la línea" if output == "S1" else "la tasa de impago"
    title = f"¿Qué características del perfil suben o bajan {what} estimada?"
    if factors.empty:
        message = f"No se estima {what}: {reason}." if reason else f"Ninguna característica mueve {what} respecto del promedio."
        return message_figure(title, message)
    f = factors.reindex(factors["contribucion"].abs().sort_values().index)  # mayor arriba
    names = [f"{e} «{v}»" for e, v in zip(f["etiqueta"], f["valor"])]
    if output == "S1":
        texts = [f"× {x:.2f}" for x in f["factor"]]
    else:
        texts = ["sube" if d == "sube" else "baja" for d in f["direccion"]]
    fig = go.Figure(go.Bar(
        y=names, x=f["contribucion"], orientation="h",
        marker_color=[UP_COLOR if d == "sube" else DOWN_COLOR for d in f["direccion"]],
        text=texts, textposition="outside", cliponaxis=False,
        customdata=[wrap(p) for p in f["frase"]], hovertemplate="%{customdata}<extra></extra>", showlegend=False,
    ))
    span = float(np.abs(f["contribucion"]).max())
    fig.update_xaxes(range=[-span * 1.35, span * 1.35], zeroline=True, zerolinecolor=TEXT_SECONDARY, zerolinewidth=1)
    fig.update_layout(height=260 + 50 * len(f))
    style(fig, title, f"← baja {what} · sube {what} →")
    fig.update_xaxes(showticklabels=False)
    return footer(fig, [define("contribucion"), NOTE, scale_note])


# Definición que acompaña a cada estado de apply_rules (src/consistency/rules.py).
STATUS_MEANING: Dict[str, str] = {
    "evaluable": "Se estimaron la línea y la tasa de impago.",
    "no evaluable en riesgo": define("no_evaluable"),
    "fuera de dominio en riesgo": define("fuera_de_dominio") + " Aplica a la tasa de impago.",
    "fuera de dominio en línea": define("fuera_de_dominio") + " Aplica a la línea y al monto.",
}


def _fmt(value, pattern: str) -> str:
    """Valor con formato, o "—" si está vacío (None, NaN o texto vacío)."""
    if value is None or (isinstance(value, str) and not value) or (not isinstance(value, str) and pd.isna(value)):
        return "—"
    return pattern.format(value)


def result_rows(row: pd.Series) -> pd.DataFrame:
    """Filas de la tabla de resultado: qué se estima, el valor y qué significa (glosario)."""
    status = _fmt(row.get("estado"), "{}")
    items = [
        ("Línea promedio esperada", _fmt(row.get("linea_promedio"), "{:,.0f}"), define("linea")),
        ("Monto total esperado", _fmt(row.get("monto_total"), "{:,.0f}"), define("monto_total")),
        ("Tasa de impago esperada", _fmt(row.get("tasa_impago"), "{:.1%}"), define("tasa_impago")),
        ("Nivel de riesgo", _fmt(row.get("nivel_riesgo"), "{}"), define("nivel_riesgo")),
        ("Alerta de revisión", "Sí" if _fmt(row.get("alerta"), "{}") != "—" else "No", define("alerta")),
        ("Confianza", _fmt(row.get("confianza"), "{}"), define("confianza")),
        ("Estado", status, STATUS_MEANING.get(status, "")),
        ("Motivo", _fmt(row.get("motivo"), "{}"), "Por qué no se estima alguna de las salidas."),
    ]
    return pd.DataFrame(items, columns=["Qué se estima", "Resultado", "Qué significa"])


def result_table(row: pd.Series, title: str = "¿Qué resultados tiene este perfil y qué significan?") -> go.Figure:
    """Tabla con línea, monto, tasa, nivel, alerta, confianza, estado y motivo; el nivel con su color."""
    t = result_rows(row)
    level = row.get("nivel_riesgo")
    fill = [SURFACE] * len(t)
    if isinstance(level, str) and level in RISK_COLORS:
        fill[3] = RISK_COLORS[level]
    font = [TEXT_PRIMARY] * len(t)
    if isinstance(level, str) and level in RISK_TEXT_COLORS:
        font[3] = RISK_TEXT_COLORS[level]
    fig = go.Figure(go.Table(
        columnwidth=[1.2, 1.0, 3.2],
        header={"values": [f"<b>{c}</b>" for c in t.columns], "fill_color": GRID, "align": "left",
                "font": {"color": TEXT_PRIMARY, "size": 13}},
        cells={"values": [t[c] for c in t.columns], "align": "left", "height": 30,
               "fill_color": [[SURFACE] * len(t), fill, [SURFACE] * len(t)],
               "font": {"color": [[TEXT_PRIMARY] * len(t), font, [TEXT_SECONDARY] * len(t)], "size": 13}},
    ))
    fig.update_layout(height=520)
    style(fig, title)
    fig.update_layout(margin={"b": 20})
    return fig
