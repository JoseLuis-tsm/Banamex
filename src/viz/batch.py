"""Vista de un lote de perfiles: gráficas Plotly para supervisión rápida.

- counts_chart: cuántos perfiles hay en cada nivel de riesgo, confianza, estado o alerta
  (lee el resumen de src/export/tables.py; no vuelve a contar).
- alerts_table: los perfiles con alerta de revisión (riesgo Crítico).
- rate_heatmap: tasa de impago esperada por producto × canal.

El título de cada gráfica es la pregunta que responde; los niveles llevan color y texto.
"""

from typing import Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.consistency.rules import CONFIDENCE_NOT_APPLICABLE, CRITICAL, STATUS_NOT_RISK, STATUS_OK, STATUS_OUT_S1, STATUS_OUT_S3
from src.explain.shap_values import VARIABLE_LABELS
from src.export.tables import NO_RATE, TOTAL, WITH_ALERT, WITHOUT_ALERT
from src.utils.charts import CATEGORICAL, GRID, SEQUENTIAL_BLUE, SURFACE, TEXT_PRIMARY, style
from src.viz.glossary import define
from src.viz.profile import NEUTRAL, RISK_COLORS, STATUS_MEANING, footer, message_figure, wrap

# Confianza: un solo tono (azul), más oscuro con más historia; "No aplica" en gris.
CONFIDENCE_COLORS: Dict[str, str] = {"Alta": "#0d3f80", "Media": "#2a78d6", "Baja": "#9ec3ee", CONFIDENCE_NOT_APPLICABLE: NEUTRAL}
STATUS_COLORS: Dict[str, str] = {STATUS_OK: CATEGORICAL[0], STATUS_NOT_RISK: NEUTRAL, STATUS_OUT_S3: "#8a8984", STATUS_OUT_S1: "#5f5e5a"}
ALERT_COLORS: Dict[str, str] = {WITH_ALERT: RISK_COLORS[CRITICAL], WITHOUT_ALERT: NEUTRAL}
CATEGORY_COLORS: Dict[str, Dict[str, str]] = {
    "Nivel de riesgo": {**RISK_COLORS, NO_RATE: NEUTRAL},
    "Confianza": CONFIDENCE_COLORS,
    "Estado": STATUS_COLORS,
    "Alerta de revisión": ALERT_COLORS,
}
QUESTIONS: Dict[str, str] = {
    "Nivel de riesgo": "¿Cuántos perfiles hay en cada nivel de riesgo?",
    "Confianza": "¿Con cuánta confianza se estimó cada perfil?",
    "Estado": "¿Cuántos perfiles se pudieron evaluar por completo?",
    "Alerta de revisión": "¿Cuántos perfiles necesitan revisión?",
}
# Término del glosario que se muestra al pasar el cursor (el estado usa el significado de cada categoría).
GLOSSARY_KEYS: Dict[str, str] = {"Nivel de riesgo": "nivel_riesgo", "Confianza": "confianza", "Alerta de revisión": "alerta"}


def _number(value: float) -> str:
    """Cifra con separador de miles; vacía, "Sin dato" (las cuentas planeadas son opcionales)."""
    return f"{value:,.0f}" if pd.notna(value) else "Sin dato"


def _accounts_text(value: float) -> str:
    return f"{value:,.0f} cuentas planeadas" if pd.notna(value) else "sin cuentas planeadas"


def counts_chart(summary: pd.DataFrame, indicator: str) -> go.Figure:
    """Barras: perfiles por categoría de un indicador, con el número y el porcentaje escritos.

    Parámetros:
        summary: supervision_summary(results) (total del lote).
        indicator: una clave de src/export/tables.INDICATORS.
    """
    s = summary[(summary["Dimensión"] == TOTAL) & (summary["Indicador"] == indicator)]
    colors = CATEGORY_COLORS[indicator]
    if indicator == "Estado":
        meaning = [wrap(STATUS_MEANING[c]) for c in s["Categoría"]]
    else:
        meaning = [wrap(define(GLOSSARY_KEYS[indicator]))] * len(s)
    fig = go.Figure(go.Bar(
        x=s["Categoría"], y=s["Perfiles"], marker_color=[colors[c] for c in s["Categoría"]],
        text=[f"{n:,} ({p:.1f}%)" for n, p in zip(s["Perfiles"], s["% de perfiles"])], textposition="outside", cliponaxis=False,
        customdata=np.column_stack([s["Cuentas planeadas"].map(_accounts_text), meaning]),
        hovertemplate="%{x}: %{y:,} perfiles · %{customdata[0]}<br>%{customdata[1]}<extra></extra>",
        showlegend=False,
    ))
    fig.update_yaxes(range=[0, s["Perfiles"].max() * 1.2], tickformat=",")
    fig.update_layout(height=380)
    return style(fig, QUESTIONS[indicator], "", "Perfiles")


def alerts_table(results: pd.DataFrame, max_rows: int = 20) -> go.Figure:
    """Tabla de los perfiles con alerta de revisión, los de tasa más alta primero (hasta max_rows)."""
    alerts = results[results["nivel_riesgo"] == CRITICAL].sort_values(["tasa_impago", "cuentas_planeadas"], ascending=False, kind="mergesort")
    n = len(alerts)
    title = f"¿Qué perfiles tienen alerta de revisión? {n:,} en total" + (f"; se muestran los {max_rows} de tasa más alta" if n > max_rows else "")
    if n == 0:
        return message_figure(title, "Ningún perfil del lote tiene riesgo Crítico.")
    t = alerts.head(max_rows)
    columns = {"STRATEGY": VARIABLE_LABELS["STRATEGY"], "PRODUCT": VARIABLE_LABELS["PRODUCT"], "CHANNEL": VARIABLE_LABELS["CHANNEL"],
               "AGE_TAG": VARIABLE_LABELS["AGE_TAG"], "SCORE_TAG": VARIABLE_LABELS["SCORE_TAG"], "VINTAGE": "Vintage"}
    values = [t[c].astype(str) for c in columns] + [t["tasa_impago"].map("{:.1%}".format), t["cuentas_planeadas"].map(_number),
                                                    t["confianza"]]
    fig = go.Figure(go.Table(
        header={"values": [f"<b>{h}</b>" for h in list(columns.values()) + ["Tasa esperada", "Cuentas planeadas", "Confianza"]],
                "fill_color": GRID, "align": "left", "font": {"color": TEXT_PRIMARY, "size": 12}},
        cells={"values": values, "align": "left", "height": 26, "fill_color": SURFACE, "font": {"color": TEXT_PRIMARY, "size": 12}},
    ))
    fig.update_layout(height=200 + 30 * len(t))
    style(fig, title)
    fig.update_layout(margin={"b": 20})
    return footer(fig, [define("alerta")], gap=10)


def rate_heatmap(results: pd.DataFrame, rows: str = "PRODUCT", columns: str = "CHANNEL") -> go.Figure:
    """Mapa de calor: tasa de impago esperada por `rows` × `columns` (por omisión, producto × canal).

    Fórmula por celda: tasa = Σ (tasa_impago_i × cuentas_planeadas_i) / Σ cuentas_planeadas_i,
    sobre los perfiles de la celda que tienen tasa y cuentas. Celdas sin perfiles así quedan vacías; si
    ninguno los tiene, la figura dice por qué.
    """
    title = f"¿Dónde se espera más impago? Tasa esperada por {VARIABLE_LABELS[rows].lower()} y {VARIABLE_LABELS[columns].lower()}"
    r = results[results["tasa_impago"].notna() & (results["cuentas_planeadas"] > 0)]
    if r.empty:
        return message_figure(title, "No se puede calcular: la tasa se promedia por cuentas planeadas y ningún perfil con tasa las trae."
                              if results["tasa_impago"].notna().any() else "Ningún perfil del lote tiene tasa de impago.")
    r = r.assign(_peso=lambda d: d["tasa_impago"] * d["cuentas_planeadas"])
    g = r.groupby([rows, columns]).agg(peso=("_peso", "sum"), cuentas=("cuentas_planeadas", "sum"), perfiles=("tasa_impago", "size"))
    g["tasa"] = g["peso"] / g["cuentas"]
    rate = g["tasa"].unstack(columns)
    count = g["perfiles"].unstack(columns).reindex_like(rate)
    accounts = g["cuentas"].unstack(columns).reindex_like(rate)
    custom = np.dstack([count.to_numpy(), accounts.to_numpy()])
    fig = go.Figure(go.Heatmap(
        z=rate.to_numpy(), x=list(rate.columns), y=list(rate.index), colorscale=SEQUENTIAL_BLUE, xgap=2, ygap=2,
        texttemplate="%{z:.1%}", textfont={"size": 11}, customdata=custom,
        colorbar={"title": {"text": "Tasa"}, "tickformat": ".0%"},
        hovertemplate=f"{VARIABLE_LABELS[rows]}: %{{y}}<br>{VARIABLE_LABELS[columns]}: %{{x}}<br>Tasa esperada: %{{z:.2%}}"
                      "<br>%{customdata[0]:,} perfiles · %{customdata[1]:,.0f} cuentas planeadas<extra></extra>",
    ))
    fig.update_layout(height=260 + 38 * len(rate.index))
    style(fig, title, VARIABLE_LABELS[columns], VARIABLE_LABELS[rows])
    fig.update_yaxes(autorange="reversed", gridcolor=SURFACE)
    fig.update_xaxes(tickangle=-30)
    return footer(fig, ["Cada celda es el promedio de la tasa esperada de sus perfiles, ponderado por las cuentas planeadas. "
                        "Celdas vacías: ningún perfil con tasa.", wrap(define("tasa_impago"), 160)], gap=120)
