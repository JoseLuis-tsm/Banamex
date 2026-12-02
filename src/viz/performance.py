"""Gráficas de la pestaña de desempeño: calidad de los modelos y uso de la herramienta desplegada.

- calibration_deciles_chart: tasa estimada contra observada en cada décimo de cohortes de prueba.
- levels_chart: tasa observada y estimada en cada nivel de riesgo, con su color y su nombre.
- latency_chart: tiempo de respuesta de cada servicio de la API (mediana y percentil 95).
- requests_chart: peticiones por hora y su tiempo mediano.

Solo dibujan lo calculado en src/monitoring/performance.py y src/monitoring/usage.py.
"""

import pandas as pd
import plotly.graph_objects as go

from src.utils.charts import CATEGORICAL, TEXT_PRIMARY, TEXT_SECONDARY, style
from src.viz.profile import RISK_COLORS, footer, message_figure, wrap

ESTIMATED = CATEGORICAL[0]
OBSERVED = CATEGORICAL[1]
FOOTER_WIDTH = 140  # caracteres por renglón de la nota al pie
TOP_LEGEND = {"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0}  # leyenda arriba: abajo va la nota


def _with_note(fig: go.Figure, note: str) -> go.Figure:
    """Leyenda arriba y nota al pie en renglones cortos, con margen para que no se encimen."""
    lines = wrap(note, FOOTER_WIDTH).split("<br>")
    fig.update_layout(legend=TOP_LEGEND, margin={"b": 90 + 16 * len(lines)})
    return footer(fig, lines, gap=55)


def calibration_deciles_chart(deciles: pd.DataFrame) -> go.Figure:
    """Línea de tasa estimada y de observada por decil de la tasa estimada (conjunto de prueba)."""
    if deciles.empty:
        return message_figure("Calibración por deciles", "Sin la tabla de deciles: la genera scripts/02_modelos_prediccion/05_s3_xgboost.py.")
    d = deciles.sort_values("decil")
    fig = go.Figure()
    for col, name, color in (("tasa_predicha", "Estimada por el modelo", ESTIMATED), ("tasa_observada", "Observada", OBSERVED)):
        fig.add_scatter(x=d["decil"], y=100 * d[col], name=name, mode="lines+markers", marker={"size": 9, "color": color},
                        line={"color": color},
                        customdata=d[["cuentas_expuestas", "obs_pred"]],
                        hovertemplate=f"Decil %{{x}}<br>{name}: %{{y:.1f}}%<br>Cuentas expuestas: %{{customdata[0]:,.0f}}"
                                      "<br>Observado/estimado: %{customdata[1]:.2f}<extra></extra>")
    fig.update_layout(height=460, hovermode="x unified")
    fig.update_xaxes(dtick=1)
    style(fig, "¿Coincide la tasa estimada con la observada?", "Decil de la tasa estimada (1 = la más baja)", "Tasa de Over30 a 6 meses (%)")
    return _with_note(fig, "Cohortes de prueba (las vintages más recientes, que el modelo no vio) ordenadas por su tasa estimada y "
                           "partidas en 10 grupos con las mismas cuentas expuestas. Si las dos líneas van juntas, el modelo está calibrado.")


def levels_chart(levels: pd.DataFrame) -> go.Figure:
    """Barras de tasa observada por nivel de riesgo (color del nivel) y marca de la tasa estimada."""
    if levels.empty:
        return message_figure("Niveles de riesgo", "El modelo publicado no trae su desempeño por nivel de riesgo.")
    fig = go.Figure()
    fig.add_bar(x=levels["nivel"], y=100 * levels["tasa_observada"], name="Observada",
                marker_color=[RISK_COLORS.get(n, TEXT_SECONDARY) for n in levels["nivel"]],
                text=[f"{v:.1%}" for v in levels["tasa_observada"]], textposition="outside",
                customdata=levels[["cuentas_expuestas"]],
                hovertemplate="%{x}<br>Observada: %{y:.1f}%<br>Cuentas expuestas: %{customdata[0]:,.0f}<extra></extra>")
    fig.add_scatter(x=levels["nivel"], y=100 * levels["tasa_predicha"], name="Estimada por el modelo", mode="markers",
                    marker={"symbol": "line-ew-open", "size": 34, "color": TEXT_PRIMARY, "line": {"width": 3, "color": TEXT_PRIMARY}},
                    hovertemplate="%{x}<br>Estimada: %{y:.1f}%<extra></extra>")
    fig.update_layout(height=460)
    style(fig, "¿Sube el impago con cada nivel de riesgo?", "Nivel de riesgo", "Tasa de Over30 a 6 meses (%)")
    return _with_note(fig, "Conjunto de prueba. Cada barra es la tasa observada del nivel y la raya negra, la que estimó el modelo. "
                           "La tasa debe crecer de Bajo a Crítico.")


def latency_chart(by_service: pd.DataFrame, top: int = 12) -> go.Figure:
    """Barras horizontales: tiempo mediano y percentil 95 de los servicios más usados."""
    if by_service.empty:
        return message_figure("Tiempo de respuesta", "Todavía no hay peticiones registradas.")
    d = by_service.head(top).iloc[::-1]
    fig = go.Figure()
    for col, name, color in (("mediana_s", "Mediana", ESTIMATED), ("p95_s", "95 de cada 100 tardan menos de", OBSERVED)):
        fig.add_bar(y=d["servicio"], x=d[col], name=name, orientation="h", marker_color=color,
                    customdata=d[["peticiones", "errores"]],
                    hovertemplate=f"%{{y}}<br>{name}: %{{x:.2f}} s<br>Peticiones: %{{customdata[0]:,}}"
                                  "<br>Errores: %{customdata[1]:,}<extra></extra>")
    fig.update_layout(height=max(320, 40 * len(d) + 160), barmode="group")
    style(fig, "¿Cuánto tarda cada servicio?", "Segundos", "")
    return _with_note(fig, "Mediana: la mitad de las peticiones tarda menos. Las del asistente incluyen el tiempo del modelo de lenguaje.")


def requests_chart(by_hour: pd.DataFrame) -> go.Figure:
    """Peticiones por hora (barras); el tiempo mediano va en el texto al pasar el cursor."""
    if by_hour.empty:
        return message_figure("Uso por hora", "Todavía no hay peticiones registradas.")
    # Etiquetas de texto ("02/12 14:00"): con pocas horas, un eje de fechas muestra milisegundos.
    labels = pd.to_datetime(by_hour["hora"]).dt.strftime("%d/%m %H:00")
    fig = go.Figure()
    fig.add_bar(x=labels, y=by_hour["peticiones"], name="Peticiones", marker_color=ESTIMATED,
                customdata=by_hour[["mediana_s", "ram_max_mb"]],
                hovertemplate="%{x} (UTC)<br>Peticiones: %{y:,}<br>Tiempo mediano: %{customdata[0]:.2f} s"
                              "<br>Memoria máxima de la API: %{customdata[1]:,.0f} MB<extra></extra>")
    fig.update_layout(height=360, showlegend=False)
    fig.update_xaxes(type="category")
    return style(fig, "¿Cuánto se usa la herramienta?", "Hora (UTC)", "Peticiones")
