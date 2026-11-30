"""Gráficas de contexto: qué significa "a 6 meses" y cómo se comparan las estrategias (S4).

- over30_curve: cómo crece la tasa acumulada de Over30 mes a mes desde el booking (curvas de
  la Fase 1, over30_curves), con el horizonte marcado.
- s4_overview: la diferencia de impago entre DARIA 1.6 y r.Reca champ en cada perfil del
  soporte común, con su intervalo y la sugerencia (decide, Fase 3).
- s4_profile: la comparación de un perfil, con su frase de lectura (comparison_phrase).

Solo muestran cifras ya calculadas en las Fases 1 y 3.
"""

from typing import List

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.data import catalog as cat
from src.strategy.s4 import CHALLENGER, CHAMPION, NO_CONCLUSIVE, comparison_phrase
from src.utils.charts import STRATEGY_COLORS, TEXT_SECONDARY, style
from src.viz.glossary import define
from src.viz.profile import NEUTRAL, footer, wrap

SUGGESTION_COLORS = {CHAMPION: STRATEGY_COLORS[CHAMPION], CHALLENGER: STRATEGY_COLORS[CHALLENGER], NO_CONCLUSIVE: NEUTRAL}


def over30_curve(curves: pd.DataFrame, horizon: int, max_mob: int = 12) -> go.Figure:
    """Líneas: tasa acumulada de Over30 por MOB, una por estrategia evaluable en riesgo.

    Parámetros:
        curves: over30_curves(df, ["STRATEGY"]) de la Fase 1 (STRATEGY, MOB, tasa_over30_enr).
        horizon: horizonte H en meses (se marca con una línea vertical).
        max_mob: último MOB que se muestra.
    """
    strategies: List[str] = [s for s in cat.STRATEGIES if s not in cat.NOT_RISK_EVALUABLE and s in set(curves["STRATEGY"])]
    fig = go.Figure()
    for s in strategies:
        c = curves[(curves["STRATEGY"] == s) & (curves["MOB"] <= max_mob)].sort_values("MOB")
        fig.add_scatter(x=c["MOB"], y=c["tasa_over30_enr"], mode="lines+markers", name=s, line_color=STRATEGY_COLORS[s],
                        marker_size=8, hovertemplate=s + "<br>%{x} meses después del booking: %{y:.1%}<extra></extra>")
    fig.add_vline(x=horizon, line_dash="dot", line_color=TEXT_SECONDARY)
    fig.add_annotation(x=horizon, y=1, yref="paper", text=f"A los {horizon} meses se mide la tasa de impago", showarrow=False,
                       xanchor="left", xshift=6, yanchor="top", font={"size": 12, "color": TEXT_SECONDARY})
    fig.update_xaxes(range=[-0.3, max_mob + 0.3], dtick=1)
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    fig.update_layout(height=460)
    style(fig, "¿Cómo crece el impago (Over30) mes a mes después de abrir la cuenta?",
          "Meses desde que se abrió la cuenta (MOB)", "Cuentas en Over30 / cuentas expuestas")
    # Leyenda arriba (no etiquetas al final de cada línea): las curvas de Recalibration y Reca champ
    # casi se enciman y sus etiquetas chocarían.
    fig.update_layout(legend={"orientation": "h", "y": 1.0, "yanchor": "bottom", "x": 0})
    return footer(fig, [wrap(define("over30"), 160), wrap(define("mob"), 160),
                        "Cada punto suma todas las vintages que ya llegaron a ese mes. Las líneas que casi se enciman "
                        "tienen tasas muy parecidas."], gap=80)


def s4_overview(decision: pd.DataFrame) -> go.Figure:
    """Puntos con intervalo: diferencia de tasa (DARIA 1.6 − r.Reca champ) por perfil, ordenada.

    Parámetros:
        decision: salida de decide (Fase 3, s4_sugerencia.csv). Solo se grafican los perfiles con
            intervalo estimable; el pie dice cuántos quedaron fuera y por qué.
    """
    d = decision[decision["ic_inferior"].notna()].sort_values("diferencia_m1", kind="mergesort").reset_index(drop=True)
    d["orden"] = np.arange(1, len(d) + 1)
    fig = go.Figure()
    for suggestion, color in SUGGESTION_COLORS.items():
        s = d[d["sugerencia"] == suggestion]
        if s.empty:
            continue
        fig.add_scatter(
            x=s["orden"], y=100 * s["diferencia_m1"], mode="markers", name=f"{suggestion} ({len(s)})", marker={"color": color, "size": 8},
            error_y={"type": "data", "symmetric": False, "array": 100 * (s["ic_superior"] - s["diferencia_m1"]),
                     "arrayminus": 100 * (s["diferencia_m1"] - s["ic_inferior"]), "color": color, "thickness": 1.5, "width": 0},
            customdata=[wrap(comparison_phrase(r)) for _, r in s.iterrows()], hovertemplate="%{customdata}<extra></extra>",
        )
    fig.add_hline(y=0, line_color=TEXT_SECONDARY, line_width=1)
    fig.update_xaxes(showticklabels=False)
    fig.update_layout(height=520, showlegend=True)
    style(fig, "¿En qué perfiles una estrategia tuvo menos impago que la otra? (diferencia de tasa observada)",
          f"Perfiles (producto, canal y edad), ordenados por la diferencia; {len(d)} con intervalo",
          f"{CHALLENGER} − {CHAMPION} (puntos)")
    fig.update_layout(legend={"orientation": "h", "y": 1.0, "yanchor": "bottom", "x": 0, "title": {"text": "Sugerencia: "}})
    left_out = len(decision) - len(d)
    return footer(fig, [f"Arriba de 0, {CHALLENGER} tuvo más impago; abajo de 0, menos. Pasa el cursor por un punto para leer su frase.",
                        wrap(define("intervalo"), 160), wrap(define("estrategia_sugerida"), 160),
                        "Un punto gris cuyo intervalo no incluye el cero queda sin sugerencia porque los dos métodos de S4 no coinciden en el signo.",
                        f"{left_out} perfiles no se grafican: sin intervalo (sin evidencia, pocas cohortes o no evaluables en riesgo)."],
                  gap=70)


def s4_profile(row: pd.Series, horizon: int = 6) -> go.Figure:
    """Barras: tasa observada de cada estrategia en un perfil, con la frase de lectura al pie."""
    rates = [row["tasa_champ"], row["tasa_daria"]]
    fig = go.Figure(go.Bar(
        x=[CHAMPION, CHALLENGER], y=rates, marker_color=[STRATEGY_COLORS[CHAMPION], STRATEGY_COLORS[CHALLENGER]],
        text=[f"{r:.1%}" for r in rates], textposition="outside", cliponaxis=False,
        hovertemplate="%{x}: %{y:.2%}<extra></extra>", showlegend=False,
    ))
    fig.update_yaxes(tickformat=".0%", range=[0, max(rates) * 1.25])
    fig.update_layout(height=380)
    style(fig, f"¿Qué estrategia tuvo menos impago en el perfil {row['PERFIL']}?", "", f"Tasa de impago observada a {horizon} meses")
    return footer(fig, [wrap(comparison_phrase(row), 150), f"Resultado: {row['sugerencia']}."], gap=50)
