"""Pruebas de la ficha de un perfil (src/viz/profile.py) y de la página HTML con varias figuras."""

import numpy as np
import pandas as pd

from src.explain.shap_values import NOTE
from src.export.files import read_batch_results
from src.utils.charts import save_html_page
from src.viz import profile as vp

THRESHOLDS = {"p50": 0.065, "p80": 0.10, "p95": 0.15}


def test_bandas_de_riesgo_cubren_el_eje_sin_huecos():
    b = vp.risk_bands(THRESHOLDS, 0.3)
    assert b["nivel"].tolist() == ["Bajo", "Medio", "Alto", "Crítico"]
    assert b["inicio"].iloc[0] == 0 and b["fin"].iloc[-1] == 0.3
    assert (b["inicio"].iloc[1:].to_numpy() == b["fin"].iloc[:-1].to_numpy()).all()


def test_semaforo_resalta_el_nivel_con_color_y_texto():
    fig = vp.risk_traffic_light(0.12, "Alto", THRESHOLDS)
    bars = [t for t in fig.data if t.type == "bar"]
    alto = next(t for t in bars if t.name == "Alto")
    assert alto.marker.color == vp.RISK_COLORS["Alto"] and alto.text[0] == "Alto (este perfil)"
    assert all(t.marker.opacity < 1 for t in bars if t.name != "Alto")
    assert fig.data[-1].x[0] == 0.12 and "12.0%" in fig.data[-1].text[0]
    assert fig.layout.xaxis.range[1] >= 0.12


def test_sin_tasa_muestra_el_motivo():
    fig = vp.risk_traffic_light(np.nan, None, THRESHOLDS, reason="DARIA 2.0 solo tiene MOB 0 y 1")
    assert not fig.data and "DARIA 2.0" in fig.layout.annotations[0].text


def test_comparacion_de_linea_y_factores():
    fig = vp.line_comparison(300.0, 200.0, 150.0, "Oro")
    assert list(fig.data[0].x) == [150.0, 200.0, 300.0] and fig.data[0].y[-1] == "Este perfil"
    factors = pd.DataFrame([
        {"salida": "S3", "variable": "SCORE_TAG", "etiqueta": "Score", "valor": "<130", "contribucion": 0.4, "factor": np.nan,
         "direccion": "sube", "frase": "Score «<130»: ..."},
        {"salida": "S3", "variable": "PRODUCT", "etiqueta": "Producto", "valor": "Oro", "contribucion": -0.1, "factor": np.nan,
         "direccion": "baja", "frase": "Producto «Oro»: ..."},
    ])
    fig = vp.factor_chart(factors, "S3", "nota de escala")
    assert fig.data[0].y[-1] == "Score «<130»"  # la mayor contribución va arriba
    assert fig.data[0].marker.color == (vp.DOWN_COLOR, vp.UP_COLOR)
    assert NOTE in fig.layout.annotations[0].text and "nota de escala" in fig.layout.annotations[0].text


def test_tabla_de_resultado_lleva_definiciones_y_color_del_nivel():
    row = pd.Series({"linea_promedio": 1000.0, "monto_total": np.nan, "tasa_impago": 0.2, "nivel_riesgo": "Crítico",
                     "alerta": "Revisión recomendada", "confianza": "Media", "estado": "evaluable", "motivo": ""})
    t = vp.result_rows(row)
    assert t["Resultado"].tolist() == ["1,000", "—", "20.0%", "Crítico", "Sí", "Media", "evaluable", "—"]
    assert (t["Qué significa"].iloc[:7] != "").all()
    fig = vp.result_table(row)
    assert fig.data[0].cells.fill.color[1][3] == vp.RISK_COLORS["Crítico"]


def test_pagina_html_y_lectura_del_lote(tmp_path):
    figs = [vp.line_comparison(300.0, 200.0, 150.0, "Oro"), vp.risk_traffic_light(0.05, "Bajo", THRESHOLDS)]
    path = save_html_page(figs, tmp_path / "f" / "ficha.html", "Ficha «Oro»")
    html = path.read_text(encoding="utf-8")
    assert html.count('class="plotly-graph-div"') == 2 and "<h1" in html and "Ficha «Oro»" in html
    pd.DataFrame({"alerta": [np.nan, "x"], "motivo": ["", np.nan]}).to_csv(tmp_path / "l.csv", index=False, encoding="utf-8")
    batch = read_batch_results(tmp_path / "l.csv")
    assert batch["alerta"].tolist() == ["", "x"] and batch["motivo"].tolist() == ["", ""]
