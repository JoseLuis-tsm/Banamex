"""Pruebas del reporte ejecutivo (src/viz/report.py) y del encabezado opcional de save_html_page."""

import numpy as np
import pandas as pd

from src.monitoring.early import ABOVE, IN_LINE, NOT_EVALUABLE
from src.monitoring.health import RETRAIN, STABLE
from src.strategy.s4 import CHAMPION, NO_CONCLUSIVE, NO_EVIDENCE
from src.utils.charts import save_html_page
from src.viz import report as vr


def _sources():
    batch = pd.DataFrame({"cuentas_planeadas": [10.0, 30.0, 5.0], "linea_promedio": [1000.0, 2000.0, 3000.0],
                          "monto_total": [10_000.0, 60_000.0, 15_000.0], "tasa_impago": [0.2, 0.05, np.nan],
                          "nivel_riesgo": ["Crítico", "Bajo", None], "alerta": ["Revisión recomendada", "", ""],
                          "estado": ["evaluable", "evaluable", "no evaluable en riesgo"], "motivo": ["", "", "DARIA 2.0"]})
    decision = pd.DataFrame({"sugerencia": [CHAMPION, NO_CONCLUSIVE, NO_EVIDENCE]})
    health = pd.DataFrame({"VINTAGE": [202510, 202511], "estado": [STABLE, RETRAIN],
                           "modelo_monitoreado": ["s3-x (modelo de evaluación)"] * 2, "entrenado_hasta": [202508] * 2})
    early = pd.DataFrame({"lectura": [ABOVE, IN_LINE, NOT_EVALUABLE]})
    return batch, decision, health, early


def test_cifras_clave_salen_de_sus_fuentes():
    n = vr.key_numbers(*_sources())
    assert n["alertas"] == 1 and n["credito_total"] == 85_000.0
    assert n["tasa_mezcla"] == (10 * 0.2 + 30 * 0.05) / 40 and n["fraccion_con_tasa"] == 40 / 45
    assert (n["s4_champ"], n["s4_daria"], n["s4_sin_diferencia"]) == (1, 0, 1)
    assert n["salud_ultimo_estado"] == RETRAIN and n["salud_estable"] == 1 and n["temprana_encima"] == 1


def test_tarjetas_dicen_el_modelo_y_lo_que_queda_fuera():
    items = dict((t, (v, note)) for t, v, note in vr.tiles(vr.key_numbers(*_sources())))
    assert items["Tasa de impago esperada del lote"][0] == "8.8%"
    assert "89% de las cuentas" in items["Tasa de impago esperada del lote"][1]
    assert "s3-x (modelo de evaluación), entrenado hasta 202508" in items["Salud del modelo"][1]
    assert items["Perfiles con estrategia sugerida (S4)"][0] == "1 de 3"


def test_sin_tasa_no_inventa_cifra_y_html_escapado(tmp_path):
    batch, decision, health, early = _sources()
    no_rate = batch.assign(tasa_impago=np.nan, nivel_riesgo=None)
    items = dict((t, v) for t, v, _ in vr.tiles(vr.key_numbers(no_rate, decision, health, early)))
    assert items["Tasa de impago esperada del lote"] == "Sin dato"
    html = vr.intro_html(["<script>"], [("A & B", "1", "nota")])
    assert "&lt;script&gt;" in html and "A &amp; B" in html
    page = save_html_page([], tmp_path / "r.html", "Título", html).read_text(encoding="utf-8")
    assert page.index("<h1") < page.index("A &amp; B")


def test_sin_monitoreo_ni_lectura_temprana_el_reporte_dice_por_que():
    batch, decision, _, _ = _sources()
    items = {t: (v, note) for t, v, note in vr.tiles(vr.key_numbers(batch, decision, None, None))}
    assert items["Salud del modelo"] == ("Sin dato", vr.NO_HEALTH)
    assert items["Lectura temprana"] == ("Sin dato", vr.NO_EARLY)
