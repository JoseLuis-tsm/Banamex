"""Pruebas del reporte ejecutivo: cifras (src/viz/report.py), página (report_page.py) y fuentes (src/export/report.py)."""

import re

import numpy as np
import pandas as pd

from src.monitoring.early import ABOVE, IN_LINE, NOT_EVALUABLE
from src.monitoring.health import NO_EVIDENCE as NO_HEALTH_EVIDENCE, RETRAIN, STABLE
from src.strategy.s4 import CHAMPION, NO_CONCLUSIVE, NO_EVIDENCE
from src.export.report import batch_scope
from src.viz import report as vr
from src.viz.report_page import build_report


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


def test_sin_tasa_no_inventa_cifra():
    batch, decision, health, early = _sources()
    no_rate = batch.assign(tasa_impago=np.nan, nivel_riesgo=None)
    items = dict((t, v) for t, v, _ in vr.tiles(vr.key_numbers(no_rate, decision, health, early)))
    assert items["Tasa de impago esperada del lote"] == "Sin dato"


def test_sin_monitoreo_ni_lectura_temprana_el_reporte_dice_por_que():
    batch, decision, _, _ = _sources()
    items = {t: (v, note) for t, v, note in vr.tiles(vr.key_numbers(batch, decision, None, None))}
    assert items["Salud del modelo"] == ("Sin dato", vr.NO_HEALTH)
    assert items["Lectura temprana"] == ("Sin dato", vr.NO_EARLY)


# ===== Página =====
def _page_sources():
    """Lote con dimensiones: dos perfiles con tasa (uno Crítico) y uno de DARIA 2.0 sin tasa."""
    batch, _, health, early = _sources()
    batch = batch.assign(VINTAGE=[202512, 202601, 202608], STRATEGY=["r.Reca champ", "DARIA 1.6", "DARIA 2.0"],
                         STRATEGY_SEGMENT=["S1", "S2", "S2"], PRODUCT=["Oro", "Joy", "Joy"], CHANNEL=["TMK", "F2F", "F2F"],
                         AGE_TAG=["02| Young 25-30"] * 3, SCORE_TAG=["141-150", "a.<=154", "a.<=154"],
                         confianza=["Alta", "Baja", "No aplica"], modelo_s1="s1-x", modelo_s3="s3-x", datos_sha256="abc")
    decision = pd.DataFrame({"PERFIL": ["Oro | TMK | 02| Young 25-30", "Joy | F2F | 02| Young 25-30", "Otro | F2F | 02| Young 25-30"],
                             "tasa_champ": [0.05, 0.04, 0.04], "tasa_daria": [0.08, 0.06, 0.06], "diferencia_m1": [0.03, 0.02, 0.02],
                             "ic_inferior": [0.01, 0.01, 0.01], "ic_superior": [0.05, 0.03, 0.03],
                             "sugerencia": [CHAMPION, CHAMPION, CHAMPION], "motivo": ["m"] * 3})
    health = health.assign(estado_calibracion=NO_HEALTH_EVIDENCE, obs_pred=np.nan, estado_mezcla=STABLE, psi_max=0.01, psi_variable="score",
                           estado_raros=STABLE, fraccion_raros=0.0, motivo="prueba")
    early = pd.DataFrame({"VINTAGE": [202604], "STRATEGY": ["DARIA 1.6"], "MOB": [5], "oe": [np.nan], "rango_bajo": [np.nan],
                          "rango_alto": [np.nan], "lectura": [NOT_EVALUABLE], "motivo": ["sin referencia"]})
    return batch, decision, health, early


def test_la_pagina_es_autocontenida_escapa_y_avisa_del_modelo():
    html = build_report(*_page_sources(), title="<script>x</script>", scope=["A & B"])
    assert "<script>x</script>" not in html and "&lt;script&gt;x" in html and "A &amp; B" in html
    assert "<script src=" not in html and "<link" not in html  # funciona sin internet
    for section in ("resumen", "credito", "riesgo", "revision", "estrategias", "modelo", "alcance"):
        assert f'<section id="{section}"' in html
    assert "No uses las tasas de impago de este reporte." in html  # la última vintage sale en Reentrenar
    assert "sin referencia" in html and "DARIA 2.0" in html


def test_s4_del_reporte_solo_cuenta_los_perfiles_del_lote():
    batch, decision, _, _ = _page_sources()
    own = vr.decision_for(batch, decision)
    assert len(own) == 2 and vr.key_numbers(batch, own, None, None)["s4_perfiles"] == 2
    texts = " ".join(f["texto"] for f in vr.findings(batch, own, vr.key_numbers(batch, own, None, None)))
    assert "30 cuentas planeadas van con la otra estrategia" in texts  # la de DARIA 1.6; DARIA 2.0 no se compara


def test_los_desgloses_suman_el_lote():
    batch, _, _, _ = _page_sources()
    groups, levels = vr.group_table(batch, "PRODUCT"), vr.level_shares(batch)
    assert groups["grupo"].tolist() == ["Joy", "Oro"] and groups["credito_total"].sum() == 85_000.0
    assert groups["alertas"].sum() == 1 and groups["perfiles"].sum() == len(batch)
    assert levels["perfiles"].sum() == 3 and levels["cuentas"].sum() == 45 and levels["fraccion_credito"].sum() == 1.0
    assert groups.set_index("grupo").loc["Joy", ["Bajo", "Sin tasa"]].tolist() == [30 / 35, 5 / 35]


def test_reporte_sin_cuentas_sin_monitoreo_y_sin_s4_dice_por_que():
    batch, decision, _, _ = _page_sources()
    html = build_report(batch.assign(cuentas_planeadas=np.nan, monto_total=np.nan), decision.head(0), None, None)
    assert "$0" not in _visible(html)  # sin cifra no se escribe cero
    assert vr.NO_ACCOUNTS in html and vr.NO_HEALTH in html and vr.NO_EARLY in html
    assert "Sin evidencia: los perfiles del lote" in html and "nan" not in _visible(html)


def test_reporte_de_un_solo_perfil_sin_tasa():
    batch, decision, health, early = _page_sources()
    html = build_report(batch.iloc[[2]], decision, health, early)
    assert "La tasa de impago del lote no se puede estimar." in html and "nan" not in _visible(html)


def test_la_portada_no_muestra_vintages_que_el_usuario_no_dio():
    batch, _, _, _ = _page_sources()
    assert batch_scope(batch, "Lote") == ["Lote", "Vintages 202512 a 202608."]
    assert batch_scope(batch.assign(sin_vintage=True), "Lote") == ["Lote"]


def _visible(html: str) -> set:
    """Palabras visibles de la página, en minúsculas: sin estilos, scripts ni etiquetas."""
    text = re.sub(r"<(script|style)\b.*?</\1>", " ", html[html.rindex("<header"):], flags=re.S)
    return set(re.findall(r"[a-zá-úñ0-9$%.]+", re.sub(r"<[^>]+>", " ", text).lower()))
