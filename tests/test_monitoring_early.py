"""Pruebas de la lectura temprana de vintages inmaduras (src/monitoring/early.py) y su gráfica."""

import numpy as np
import pandas as pd
import pytest

from src.monitoring import early as me
from src.viz.monitoring import early_chart

THRESHOLDS = {"min_expuestas": 100, "min_vintages_referencia": 3}


def _cohort(vintage, mob, enr, over30, product="Oro", score="<130", strategy="r.Reca champ"):
    return {"VINTAGE": vintage, "STRATEGY": strategy, "STRATEGY_SEGMENT": "Costco", "PRODUCT": product, "CHANNEL": "TMK",
            "AGE_TAG": "01| Young < 25", "SCORE_TAG": score, "MOB": mob, "ENRACCTS": enr, "OVER30ACCTS": over30}


def test_observado_contra_esperado_con_su_mezcla():
    ref = pd.DataFrame([_cohort(1, 2, 100, 10), _cohort(1, 2, 100, 2, product="Joy")])  # Oro 10%, Joy 2%
    own = pd.DataFrame([_cohort(9, 2, 50, 6), _cohort(9, 2, 150, 3, product="Joy"), _cohort(9, 2, 20, 1, product="Clasica")])
    r = me.actual_vs_expected(own, ref)
    # Esperado = 50·0.10 + 150·0.02 = 8; observado = 6 + 3 (Clasica no tiene referencia y no entra).
    assert r["esperado"] == pytest.approx(8.0) and r["observado"] == 9.0 and r["oe"] == pytest.approx(9 / 8)
    assert r["cobertura"] == pytest.approx(200 / 220)
    assert np.isnan(me.actual_vs_expected(own, pd.DataFrame([_cohort(1, 2, 100, 0)]))["oe"])


def test_rango_habitual_y_lectura():
    rows = [_cohort(v, 2, 100, k) for v, k in ((1, 10), (2, 12), (3, 8), (4, 10))]
    lo, hi, n = me.usual_band(pd.DataFrame(rows), [1, 2, 3, 4])
    assert n == 4 and lo < 1 < hi
    assert me.reading(1.5, lo, hi) == me.ABOVE and me.reading(0.5, lo, hi) == me.BELOW and me.reading(1.0, lo, hi) == me.IN_LINE


def test_lecturas_sin_evidencia_y_no_evaluables():
    mature = [202501, 202502, 202503, 202504]
    rows = [_cohort(v, 5, 200, k) for v, k in zip(mature, (20, 24, 16, 20))]
    rows += [_cohort(202604, 5, 200, 40), _cohort(202609, 0, 200, 0), _cohort(202608, 1, 200, 2, strategy="DARIA 2.0"),
             _cohort(202604, 5, 200, 20, strategy="DARIA 1.6")]
    t = me.early_reading(pd.DataFrame(rows), [202604, 202608, 202609], mature, THRESHOLDS).set_index(["VINTAGE", "STRATEGY"])
    assert t.loc[(202604, "r.Reca champ"), "lectura"] == me.ABOVE and t.loc[(202604, "r.Reca champ"), "oe"] == pytest.approx(2.0)
    assert t.loc[(202604, "DARIA 1.6"), "lectura"] == me.NO_EVIDENCE and "0 vintages maduras" in t.loc[(202604, "DARIA 1.6"), "motivo"]
    assert t.loc[(202608, "DARIA 2.0"), "lectura"] == me.NOT_EVALUABLE
    assert t.loc[(202609, "r.Reca champ"), "lectura"] == me.NO_EVIDENCE and "MOB 0" in t.loc[(202609, "r.Reca champ"), "motivo"]
    fig = early_chart(t.reset_index())
    assert [tr.name for tr in fig.data] == ["Rango habitual (5% a 95%)", me.ABOVE]
    assert me.coverage_note(t.reset_index().dropna(subset=["cobertura"])) is None
