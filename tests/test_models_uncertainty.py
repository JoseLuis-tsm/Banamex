"""Pruebas de los rangos de incertidumbre (src/models/uncertainty.py), su exportación y sus gráficas."""

import numpy as np
import pandas as pd
import pytest

from src.export.tables import RANGE_COLUMNS, results_table
from src.models import uncertainty as mu
from src.viz.ranges import range_examples, width_by_confidence


def test_multiplicidad_suma_el_numero_de_vintages_y_se_repite():
    vintages = [202401, 202402, 202403, 202404]
    a = mu.vintage_multiplicity(vintages, np.random.default_rng(42))
    b = mu.vintage_multiplicity(vintages, np.random.default_rng(42))
    assert a == b and sum(a.values()) == len(vintages) and set(a) == set(vintages)


def _s1_train():
    rows = []
    for v, line in ((202401, 1000.0), (202402, 2000.0), (202403, 3000.0)):
        rows.append({"VINTAGE": v, "PRODUCT": "Oro", "SCORE_TAG": "<130", "ACCOUNTS": 10.0, "CREDITLINESAMTS": 10 * line})
    return pd.DataFrame(rows)


def test_replicas_de_s1_quedan_entre_las_lineas_por_vintage():
    profiles = pd.DataFrame({"PRODUCT": ["Oro", "Oro"], "SCORE_TAG": ["<130", "<130"]})
    reps = mu.s1_replicas(_s1_train(), [["PRODUCT", "SCORE_TAG"], ["PRODUCT"], []], profiles, 50, seed=42)
    assert reps.shape == (50, 2) and np.allclose(reps[:, 0], reps[:, 1])
    assert reps.min() >= 1000 and reps.max() <= 3000
    lo, hi = mu.percentile_range(reps)
    assert (lo <= hi).all() and mu.inside_share(np.array([2000.0, 2000.0]), lo, hi) == 1.0


def test_dentro_del_rango_ignora_perfiles_sin_valor():
    value = np.array([1.0, np.nan, 5.0])
    assert mu.inside_share(value, np.array([0.0, 0.0, 0.0]), np.array([2.0, 2.0, 2.0])) == pytest.approx(0.5)


def test_exportacion_agrega_los_rangos_solo_si_existen():
    batch = pd.DataFrame([{
        "VINTAGE": 202601, "STRATEGY": "r.Reca champ", "STRATEGY_SEGMENT": "Costco", "PRODUCT": "Oro", "CHANNEL": "TMK",
        "AGE_TAG": "01| Young < 25", "SCORE_TAG": "<130", "linea_promedio": 1000.0, "cuentas_planeadas": 10.0,
        "monto_total": 10000.0, "tasa_impago": 0.07, "nivel_riesgo": "Medio", "alerta": "", "confianza": "Alta",
        "cuentas_similares": 1500.0, "estado": "evaluable", "motivo": "", "modelo_s1": "s1-x", "modelo_s3": "s3-x",
        "datos_sha256": "abc", "horizonte_mob": 6}])
    decision = pd.DataFrame([{"PERFIL": "Joy | Branch | 03| Mature >30", "sugerencia": "Sin evidencia", "motivo": "sin cohortes"}])
    plain = results_table(batch, decision)
    assert not set(RANGE_COLUMNS.values()) & set(plain.columns)
    with_ranges = batch.assign(linea_rango_bajo=900.0, linea_rango_alto=1100.0, tasa_rango_bajo=0.06, tasa_rango_alto=0.08)
    table = results_table(with_ranges, decision)
    assert list(table.columns[-4:]) == list(RANGE_COLUMNS.values()) and table.iloc[0, -1] == 0.08


def test_graficas_de_rangos():
    d = pd.DataFrame({"STRATEGY": ["r.Reca champ"] * 3, "PRODUCT": ["Oro"] * 3, "CHANNEL": ["TMK"] * 3, "SCORE_TAG": ["<130"] * 3,
                      "tasa_impago": [0.05, 0.10, np.nan], "tasa_rango_bajo": [0.04, 0.08, np.nan],
                      "tasa_rango_alto": [0.06, 0.13, np.nan], "nivel_riesgo": ["Bajo", "Alto", None],
                      "confianza": ["Alta", "Baja", "No aplica"]})
    fig = range_examples(d.iloc[:2])
    assert [t.name for t in fig.data] == ["Bajo", "Alto"]
    assert list(fig.data[1].error_x.array) == pytest.approx([0.03])
    boxes = width_by_confidence(d)
    assert [t.name for t in boxes.data] == ["Alta (1 perfiles)", "Baja (1 perfiles)"]
