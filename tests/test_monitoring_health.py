"""Pruebas del monitoreo de salud del modelo (src/monitoring/health.py) y de sus gráficas (src/viz/monitoring.py)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import catalog as cat
from src.monitoring import health as mh
from src.viz import monitoring as vm

THRESHOLDS = {"obs_pred_estable": [0.95, 1.05], "obs_pred_revisar": [0.90, 1.10], "psi_revisar": 0.10,
              "psi_reentrenar": 0.25, "raros_revisar": 0.01, "raros_reentrenar": 0.05, "min_expuestas": 1000}


def test_psi_cero_con_mezcla_igual_y_formula():
    ref = pd.Series({"a": 0.5, "b": 0.5})
    assert mh.psi(ref, ref) == pytest.approx(0.0)
    cur = pd.Series({"a": 0.8, "b": 0.2})
    expected = (0.8 - 0.5) * np.log(0.8 / 0.5) + (0.2 - 0.5) * np.log(0.2 / 0.5)
    assert mh.psi(ref, cur) == pytest.approx(expected)
    # Una categoría nueva no rompe el logaritmo: se usa la participación mínima.
    assert np.isfinite(mh.psi(ref, pd.Series({"a": 0.5, "c": 0.5})))


def test_cuartil_del_score_compara_familias():
    rec, daria = cat.SCORES_BY_FAMILY[cat.RECALIBRATION], cat.SCORES_BY_FAMILY[cat.DARIA]
    df = pd.DataFrame({"STRATEGY": ["r.Reca champ", "r.Reca champ", "DARIA 1.6"], "SCORE_TAG": [rec[0], rec[-1], daria[-1]]})
    assert mh.score_bin(df).tolist() == ["0.00–0.25", "0.75–1.00", "0.75–1.00"]


def test_calibracion_por_vintage():
    f = pd.DataFrame({"VINTAGE": [1, 1, 2], "ENRACCTS": [100.0, 300.0, 50.0], "OVER30ACCTS": [10.0, 20.0, 5.0],
                      "p": [0.1, 0.05, 0.1]})
    c = mh.calibration_by_vintage(f, "p").set_index("VINTAGE")
    # Vintage 1: observados 30; esperados 100·0.1 + 300·0.05 = 25.
    assert c.loc[1, "obs_pred"] == pytest.approx(30 / 25) and c.loc[1, "tasa_predicha"] == pytest.approx(25 / 400)


def test_estados_y_peor():
    assert mh.calibration_status(1.02, 5000, THRESHOLDS)[0] == mh.STABLE
    assert mh.calibration_status(1.07, 5000, THRESHOLDS)[0] == mh.REVIEW
    assert mh.calibration_status(0.85, 5000, THRESHOLDS)[0] == mh.RETRAIN
    state, why = mh.calibration_status(1.0, 500, THRESHOLDS)
    assert state == mh.NO_EVIDENCE and "1,000" in why
    assert mh.calibration_status(float("nan"), float("nan"), THRESHOLDS)[1] == "la vintage aún no llega a 6 meses"
    assert mh.upper_status(0.05, 0.10, 0.25) == mh.STABLE and mh.upper_status(0.25, 0.10, 0.25) == mh.REVIEW
    assert mh.worst([mh.NO_EVIDENCE, mh.REVIEW, mh.STABLE]) == mh.REVIEW
    assert mh.worst([mh.NO_EVIDENCE]) == mh.NO_EVIDENCE


def _cohorts(vintage, segment, accounts):
    return {"VINTAGE": vintage, "STRATEGY": "r.Reca champ", "STRATEGY_SEGMENT": segment, "PRODUCT": "Oro",
            "CHANNEL": "TMK", "AGE_TAG": "01| Young < 25", "SCORE_TAG": "<130", "ACCOUNTS": accounts}


def test_perfiles_raros_y_tabla_de_salud():
    recent = pd.DataFrame([_cohorts(3, "Costco", 90.0), _cohorts(3, "Nuevo", 10.0), _cohorts(4, "Costco", 50.0)])
    keys = {("Recalibration", "Costco", "Oro", "TMK")}
    rare = mh.rare_share(recent, keys).set_index("VINTAGE")
    assert rare.loc[3, "fraccion_raros"] == pytest.approx(0.10) and rare.loc[3, "estrategia_raros"] == "r.Reca champ"
    assert rare.loc[4, "fraccion_raros"] == 0.0 and rare.loc[4, "estrategia_raros"] == ""

    cal = pd.DataFrame({"VINTAGE": [3], "expuestas": [2000.0], "obs_pred": [1.0]})
    mix = pd.DataFrame({"VINTAGE": [3, 4], "psi_max": [0.02, 0.30], "psi_variable": ["PRODUCT", "CHANNEL"]})
    h = mh.health_table(cal, mix, rare.reset_index(), [3, 4], THRESHOLDS).set_index("VINTAGE")
    assert h.loc[3, "estado"] == mh.RETRAIN and "10.0%" in h.loc[3, "motivo"]  # 10% raros > 5%
    assert h.loc[4, "estado_calibracion"] == mh.NO_EVIDENCE and h.loc[4, "estado"] == mh.RETRAIN  # PSI 0.30
    assert h["motivo"].str.len().gt(0).all()


def test_graficas_con_color_y_texto():
    h = pd.DataFrame({"VINTAGE": [3], "obs_pred": [np.nan], "estado_calibracion": [mh.NO_EVIDENCE], "psi_max": [0.3],
                      "psi_variable": ["canal"], "estado_mezcla": [mh.RETRAIN], "fraccion_raros": [0.0],
                      "estado_raros": [mh.STABLE], "estado": [mh.RETRAIN]})
    cells = vm.health_table_chart(h).data[0].cells
    assert cells.values[1][0] == mh.NO_EVIDENCE and cells.values[2][0] == "0.300 (canal) · Reentrenar"
    assert cells.fill.color[4][0] == vm.HEALTH_COLORS[mh.RETRAIN]
    total = pd.DataFrame({"VINTAGE": [1], "obs_pred": [1.0], "expuestas": [10.0]})
    fig = vm.calibration_chart(total.assign(STRATEGY="r.Reca champ"), total, THRESHOLDS)
    assert [t.name for t in fig.data] == ["Total", "r.Reca champ"]


def test_calibracion_sin_vintages_maduras_da_el_motivo():
    empty = mh.calibration_by_vintage(pd.DataFrame({"VINTAGE": [], "STRATEGY": [], "ENRACCTS": [], "OVER30ACCTS": [], "p": []}), "p")
    assert empty.empty
    fig = vm.calibration_chart(empty.assign(STRATEGY="x"), empty, THRESHOLDS)
    assert not fig.data and "Sin evidencia suficiente" in fig.layout.annotations[0].text


def _monitoring_script():
    """El script 01 de la 4C como módulo (su nombre empieza con número)."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "04c_monitoreo_y_planeacion" / "01_monitoreo_modelo.py"
    spec = importlib.util.spec_from_file_location("monitoreo_modelo", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_monitorea_el_modelo_publicado_sin_necesitar_sus_binarios(tmp_path):
    script = _monitoring_script()
    base = pd.DataFrame([_cohorts(202601, "Costco", 90.0), _cohorts(202604, "Costco", 95.0), _cohorts(202604, "Nuevo", 5.0)])
    base["SCORE_BIN"] = mh.score_bin(base)
    frame = pd.DataFrame([{**_cohorts(202601, "Costco", 90.0), "ENRACCTS": 80.0, "OVER30ACCTS": 8.0}])
    inputs = {"folder": tmp_path, "metadata": {"calibracion": {"a": 1.0, "b": 0.0}}, "base": base, "frame": frame}

    def predict(_):
        raise AssertionError("sin vintages maduras no se debe predecir")

    # Ninguna vintage posterior al entrenamiento ha madurado: no se lee el modelo (tmp_path está vacío).
    r = script.monitor(inputs, [202601], predict, "s3-x (modelo publicado)", THRESHOLDS)
    h = r["health"].iloc[0]
    assert h["estado_calibracion"] == mh.NO_EVIDENCE and h["fraccion_raros"] == pytest.approx(0.05)
    assert h["modelo_monitoreado"] == "s3-x (modelo publicado)" and h["entrenado_hasta"] == 202601
    assert list(script.calibration_table(r).columns)[:2] == ["VINTAGE", "expuestas"] and script.calibration_table(r).empty
