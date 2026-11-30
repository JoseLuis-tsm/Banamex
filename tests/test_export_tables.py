"""Pruebas de las exportaciones para personas (src/export/tables.py) y de suggestion_for (src/strategy/s4.py)."""

import numpy as np
import pandas as pd
import pytest

from src.export import tables as et
from src.export.files import write_csv_for_people
from src.strategy.s4 import CHAMPION, NO_CONCLUSIVE, NO_EVIDENCE, NOT_RISK_EVALUABLE, suggestion_for


def _results():
    """Lote evaluado de 3 perfiles: evaluable, DARIA 2.0 y un perfil fuera de la ventana de S4."""
    base = {"VINTAGE": 202601, "STRATEGY_SEGMENT": "Costco", "CHANNEL": "TMK", "AGE_TAG": "01| Young < 25", "SCORE_TAG": "<130",
            "modelo_s1": "s1-x", "modelo_s3": "s3-x", "datos_sha256": "abc", "horizonte_mob": 6}
    rows = [
        {**base, "STRATEGY": "r.Reca champ", "PRODUCT": "Oro", "linea_promedio": 1000.5, "cuentas_planeadas": 10.0,
         "monto_total": 10005.0, "tasa_impago": 0.0712345, "nivel_riesgo": "Medio", "alerta": "", "confianza": "Alta",
         "cuentas_similares": 1500.0, "estado": "evaluable", "motivo": ""},
        {**base, "STRATEGY": "DARIA 2.0", "PRODUCT": "Oro", "linea_promedio": 900.0, "cuentas_planeadas": 5.0, "monto_total": 4500.0,
         "tasa_impago": np.nan, "nivel_riesgo": None, "alerta": "", "confianza": "No aplica", "cuentas_similares": 40.0,
         "estado": "no evaluable en riesgo", "motivo": "DARIA 2.0 solo tiene MOB 0 y 1"},
        {**base, "STRATEGY": "r.Reca champ", "PRODUCT": "Joy", "linea_promedio": 800.0, "cuentas_planeadas": 3.0, "monto_total": 2400.0,
         "tasa_impago": 0.2, "nivel_riesgo": "Crítico", "alerta": "Revisión recomendada", "confianza": "Baja",
         "cuentas_similares": 10.0, "estado": "evaluable", "motivo": ""},
    ]
    return pd.DataFrame(rows)


def _decision():
    return pd.DataFrame([
        {"PERFIL": "Oro | TMK | 01| Young < 25", "cohortes_champ": 5, "cohortes_daria": 4, "tasa_champ": 0.05, "tasa_daria": 0.09,
         "diferencia_m1": 0.04, "ic_inferior": 0.01, "ic_superior": 0.07, "estimable": True, "concluyente": True,
         "diferencia_m2": 0.03, "mismo_signo": True, "sugerencia": CHAMPION, "motivo": "intervalo excluye cero"},
        {"PERFIL": "Clasica | TMK | 01| Young < 25", "cohortes_champ": 5, "cohortes_daria": 4, "tasa_champ": 0.06, "tasa_daria": 0.07,
         "diferencia_m1": 0.01, "ic_inferior": -0.02, "ic_superior": 0.04, "estimable": True, "concluyente": False,
         "diferencia_m2": 0.01, "mismo_signo": True, "sugerencia": NO_CONCLUSIVE, "motivo": "el intervalo del método 1 incluye cero"},
    ])


def test_sugerencia_por_perfil_de_comparacion():
    s = suggestion_for(_results(), _decision())
    assert s["sugerencia"].tolist() == [CHAMPION, NOT_RISK_EVALUABLE, NO_EVIDENCE]
    assert (s["motivo_sugerencia"] != "").all()


def test_resultados_del_lote_copian_las_cifras_de_origen(tmp_path):
    source = _results()
    table = et.results_table(source, _decision())
    assert list(table.columns) == list(et.RESULT_COLUMNS.values())
    back = pd.read_csv(write_csv_for_people(table, tmp_path / "r.csv"), encoding="utf-8")
    for column, name in et.RESULT_COLUMNS.items():
        if column in source and pd.api.types.is_float_dtype(source[column]):
            assert np.allclose(back[name], source[column], rtol=1e-12, equal_nan=True), name
    assert back["Estrategia sugerida (S4)"].tolist() == [CHAMPION, NOT_RISK_EVALUABLE, NO_EVIDENCE]
    assert "7.1%" in back.loc[0, "Frase de lectura"] and back.loc[2, "Frase de lectura"].endswith("Revisión recomendada")


def test_explicaciones_y_s4_conservan_las_cifras(tmp_path):
    factors = pd.DataFrame([{"fila": 0, "VINTAGE": 202601, "STRATEGY": "r.Reca champ", "STRATEGY_SEGMENT": "Costco", "PRODUCT": "Oro",
                             "CHANNEL": "TMK", "AGE_TAG": "01| Young < 25", "SCORE_TAG": "<130", "salida": "S1", "variable": "PRODUCT",
                             "etiqueta": "Producto", "valor": "Oro", "contribucion": 0.3, "factor": np.exp(0.3), "direccion": "sube",
                             "frase": "Producto «Oro»: ..."}])
    e = et.explanations_table(factors, "nota")
    assert e.loc[0, "Salida"] == "S1 · línea promedio" and e.loc[0, "Contribución"] == 0.3 and e.loc[0, "Nota"] == "nota"
    s4 = et.s4_table(_decision())
    back = pd.read_csv(write_csv_for_people(s4, tmp_path / "s4.csv"), encoding="utf-8")
    for column, name in et.S4_COLUMNS.items():
        if column in _decision() and pd.api.types.is_float_dtype(_decision()[column]):
            assert back[name].tolist() == pytest.approx(_decision()[column].tolist())
    assert back["Frase de lectura"].str.contains("puntos porcentuales").all()
