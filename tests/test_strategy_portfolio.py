"""Pruebas del planeador de colocación (src/strategy/portfolio.py) y de sus gráficas (src/viz/portfolio.py)."""

import numpy as np
import pandas as pd
import pytest

from src.strategy import portfolio as pf
from src.viz import portfolio as vp


def _mix():
    """Tres perfiles evaluados: dos con tasa y uno no evaluable en riesgo (DARIA 2.0)."""
    return pd.DataFrame({
        "cuentas_planeadas": [100.0, 300.0, 50.0],
        "linea_promedio": [10_000.0, 20_000.0, 30_000.0],
        "monto_total": [1_000_000.0, 6_000_000.0, 1_500_000.0],
        "tasa_impago": [0.10, 0.06, np.nan],
        "nivel_riesgo": ["Alto", "Bajo", None],
        "confianza": ["Alta", "Media", "No aplica"],
        "estado": ["evaluable", "evaluable", "no evaluable en riesgo"],
        "motivo": ["", "", "DARIA 2.0 solo tiene MOB 0 y 1"],
    })


def test_cifras_de_la_mezcla():
    s = pf.summarize_mix(_mix())
    assert s["credito_total"] == 8_500_000.0 and s["linea_promedio"] == pytest.approx(8_500_000 / 450)
    # Tasa ponderada por cuentas planeadas, solo con los perfiles que tienen tasa.
    assert s["tasa_mezcla"] == pytest.approx((100 * 0.10 + 300 * 0.06) / 400)
    assert s["over30_por_1000"] == pytest.approx(1000 * s["tasa_mezcla"])
    assert s["cuentas_sin_tasa"] == 50.0 and s["cuentas_con_tasa"] == 400.0


def test_sin_perfiles_con_tasa_no_inventa_cero():
    m = _mix().iloc[[2]]
    s = pf.summarize_mix(m)
    assert np.isnan(s["tasa_mezcla"]) and np.isnan(s["over30_por_1000"])
    assert "No se puede estimar la tasa" in pf.mix_phrase("X", m)


def test_comparacion_limite_y_niveles():
    a, b = _mix(), _mix().iloc[[1, 2]]
    t = pf.compare_mixes({"A": a, "B": b}, limit=0.07).set_index("Indicador")
    rate = pf.SUMMARY_LABELS["tasa_mezcla"]
    assert t.loc[rate, "Diferencia (B − A)"] == pytest.approx(0.06 - 0.07)
    limit_row = t.iloc[-1]
    assert limit_row["A"] == "No" and limit_row["B"] == "No" and limit_row["Diferencia (B − A)"] == ""
    assert pf.compare_mixes({"A": a}, limit=0.065).iloc[-1]["A"] == "Sí"
    lv = pf.level_table({"A": a})
    risk = lv[lv["Indicador"] == "Nivel de riesgo"].set_index("Categoría")["Cuentas planeadas"]
    assert risk["Alto"] == 100 and risk["Bajo"] == 300 and risk[pf.NO_RATE] == 50 and risk["Crítico"] == 0


def test_frase_dice_que_quedo_fuera():
    phrase = pf.mix_phrase("A", _mix(), limit=0.07)
    assert "7.0%" in phrase and "de cada 1,000 cuentas expuestas" in phrase
    assert "50 cuentas no tienen tasa (todas por «no evaluable en riesgo»)" in phrase and "89%" in phrase
    assert pf.excluded_profiles(_mix())["cuentas_planeadas"].tolist() == [50.0]


def test_graficas():
    table = pf.compare_mixes({"A": _mix(), "B": _mix()}, limit=0.07)
    cells = vp.comparison_chart(table).data[0].cells.values
    rate_row = list(cells[0]).index(pf.SUMMARY_LABELS["tasa_mezcla"])
    assert cells[1][rate_row] == "7.00%" and cells[3][rate_row] == "+0.00%"
    fig = vp.levels_chart(pf.level_table({"A": _mix()}))
    assert [t.name for t in fig.data] == ["Bajo", "Medio", "Alto", "Crítico", pf.NO_RATE]


def test_perfiles_sin_cuentas_planeadas_no_contaminan_las_cifras():
    mix = _mix()
    mix.loc[0, ["cuentas_planeadas", "monto_total"]] = np.nan
    s = pf.summarize_mix(mix)
    assert s["perfiles"] == 3 and s["perfiles_sin_cuentas"] == 1 and s["cuentas_planeadas"] == 350.0
    assert s["tasa_mezcla"] == pytest.approx(0.06) and s["credito_total"] == 7_500_000.0
    assert "1 de ellos no trae cuentas planeadas" in pf.mix_phrase("A", mix)


def test_frase_sin_ninguna_cuenta_planeada_o_sin_perfiles():
    mix = _mix().assign(cuentas_planeadas=np.nan, monto_total=np.nan)
    phrase = pf.mix_phrase("A", mix)
    assert "ningún perfil trae cuentas planeadas" in phrase and "nan" not in phrase
    assert np.isnan(pf.summarize_mix(mix)["cuentas_planeadas"])
    assert "no queda ningún perfil" in pf.mix_phrase("A", _mix().iloc[:0])
    assert "suman cero" in pf.mix_phrase("A", _mix().assign(cuentas_planeadas=0.0, monto_total=0.0))
