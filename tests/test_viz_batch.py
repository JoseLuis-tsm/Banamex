"""Pruebas del resumen de supervisión (src/export/tables.py) y de la vista de un lote (src/viz/batch.py)."""

import numpy as np
import pandas as pd
import pytest

from src.export import tables as et
from src.viz import batch as vb


@pytest.fixture
def results():
    """Lote pequeño con todos los casos: niveles, sin tasa, alerta y dos productos."""
    return pd.DataFrame({
        "STRATEGY": ["r.Reca champ", "r.Reca champ", "DARIA 1.6", "DARIA 2.0", "r.Reca champ"],
        "PRODUCT": ["Oro", "Oro", "Clasica", "Clasica", "Clasica"],
        "CHANNEL": ["TMK", "Internet", "TMK", "TMK", "TMK"],
        "AGE_TAG": ["01| Young < 25"] * 5, "SCORE_TAG": ["<130"] * 5, "VINTAGE": [202601] * 5,
        "tasa_impago": [0.02, 0.20, 0.08, np.nan, 0.04],
        "nivel_riesgo": ["Bajo", "Crítico", "Medio", None, "Bajo"],
        "alerta": ["", "Revisión recomendada", "", "", ""],
        "confianza": ["Alta", "Baja", "Media", "No aplica", "Alta"],
        "estado": ["evaluable", "evaluable", "evaluable", "no evaluable en riesgo", "evaluable"],
        "cuentas_planeadas": [10.0, 30.0, 20.0, 5.0, 30.0],
    })


def test_resumen_total_cubre_todo_el_lote(results):
    s = et.supervision_summary(results)
    assert (s.groupby("Indicador")["Perfiles"].sum() == len(results)).all()
    risk = s[s["Indicador"] == "Nivel de riesgo"].set_index("Categoría")
    assert risk["Perfiles"].tolist() == [2, 1, 0, 1, 1]  # Bajo, Medio, Alto (0, aparece), Crítico, Sin tasa
    assert risk.loc["Bajo", "% de perfiles"] == pytest.approx(40.0)
    assert risk.loc["Bajo", "Cuentas planeadas"] == 40.0
    alert = s[s["Indicador"] == "Alerta de revisión"].set_index("Categoría")["Perfiles"]
    assert alert[et.WITH_ALERT] == 1 and alert[et.WITHOUT_ALERT] == 4


def test_resumen_por_dimension_y_errores(results):
    s = et.supervision_summary(results, by="PRODUCT")
    assert set(s["Dimensión"]) == {"Producto"} and set(s["Grupo"]) == {"Oro", "Clasica"}
    oro = s[(s["Grupo"] == "Oro") & (s["Indicador"] == "Estado")]
    assert oro["% de perfiles"].sum() == pytest.approx(100.0)
    with pytest.raises(ValueError):
        et.supervision_summary(results, by="SCORE_TAG")
    bad = results.assign(confianza=["Alta", "Altísima", "Media", "No aplica", "Alta"])
    with pytest.raises(ValueError):
        et.supervision_summary(bad)


def test_conteos_con_color_y_texto(results):
    fig = vb.counts_chart(et.supervision_summary(results), "Nivel de riesgo")
    bar = fig.data[0]
    assert list(bar.x) == ["Bajo", "Medio", "Alto", "Crítico", "Sin tasa"]
    assert bar.marker.color[3] == vb.RISK_COLORS["Crítico"] and bar.text[0] == "2 (40.0%)"


def test_tabla_de_alertas_ordenada_por_tasa(results):
    fig = vb.alerts_table(results)
    assert "1 en total" in fig.layout.title.text and fig.data[0].cells.values[6][0] == "20.0%"
    empty = vb.alerts_table(results[results["nivel_riesgo"] != "Crítico"])
    assert not empty.data


def test_mapa_de_calor_pondera_por_cuentas(results):
    fig = vb.rate_heatmap(results)
    z = pd.DataFrame(fig.data[0].z, index=fig.data[0].y, columns=fig.data[0].x)
    # Clasica × TMK: (0.08·20 + 0.04·30) / 50; el perfil sin tasa no cuenta.
    assert z.loc["Clasica", "TMK"] == pytest.approx((0.08 * 20 + 0.04 * 30) / 50)
    assert np.isnan(z.loc["Clasica", "Internet"]) and z.loc["Oro", "Internet"] == pytest.approx(0.20)


def test_lote_sin_cuentas_planeadas_no_muestra_nan_ni_ceros(results):
    empty = results.assign(cuentas_planeadas=np.nan)
    s = et.supervision_summary(empty)
    with_profiles = s["Perfiles"] > 0
    assert s.loc[with_profiles, "Cuentas planeadas"].isna().all() and (s.loc[~with_profiles, "Cuentas planeadas"] == 0).all()
    alerts = vb.alerts_table(empty)
    assert any("Sin dato" in list(column) for column in alerts.data[0].cells["values"])
    heat = vb.rate_heatmap(empty)
    assert not heat.data and "cuentas planeadas" in heat.layout.annotations[0].text.replace("<br>", " ")
    for indicator in et.INDICATORS:
        assert not any("nan" in str(v) for v in vb.counts_chart(s, indicator).data[0].customdata[:, 0])
