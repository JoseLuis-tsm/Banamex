"""Pruebas de las gráficas de contexto (src/viz/context.py) y de la frase de S4 (src/strategy/s4.py)."""

import numpy as np
import pandas as pd

from src.explain.phrases import causal_terms
from src.strategy.s4 import CHALLENGER, CHAMPION, NO_CONCLUSIVE, NO_EVIDENCE, comparison_phrase
from src.viz import context as vc


def _row(perfil, champ, daria, lo, hi, sugerencia, motivo="intervalo excluye cero y los dos métodos coinciden en el signo"):
    return {"PERFIL": perfil, "tasa_champ": champ, "tasa_daria": daria, "diferencia_m1": daria - champ, "ic_inferior": lo,
            "ic_superior": hi, "estimable": not np.isnan(lo), "cohortes_champ": 5, "cohortes_daria": 4,
            "sugerencia": sugerencia, "motivo": motivo}


def _decision():
    return pd.DataFrame([
        _row("Oro | TMK | 01| Young < 25", 0.05, 0.09, 0.01, 0.07, CHAMPION),
        _row("Oro | F2F | 01| Young < 25", 0.08, 0.04, -0.07, -0.01, CHALLENGER),
        _row("Joy | TMK | 01| Young < 25", 0.06, 0.07, -0.02, 0.04, NO_CONCLUSIVE, "el intervalo del método 1 incluye cero"),
        {"PERFIL": "Joy | F2F | 01| Young < 25", "sugerencia": NO_EVIDENCE, "motivo": "fuera del soporte común",
         "ic_inferior": np.nan, "ic_superior": np.nan},
    ])


def test_frase_de_s4_por_resultado_y_sin_lenguaje_causal():
    d = _decision()
    phrases = [comparison_phrase(r) for _, r in d.iterrows()]
    assert "+4.0 puntos" in phrases[0] and "(intervalo de +1.0 a +7.0 puntos)" in phrases[0] and phrases[0].endswith(f"{CHAMPION}.")
    assert phrases[1].endswith(f"{CHALLENGER}.")
    assert "incluye cero: sin diferencia concluyente." in phrases[2]
    assert phrases[3] == "Joy | F2F | 01| Young < 25: sin evidencia; fuera del soporte común."
    assert not any(causal_terms(p) for p in phrases)


def test_panorama_de_s4_solo_con_intervalo_y_ordenado():
    fig = vc.s4_overview(_decision())
    points = sorted((x, y) for t in fig.data for x, y in zip(t.x, t.y))
    assert [round(y, 6) for _, y in points] == [-4.0, 1.0, 4.0]  # 3 con intervalo, de menor a mayor
    assert {t.name for t in fig.data} == {f"{CHAMPION} (1)", f"{CHALLENGER} (1)", f"{NO_CONCLUSIVE} (1)"}
    assert any("1 perfiles no se grafican" in a.text for a in fig.layout.annotations)


def test_perfil_de_s4_y_curva_de_over30():
    fig = vc.s4_profile(pd.Series(_decision().iloc[0]))
    assert list(fig.data[0].y) == [0.05, 0.09] and "estrategia sugerida" in fig.layout.annotations[0].text
    curves = pd.DataFrame({"STRATEGY": ["r.Reca champ"] * 3 + ["DARIA 2.0"] * 2, "MOB": [0, 1, 2, 0, 1],
                           "tasa_over30_enr": [0.0, 0.01, 0.02, 0.0, 0.0]})
    fig = vc.over30_curve(curves, horizon=1, max_mob=1)
    assert [t.name for t in fig.data] == ["r.Reca champ"]  # DARIA 2.0 no es evaluable en riesgo
    assert list(fig.data[0].x) == [0, 1]
