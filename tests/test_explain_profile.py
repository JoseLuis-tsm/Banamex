"""Pruebas de la explicación de perfiles para la interfaz (src/explain/profile.py)."""

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from src.explain import profile as ep
from src.explain.phrases import causal_terms
from src.explain.shap_values import shap_by_variable
from src.features.engineering import build_features, feature_columns
from src.models.baselines import RatioBaseline


def _p(product, score, **kw):
    base = {"VINTAGE": 202601, "STRATEGY": "r.Reca champ", "STRATEGY_SEGMENT": "Costco", "PRODUCT": product, "CHANNEL": "Costco",
            "AGE_TAG": "01| Young < 25", "SCORE_TAG": score}
    return {**base, **kw}


@pytest.fixture
def s1_model():
    train = pd.DataFrame([
        _p("Oro", "<130", ACCOUNTS=10, CREDITLINESAMTS=1_000),       # r_ps = 100
        _p("Oro", "130-140", ACCOUNTS=10, CREDITLINESAMTS=3_000),    # r_ps = 300; r_Oro = 200
        _p("Clasica", "<130", ACCOUNTS=20, CREDITLINESAMTS=2_000),   # r_ps = r_Clasica = 100
    ])  # global = 6000 / 40 = 150
    return RatioBaseline([["PRODUCT", "SCORE_TAG"], ["PRODUCT"], []], "CREDITLINESAMTS", "ACCOUNTS").fit(train)


@pytest.fixture
def booster():
    rng = np.random.default_rng(42)
    n = 300
    df = pd.DataFrame([_p(rng.choice(["Oro", "Clasica"]), rng.choice(["<130", "151-160", "190+"])) for _ in range(n)])
    x = build_features(df)
    y = np.clip(0.15 - 0.1 * x["SCORE_POSICION"] + 0.03 * (df["PRODUCT"] == "Oro") + rng.normal(0, 0.01, n), 0.01, 0.9)
    return xgb.train({"objective": "binary:logistic", "max_depth": 2, "seed": 42},
                     xgb.DMatrix(x, label=y, feature_names=feature_columns()), 30)


def test_referencias_de_la_linea(s1_model):
    refs = ep.line_references(s1_model, pd.DataFrame([_p("Oro", "130-140"), _p("Joy", "<130")]))
    assert refs["linea_global"].tolist() == pytest.approx([150, 150])
    assert refs["linea_producto"].tolist() == pytest.approx([200, 150])  # producto no visto: su línea es la global
    assert refs["linea_estimada"].tolist() == pytest.approx([300, 150])


def test_factores_de_s1_con_su_factor_y_su_frase(s1_model, booster):
    profiles = pd.DataFrame([_p("Oro", "130-140"), _p("Clasica", "<130")])
    out = ep.explain_profiles(profiles, s1_model, booster, [True, True], [False, False])
    first = out[out["fila"] == 0].set_index("variable")
    assert first.loc["PRODUCT", "factor"] == pytest.approx(200 / 150)
    assert first.loc["SCORE_TAG", "factor"] == pytest.approx(300 / 200)
    assert set(first["direccion"]) == {"sube"} and all("«" in f for f in first["frase"])
    second = out[out["fila"] == 1].set_index("variable")
    assert second.loc["PRODUCT", "direccion"] == "baja" and "SCORE_TAG" not in second.index  # factor 1: no se lista
    assert set(out["salida"]) == {ep.OUTPUT_S1}


def test_factores_de_s3_son_los_de_shap_y_sin_lenguaje_causal(s1_model, booster):
    profiles = pd.DataFrame([_p("Oro", "<130"), _p("Clasica", "190+")])
    out = ep.explain_profiles(profiles, s1_model, booster, [False, False], [True, True])
    shap = shap_by_variable(booster, build_features(profiles))
    for _, r in out.iterrows():
        assert r["contribucion"] == pytest.approx(shap.loc[r["fila"], r["variable"]], abs=1e-6)
        assert (r["direccion"] == "sube") == (r["contribucion"] > 0)
        assert np.isnan(r["factor"]) and not causal_terms(r["frase"])
    assert list(out.columns[:8]) == ["fila", "VINTAGE", "STRATEGY", "STRATEGY_SEGMENT", "PRODUCT", "CHANNEL", "AGE_TAG", "SCORE_TAG"]


def test_sin_linea_ni_tasa_no_hay_factores(s1_model, booster):
    out = ep.explain_profiles(pd.DataFrame([_p("Oro", "<130")]), s1_model, booster, [False], [False])
    assert out.empty and list(out.columns)[-len(ep.FACTOR_COLUMNS):] == ep.FACTOR_COLUMNS


def test_frase_de_resultado_evaluable_y_no_evaluable():
    ok = pd.Series({"linea_promedio": 37681.0, "cuentas_planeadas": 17.0, "monto_total": 640577.0, "tasa_impago": 0.0625,
                    "nivel_riesgo": "Bajo", "confianza": "Alta", "estado": "evaluable", "motivo": "", "alerta": "", "horizonte_mob": 6})
    text = ep.result_phrase(ok)
    assert "37,681" in text and "640,577" in text and "6.2%" in text and "riesgo Bajo" in text
    no = ok.copy()
    no[["tasa_impago", "nivel_riesgo"]] = [np.nan, None]
    no["estado"], no["motivo"], no["confianza"] = "no evaluable en riesgo", "DARIA 2.0 solo tiene MOB 0 y 1", "No aplica"
    text = ep.result_phrase(no)
    assert "Tasa" not in text and text.endswith("No evaluable en riesgo: DARIA 2.0 solo tiene MOB 0 y 1.")
    alert = ok.copy()
    alert["alerta"] = "Revisión recomendada."
    assert ep.result_phrase(alert).endswith("Revisión recomendada.")
    assert not causal_terms(ep.result_phrase(ok))
