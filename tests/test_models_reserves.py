"""Pruebas de las reservas interpretables de S3: scorecard, piezas comunes de entrenamiento y guardado."""

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from src.data import catalog as cat
from src.features.engineering import TEST, TRAIN, VALIDATION, build_features, feature_columns
from src.features.scorecard import CUTS, SCORE_COLUMNS, build_scorecard_features, score_steps, scorecard_columns
from src.models import registry
from src.models.metrics import rate_metrics
from src.models.predict import load_s3, platt_transform
from src.models.s3_training import (
    dmatrix, expand_binomial, fit_platt, monotonic_violations, reserve_metadata, reserve_metrics, save_s3_reserve,
)
from src.models.refit import refit_s3
from src.models.scorecard import BASE, fit_scorecard, points_from_table, points_table, rate_from_points
from src.models.tuning import suggest_params
from src.models.uncertainty import s3_replicas_refit


def _frame(n=400, rising=False):
    """Cohortes inventadas para probar el código: la tasa baja con el score (o sube, si rising)."""
    rng = np.random.default_rng(42)
    strategy = rng.choice(["r.Reca champ", "DARIA 1.6"], n)
    family = [cat.STRATEGY_FAMILY[s] for s in strategy]
    df = pd.DataFrame({
        "VINTAGE": rng.choice([202401, 202506, 202510, 202512], n), "STRATEGY": strategy,
        "STRATEGY_SEGMENT": [cat.SEGMENTS_BY_FAMILY[f][0] for f in family], "PRODUCT": rng.choice(["Oro", "Joy"], n),
        "CHANNEL": rng.choice(["TMK", "F2F"], n), "AGE_TAG": rng.choice(cat.AGE_TAGS, n),
        "SCORE_TAG": [rng.choice(cat.SCORES_BY_FAMILY[f]) for f in family],
    })
    position = np.array([cat.score_position(s, f) for s, f in zip(df["SCORE_TAG"], family)])
    rate = 0.05 + 0.2 * (position if rising else 1 - position)
    df["ENRACCTS"] = 200
    df["OVER30ACCTS"] = np.round(200 * rate)
    df["TASA_OVER30"] = df["OVER30ACCTS"] / df["ENRACCTS"]
    df["CONJUNTO"] = np.select([df["VINTAGE"] < 202509, df["VINTAGE"] < 202512], [TRAIN, VALIDATION], TEST)
    return pd.concat([df, build_features(df)], axis=1)


# ===== Variables del scorecard =====
def test_variables_del_scorecard():
    f = build_scorecard_features(_frame(50))
    assert list(f.columns) == scorecard_columns() and len(set(scorecard_columns())) == len(scorecard_columns())
    # Cada dimensión enciende exactamente una categoría: 6 unos, más los cortes del score.
    assert (f[[c for c in f if c not in SCORE_COLUMNS]].sum(axis=1) == 6).all()


def test_termometro_del_score_llega_a_todos_los_cortes_y_es_comun_a_las_familias():
    for family, scores in cat.SCORES_BY_FAMILY.items():
        lit = [len(score_steps(cat.score_position(s, family))) for s in scores]
        assert lit[0] == 0 and lit[-1] == len(CUTS) and lit == sorted(lit)
    # Recalibration: cada rango cruza exactamente un corte más (sin perder ninguno por redondeo).
    assert [len(score_steps(cat.score_position(s, cat.RECALIBRATION))) for s in cat.SCORES_BY_FAMILY[cat.RECALIBRATION]] == list(range(8))


def test_scorecard_rechaza_valores_fuera_de_catalogo():
    with pytest.raises(ValueError, match="PRODUCT"):
        build_scorecard_features(_frame(5).assign(PRODUCT="Inventado"))


# ===== Ajuste y tabla de puntos =====
def test_scorecard_es_monotono_y_su_tabla_reproduce_la_tasa():
    frame = _frame()
    model, _ = fit_scorecard(frame, 1.0)
    assert all(model.coef.get(k, 0.0) <= 0 for k in SCORE_COLUMNS)
    a, b = 1.1, -0.2
    table = points_table(model, a, b, frame)
    expected = platt_transform(model.predict(build_scorecard_features(frame)), a, b)
    assert rate_from_points(points_from_table(table, frame)) == pytest.approx(expected, rel=1e-9)
    assert rate_from_points([0, 20]) == pytest.approx([1 / 2, 1 / 3])  # 20 puntos duplican las posibilidades de no impago
    assert monotonic_violations(lambda d: model.predict(build_scorecard_features(d)), frame, VALIDATION) == 0


def test_scorecard_fusiona_los_cortes_que_suben_la_tasa():
    frame = _frame(rising=True)
    model, merged = fit_scorecard(frame, 1.0)
    assert len(merged) == len(SCORE_COLUMNS) and not set(merged) & set(model.coef)
    table = points_table(model, 1.0, 0.0, frame)
    assert (table.loc[table["variable"] == "Score", "puntos"] == 0).all()


def test_tabla_de_puntos_marca_las_categorias_sin_historia():
    frame = _frame()
    table = points_table(fit_scorecard(frame, 1.0)[0], 1.0, 0.0, frame).set_index(["variable", "valor"])
    assert not table.loc[("Estrategia", "DARIA 2.0"), "con_historia"] and table.loc[("Estrategia", "DARIA 2.0"), "puntos"] == 0
    assert table.loc[("Estrategia", "DARIA 1.6"), "con_historia"] and table.loc[(BASE, ""), "con_historia"]


# ===== Piezas comunes =====
def test_expand_binomial_conserva_las_cuentas():
    x, y, w = expand_binomial(np.array([[1.0], [2.0]]), [3, 0], [10, 5])
    assert w[y == 1].sum() == 3 and w[y == 0].sum() == 12 and len(x) == 3  # el peso 0 se quita


def test_platt_calibrado_iguala_la_tasa_observada():
    frame = _frame()
    p = np.full(len(frame), 0.3) * (1 + 0.1 * frame["TASA_OVER30"])
    a, b = fit_platt(p.to_numpy(), frame["OVER30ACCTS"].to_numpy(), frame["ENRACCTS"].to_numpy())
    assert rate_metrics(frame["OVER30ACCTS"], frame["ENRACCTS"], platt_transform(p, a, b))["obs_pred"] == pytest.approx(1, abs=1e-3)


def test_monotonic_violations_detecta_una_tasa_que_sube():
    frame = _frame()
    assert monotonic_violations(lambda d: build_features(d)["SCORE_POSICION"].to_numpy(), frame, VALIDATION) > 0


def test_la_busqueda_puede_fijar_la_profundidad():
    class Trial:
        def suggest_int(self, name, low, high):
            return (low, high)

        def suggest_float(self, *args, **kwargs):
            return 0.5

    assert suggest_params(Trial())["max_depth"] == (2, 4) and suggest_params(Trial(), (1, 1))["max_depth"] == (1, 1)


# ===== Guardado =====
def _metadata(frame):
    frame = frame.assign(pred_raw=0.1, pred=0.1)
    metrics = reserve_metrics(frame, "X", "pred_raw", "pred")
    assert set(metrics["conjunto"]) == {VALIDATION}  # la prueba no se mide
    return reserve_metadata(frame, metrics, "X calibrado", (0.9, -0.1), {"p50": 0.1, "p80": 0.2, "p95": 0.3}, 0, 1.0)


def test_reservas_se_guardan_sin_publicar_y_load_s3_las_carga(tmp_path):
    frame = _frame()
    pointer = registry.publish(tmp_path, "s3", "s3-publicado")
    before = pointer.read_text(encoding="utf-8")
    meta = _metadata(frame)
    assert meta["metricas"]["prueba"] is None and "no se usó" in meta["metricas"]["nota"]

    model, _ = fit_scorecard(frame, 1.0)
    save_s3_reserve(tmp_path, "s3-card", lambda p: registry.write_json(p, model.to_dict()), {"tipo_modelo": "scorecard", **meta}, "Nota.")
    booster = xgb.train({"objective": "binary:logistic", "max_depth": 1, "seed": 42}, dmatrix(frame), num_boost_round=20)
    save_s3_reserve(tmp_path, "s3-add", lambda p: booster.save_model(str(p)), {"tipo_modelo": "xgboost", **meta}, "Nota.")

    assert pointer.read_text(encoding="utf-8") == before
    card, additive = load_s3(tmp_path, "s3-card"), load_s3(tmp_path, "s3-add")
    assert card.metadata["rol"] == additive.metadata["rol"] == "reserva" and "s3-card" in card.metadata["como_activar"]
    assert card.predict_rate(frame) == pytest.approx(platt_transform(model.predict(build_scorecard_features(frame)), 0.9, -0.1))
    raw = booster.predict(xgb.DMatrix(frame[feature_columns()], feature_names=feature_columns()))
    assert additive.predict_rate(frame) == pytest.approx(platt_transform(raw, 0.9, -0.1), rel=1e-6)
    assert additive.booster is not None
    with pytest.raises(TypeError, match="scorecard"):
        card.booster


# ===== Reajuste del S3 vigente (S4 y rangos) =====
@pytest.mark.parametrize("metadata", [
    {"tipo_modelo": "xgboost", "hiperparametros": {"objective": "binary:logistic", "max_depth": 1, "seed": 42}, "rondas": 5,
     "calibracion": {"a": 1.0, "b": 0.0}},
    {"tipo_modelo": "scorecard", "hiperparametros": {"C": 1.0}, "calibracion": {"a": 1.0, "b": 0.0}},
    {"tipo_modelo": "glm", "hiperparametros": {"C": 1.0}},
])
def test_refit_sirve_para_el_publicado_y_las_reservas(metadata):
    frame = _frame(150)
    model = refit_s3(metadata, frame)
    rate = model.predict_rate(frame)
    assert model.kind == metadata["tipo_modelo"] and ((rate > 0) & (rate < 1)).all()
    assert model.predict_rate(frame) == pytest.approx(refit_s3(metadata, frame).predict_rate(frame))


def test_refit_rechaza_un_tipo_desconocido():
    with pytest.raises(ValueError, match="desconocido"):
        refit_s3({"tipo_modelo": "otro", "hiperparametros": {}}, _frame(10))


def test_rangos_de_una_reserva_se_repiten_con_la_misma_semilla():
    frame = _frame(150)
    meta = {"tipo_modelo": "scorecard", "hiperparametros": {"C": 1.0}, "calibracion": {"a": 1.0, "b": 0.0}}
    runs = [s3_replicas_refit(frame, lambda t: refit_s3(meta, t), frame.head(5), 3, 42) for _ in range(2)]
    assert runs[0].shape == (3, 5) and np.array_equal(*runs)


# ===== Versiones guardadas (09_activar_modelo.py) =====
def test_list_versions_ordena_publicado_reservas_y_registro(tmp_path):
    for version, extra in [("s3-glm", {"tipo_modelo": "glm", "rol": "reserva"}), ("s3-pub", {"tipo_modelo": "xgboost"}),
                           ("s3-card", {"tipo_modelo": "scorecard", "rol": "reserva", "nombre": "Scorecard"}),
                           ("s3-add", {"tipo_modelo": "xgboost", "rol": "reserva", "nombre": "XGBoost aditivo"}),
                           ("s3-viejo", {"tipo_modelo": "xgboost"})]:
        folder = registry.version_dir(tmp_path, "s3", version)
        registry.write_json(folder / "metadata.json", {"version": version, "fecha": "2026", **extra})
        if version != "s3-card":
            registry.write_json(folder / "modelo.json", {})
    registry.publish(tmp_path, "s3", "s3-pub")
    table = registry.list_versions(tmp_path, "s3")
    assert list(table["version"]) == ["s3-pub", "s3-add", "s3-card", "s3-glm", "s3-viejo"]
    assert list(table["papel"]) == ["publicado", "reserva", "reserva", "reserva", "registro"]
    assert table.set_index("version").loc["s3-glm", "nombre"] == "GLM"
    assert not table.set_index("version").loc["s3-card", "binario"]
    assert registry.list_versions(tmp_path, "s1").empty
