"""06 — Reserva interpretable de S3: XGBoost aditivo (profundidad 1).

Objetivo:
    Guardar un respaldo de S3 más explicable que el publicado. Con profundidad 1, cada árbol usa
    una sola variable, así que logit(tasa) = base + una curva por variable: la explicación es
    exacta y no hay combinaciones ocultas. Mismo protocolo que 05_s3_xgboost.py: etiqueta
    fraccional con peso ENRACCTS, monotonía decreciente en el score, Optuna (50 pruebas, parada
    temprana de 50 rondas, semilla 42), Platt en validación y reentrenamiento final con las
    vintages maduras. **No se publica ni cambia actual.json.**

    El conjunto de prueba no se usa para elegir ni para reportar: ya se evaluó una vez en la Fase 2.

Entradas:
    - data/processed/s3_modelado.csv (de 00_variables_y_particion.py).
    - data/raw/base_cards_sintetica.csv (solo para el hash SHA-256).

Salidas:
    - models/s3/<versión>/modelo.json y metadata.json (rol "reserva").
    - reports/02_modelos_prediccion/s3_aditivo_metricas.csv (solo validación), s3_aditivo_optuna.csv,
      s3_aditivo_curvas.csv (la curva de cada variable) y graficas/s3_aditivo_curvas.html.

Cómo correrlo (desde la raíz del repo):
    python scripts/02_modelos_prediccion/06_s3_xgboost_aditivo.py

Listo cuando:
    0 violaciones de la monotonía, cada variable aporta siempre lo mismo para el mismo valor, la
    base más las curvas reproduce la tasa y load_s3 la carga por versión. Si no, sale con código 1
    y no guarda la reserva.
"""

# Encabezado estándar: agrega la raíz del repo a sys.path para poder importar src.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402

from src.explain.shap_values import VARIABLE_LABELS, VARIABLES, shap_by_variable, variable_values  # noqa: E402
from src.features.engineering import SCORE_FEATURE, TRAIN, VALIDATION, build_features, feature_columns  # noqa: E402
from src.models import registry  # noqa: E402
from src.models.metrics import rate_metrics, risk_thresholds  # noqa: E402
from src.models.predict import booster_predict, load_s3, platt_transform, sigmoid  # noqa: E402
from src.models.s3_training import (  # noqa: E402
    dmatrix, fit_platt, monotonic_violations, reserve_metadata, reserve_metrics, save_s3_reserve,
)
from src.models.tuning import MAX_ROUNDS, N_TRIALS, predict_best, train_booster, tune  # noqa: E402
from src.utils import get_path, load_config, set_seed  # noqa: E402
from src.utils.charts import CATEGORICAL, save_html_page, style  # noqa: E402

NAME = "XGBoost aditivo"
DEPTH = (1, 1)  # cada árbol, una sola variable
ADDITIVE_TOLERANCE = 1e-4  # en logit; los valores SHAP y los márgenes de XGBoost son de precisión simple


# ===== 1. Argumentos =====
def parse_args() -> argparse.Namespace:
    """Lee los argumentos de la línea de comandos."""
    parser = argparse.ArgumentParser(description="Entrena y guarda la reserva XGBoost aditivo de S3 (profundidad 1), sin publicarla.")
    parser.add_argument("--sin-graficas", action="store_true", help="No genera las gráficas HTML.")
    parser.add_argument("--pruebas", type=int, default=N_TRIALS, help=f"Pruebas de Optuna (por omisión {N_TRIALS}, la del plan).")
    return parser.parse_args()


# ===== 2. Cálculo =====
def curves(booster, frame: pd.DataFrame) -> tuple:
    """La curva de cada variable: cuánto suma al logit (sin calibrar) cada uno de sus valores.

    Devuelve (tabla, error): error es lo más que cambia el aporte de un mismo valor entre cohortes;
    en un modelo aditivo debe ser 0 (salvo precisión numérica). También comprueba base + Σ curvas.
    """
    grouped = shap_by_variable(booster, frame[feature_columns()])
    values = variable_values(frame)
    rows, spread = [], 0.0
    for variable in VARIABLES:
        # El score se lee por su posición: dos familias con la misma posición aportan lo mismo.
        keys = {"valor": values[variable]}
        if variable == "SCORE_TAG":
            keys["familia"] = values["FAMILY"]
        g = pd.DataFrame({**keys, "c": grouped[variable], "n": frame["ENRACCTS"]}).groupby(list(keys))
        t = g.agg(contribucion_logit=("c", "mean"), minimo=("c", "min"), maximo=("c", "max"), cuentas_expuestas=("n", "sum")).reset_index()
        spread = max(spread, float((t["maximo"] - t["minimo"]).max()))
        rows.append(t.drop(columns=["minimo", "maximo"]).assign(variable=variable, etiqueta=VARIABLE_LABELS[variable]))
    table = pd.concat(rows, ignore_index=True)
    table["familia"] = table["familia"].fillna("")
    total = grouped["VALOR_BASE"] + grouped[VARIABLES].sum(axis=1)
    reproduces = float(np.max(np.abs(sigmoid(total) - booster_predict(booster, frame))))
    table = table[["variable", "etiqueta", "familia", "valor", "contribucion_logit", "cuentas_expuestas"]]
    return table, spread, reproduces, float(grouped["VALOR_BASE"].iloc[0])


def compute(config: dict, n_trials: int) -> dict:
    """Busca hiperparámetros, calibra en validación, mide en validación y reentrena con todo."""
    frame = pd.read_csv(get_path(config, "processed_dir") / "s3_modelado.csv", encoding="utf-8")
    train, val = (frame[frame["CONJUNTO"] == s] for s in (TRAIN, VALIDATION))
    dtrain, dval = dmatrix(train), dmatrix(val)
    constraints = tuple(-1 if c == SCORE_FEATURE else 0 for c in feature_columns())
    base_params = {"objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist",
                   "monotone_constraints": str(constraints).replace(" ", ""), "seed": config["seed"], "nthread": 4}

    def val_logloss(booster) -> float:
        return rate_metrics(val["OVER30ACCTS"], val["ENRACCTS"], predict_best(booster, dval))["log_loss"]

    params, rounds, trials = tune(base_params, dtrain, dval, val_logloss, config["seed"], n_trials, depth_range=DEPTH)

    booster = train_booster(params, dtrain, num_rounds=rounds)
    frame["pred_raw"] = booster_predict(booster, frame)
    is_val, is_train = frame["CONJUNTO"] == VALIDATION, frame["CONJUNTO"] == TRAIN
    a, b = fit_platt(frame.loc[is_val, "pred_raw"].to_numpy(), val["OVER30ACCTS"].to_numpy(), val["ENRACCTS"].to_numpy())
    frame["pred"] = platt_transform(frame["pred_raw"], a, b)
    thresholds = risk_thresholds(frame.loc[is_train, "pred"], frame.loc[is_train, "ENRACCTS"])

    # Modelo final: las vintages maduras con los mismos parámetros, rondas y calibración.
    final = train_booster(params, dmatrix(frame), num_rounds=rounds)
    final_pred = platt_transform(booster_predict(final, frame), a, b)
    table, spread, reproduces, base = curves(final, frame)
    violations = {name: monotonic_violations(lambda df, m=m: booster_predict(m, build_features(df)), frame, VALIDATION)
                  for name, m in (("evaluacion", booster), ("final", final))}
    return {
        "frame": frame, "params": params, "rounds": rounds, "trials": trials, "platt": (a, b), "thresholds": thresholds, "final": final,
        "metrics": reserve_metrics(frame, NAME, "pred_raw", "pred"), "curves": table, "base": base, "violations": violations,
        "final_obs_pred": float(frame["OVER30ACCTS"].sum() / np.sum(frame["ENRACCTS"] * final_pred)),
        "checks": {"0 violaciones de la monotonía en el score": sum(violations.values()) == 0,
                   "cada valor aporta siempre lo mismo": spread <= ADDITIVE_TOLERANCE,
                   "la base más las curvas reproduce la tasa": reproduces <= ADDITIVE_TOLERANCE},
        "spread": spread, "reproduces": reproduces,
    }


# ===== 3. Guardado =====
def save_results(results: dict, config: dict) -> list:
    """Guarda reportes y, si pasan las comprobaciones, la reserva (sin publicarla)."""
    reports = get_path(config, "reports_dir") / "02_modelos_prediccion"
    reports.mkdir(parents=True, exist_ok=True)
    written = []
    for key, name in (("metrics", "s3_aditivo_metricas.csv"), ("trials", "s3_aditivo_optuna.csv"), ("curves", "s3_aditivo_curvas.csv")):
        results[key].to_csv(reports / name, index=False, encoding="utf-8")
        written.append(reports / name)
    if not all(results["checks"].values()):
        return written

    frame, models_dir = results["frame"], get_path(config, "models_dir")
    data_hash = registry.file_sha256(get_path(config, "raw_data"))
    hyper = {k: v for k, v in results["params"].items() if k != "nthread"}
    version = registry.version_id("s3", {"datos": data_hash, "variables": feature_columns(), "params": hyper, "rondas": results["rounds"]})
    metadata = {
        "tipo_modelo": "xgboost",
        "nombre": NAME,
        "descripcion": "S3 (reserva): tasa acumulada de Over30 a 6 meses. XGBoost de profundidad 1: logit(tasa) es la suma de una curva por variable.",
        "variables": feature_columns(),
        "hiperparametros": hyper, "rondas": results["rounds"],
        "busqueda": {"metodo": "Optuna TPE", "pruebas": int(len(results["trials"])), "semilla": config["seed"], "parada_temprana": 50,
                     "metrica_validacion": "log loss ponderado", "rondas_maximas": MAX_ROUNDS},
        **reserve_metadata(frame, results["metrics"], f"{NAME} calibrado", results["platt"], results["thresholds"],
                           sum(results["violations"].values()), results["final_obs_pred"]),
        "explicacion": {"tipo": "curva exacta por variable (pred_contribs)", "valor_base_logit": results["base"],
                        "mayor_cambio_entre_cohortes": results["spread"], "mayor_error_de_la_suma": results["reproduces"]},
        "datos_sha256": data_hash, "semilla": config["seed"],
    }
    written += save_s3_reserve(models_dir, version, lambda p: results["final"].save_model(str(p)), metadata,
                               "Su explicación es exacta con las mismas funciones del modelo publicado (src/explain/shap_values.py).")
    results["version"] = version
    loaded = load_s3(models_dir, version)
    expected = platt_transform(booster_predict(results["final"], frame), *results["platt"])
    results["checks"]["load_s3 la carga y da las mismas tasas"] = bool(np.allclose(loaded.predict_rate(frame), expected, rtol=1e-6))
    return written


# ===== 4. Gráficas =====
def curve_chart(table: pd.DataFrame, variable: str, order: list) -> go.Figure:
    """Barras: cuánto suma al logit cada valor de una variable (arriba de 0, más impago)."""
    t = table[table["variable"] == variable].copy()
    t["x"] = np.where(t["familia"] != "", t["familia"] + ": " + t["valor"], t["valor"])
    t = t.set_index("x").reindex(order).dropna(subset=["contribucion_logit"]) if order else t.sort_values("contribucion_logit").set_index("x")
    colors = [CATEGORICAL[1] if v > 0 else CATEGORICAL[0] for v in t["contribucion_logit"]]
    fig = go.Figure(go.Bar(x=t.index, y=t["contribucion_logit"], marker_color=colors, customdata=t["cuentas_expuestas"],
                           hovertemplate="%{x}: %{y:+.3f} en logit<br>%{customdata:,.0f} cuentas expuestas<extra></extra>"))
    fig.update_layout(height=420)
    return style(fig, f"{VARIABLE_LABELS[variable]}: cuánto suma a la tasa (logit)", "", "Contribución (logit sin calibrar)")


def make_charts(results: dict, config: dict) -> list:
    """Una gráfica por variable, en una sola página."""
    from src.data import catalog as cat

    t = results["curves"]
    orders = {"SCORE_TAG": [f"{f}: {s}" for f, scores in cat.SCORES_BY_FAMILY.items() for s in scores], "AGE_TAG": cat.AGE_TAGS,
              "BOOKING_MONTH": [str(m) for m in range(1, 13)], "STRATEGY": cat.STRATEGIES}
    figs = [curve_chart(t, v, orders.get(v, [])) for v in VARIABLES]
    path = get_path(config, "reports_dir") / "02_modelos_prediccion" / "graficas" / "s3_aditivo_curvas.html"
    return [save_html_page(figs, path, "XGBoost aditivo de S3: la curva de cada variable")]


# ===== 5. Programa principal =====
def main() -> int:
    """Corre el paso completo. Devuelve 1 si alguna comprobación falla."""
    args = parse_args()
    config = load_config()
    set_seed(config["seed"])
    results = compute(config, args.pruebas)
    written = save_results(results, config)
    if not args.sin_graficas:
        written += make_charts(results, config)

    a, b = results["platt"]
    print(f"{NAME} de S3 (reserva): {len(results['trials'])} pruebas de Optuna; {results['rounds']} árboles de una variable "
          f"(máximo {MAX_ROUNDS}); Platt a = {a:.4f}, b = {b:.4f}")
    m = results["metrics"]
    for _, row in m[m["desglose"] != "AGE_TAG"].iterrows():
        print(f"  {row['modelo']:28s} validación {row['grupo']:14s} AUC {row['auc']:.4f}  log loss {row['log_loss']:.6f}  obs/pred {row['obs_pred']:.3f}")
    print(f"  Modelo final en muestra: obs/pred {results['final_obs_pred']:.4f}. El conjunto de prueba no se evaluó.")
    for name, ok in results["checks"].items():
        print(f"  [{'ok' if ok else 'FALLA'}] {name}")
    print(f"  {'Guardado como reserva, sin publicar: models/s3/' + results['version'] if 'version' in results else 'No se guardó la reserva.'}")
    print("Archivos escritos:")
    for path in written:
        print(f"  - {path}")
    return 0 if all(results["checks"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
