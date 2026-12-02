"""07 — Reserva interpretable de S3: scorecard (logística por categorías con tabla de puntos).

Objetivo:
    Guardar un respaldo de S3 que se lee como una tabla: cada característica suma puntos y 20
    puntos más duplican las posibilidades de no impago. El score entra con codificación de
    termómetro y los cortes que suban la tasa se fusionan, así el efecto del score es decreciente
    por construcción (src/features/scorecard.py y src/models/scorecard.py). C se elige en
    validación y la calibración de Platt se ajusta en validación; el final se reajusta con las
    vintages maduras. **No se publica ni cambia actual.json.**

    El conjunto de prueba no se usa para elegir ni para reportar: ya se evaluó una vez en la Fase 2.

Entradas:
    - data/processed/s3_modelado.csv (de 00_variables_y_particion.py).
    - data/raw/base_cards_sintetica.csv (solo para el hash SHA-256).

Salidas:
    - models/s3/<versión>/modelo.json (coeficientes en JSON) y metadata.json (rol "reserva", con la
      tabla de puntos).
    - reports/02_modelos_prediccion/s3_scorecard_metricas.csv (solo validación), s3_scorecard_c.csv,
      s3_scorecard_puntos.csv y graficas/s3_scorecard_puntos.html.

Cómo correrlo (desde la raíz del repo):
    python scripts/02_modelos_prediccion/07_s3_scorecard.py

Listo cuando:
    0 violaciones de la monotonía, la tabla de puntos reproduce las tasas del modelo y load_s3 lo
    carga por versión. Si no, sale con código 1 y no guarda la reserva.
"""

# Encabezado estándar: agrega la raíz del repo a sys.path para poder importar src.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402

from src.features.engineering import TRAIN, VALIDATION  # noqa: E402
from src.features.scorecard import build_scorecard_features, scorecard_columns  # noqa: E402
from src.models import registry  # noqa: E402
from src.models.metrics import rate_metrics, risk_thresholds  # noqa: E402
from src.models.predict import load_s3, platt_transform  # noqa: E402
from src.models.s3_training import fit_platt, monotonic_violations, reserve_metadata, reserve_metrics, save_s3_reserve  # noqa: E402
from src.models.scorecard import BASE, POINTS_TO_DOUBLE, fit_scorecard, points_from_table, points_table, rate_from_points  # noqa: E402
from src.utils import get_path, load_config, set_seed  # noqa: E402
from src.utils.charts import CATEGORICAL, save_html_page, style  # noqa: E402

NAME = "Scorecard"
CS = [0.001, 0.003, 0.01, 0.03, 0.1, 1.0, 10.0]


# ===== 1. Argumentos =====
def parse_args() -> argparse.Namespace:
    """Lee los argumentos de la línea de comandos."""
    parser = argparse.ArgumentParser(description="Ajusta y guarda la reserva scorecard de S3 con su tabla de puntos, sin publicarla.")
    parser.add_argument("--sin-graficas", action="store_true", help="No genera las gráficas HTML.")
    return parser.parse_args()


# ===== 2. Cálculo =====
def compute(config: dict) -> dict:
    """Elige C en validación, calibra en validación, mide en validación y reajusta con todo."""
    frame = pd.read_csv(get_path(config, "processed_dir") / "s3_modelado.csv", encoding="utf-8")
    is_val, is_train = frame["CONJUNTO"] == VALIDATION, frame["CONJUNTO"] == TRAIN
    train, val = frame[is_train], frame[is_val]
    features = build_scorecard_features(frame)

    rows, fits = [], {}
    for c in CS:
        fits[c], merged = fit_scorecard(train, c)
        p = fits[c].predict(features[is_val])
        rows.append({"C": c, "log_loss_validacion": rate_metrics(val["OVER30ACCTS"], val["ENRACCTS"], p)["log_loss"], "cortes_fusionados": len(merged)})
    cs = pd.DataFrame(rows)
    best_c = float(cs.loc[cs["log_loss_validacion"].idxmin(), "C"])
    model = fits[best_c]

    frame["pred_raw"] = model.predict(features)
    a, b = fit_platt(frame.loc[is_val, "pred_raw"].to_numpy(), val["OVER30ACCTS"].to_numpy(), val["ENRACCTS"].to_numpy())
    frame["pred"] = platt_transform(frame["pred_raw"], a, b)
    thresholds = risk_thresholds(frame.loc[is_train, "pred"], frame.loc[is_train, "ENRACCTS"])

    # Modelo final: las vintages maduras con el C y la calibración ya elegidos.
    final, merged = fit_scorecard(frame, best_c)
    final_pred = platt_transform(final.predict(features), a, b)
    table = points_table(final, a, b, frame)
    error = float(np.max(np.abs(rate_from_points(points_from_table(table, frame)) - final_pred)))
    violations = {name: monotonic_violations(lambda df, m=m: m.predict(build_scorecard_features(df)), frame, VALIDATION)
                  for name, m in (("evaluacion", model), ("final", final))}
    return {
        "frame": frame, "cs": cs, "best_c": best_c, "platt": (a, b), "thresholds": thresholds, "final": final, "merged": merged,
        "metrics": reserve_metrics(frame, NAME, "pred_raw", "pred"), "points": table, "error": error, "violations": violations, "final_pred": final_pred,
        "final_obs_pred": float(frame["OVER30ACCTS"].sum() / np.sum(frame["ENRACCTS"] * final_pred)),
        "checks": {"0 violaciones de la monotonía en el score": sum(violations.values()) == 0,
                   "la tabla de puntos reproduce las tasas": error <= 1e-9},
    }


# ===== 3. Guardado =====
def save_results(results: dict, config: dict) -> list:
    """Guarda reportes y, si pasan las comprobaciones, la reserva (sin publicarla)."""
    reports = get_path(config, "reports_dir") / "02_modelos_prediccion"
    reports.mkdir(parents=True, exist_ok=True)
    written = []
    for key, name in (("metrics", "s3_scorecard_metricas.csv"), ("cs", "s3_scorecard_c.csv"), ("points", "s3_scorecard_puntos.csv")):
        results[key].to_csv(reports / name, index=False, encoding="utf-8")
        written.append(reports / name)
    if not all(results["checks"].values()):
        return written

    frame, models_dir = results["frame"], get_path(config, "models_dir")
    data_hash = registry.file_sha256(get_path(config, "raw_data"))
    hyper = {"C": results["best_c"], "elegido_en": "validacion (log loss ponderado)", "cortes_fusionados": results["merged"]}
    version = registry.version_id("s3", {"tipo": "scorecard", "datos": data_hash, "variables": scorecard_columns(), "hiperparametros": hyper})
    metadata = {
        "tipo_modelo": "scorecard",
        "nombre": NAME,
        "descripcion": "S3 (reserva): tasa acumulada de Over30 a 6 meses. Regresión logística por categorías con tabla de puntos.",
        "formula": "tasa = sigmoid(a * (b0 + suma(bj * xj)) + b)",
        "variables": scorecard_columns(), "hiperparametros": hyper,
        **reserve_metadata(frame, results["metrics"], f"{NAME} calibrado", results["platt"], results["thresholds"],
                           sum(results["violations"].values()), results["final_obs_pred"]),
        "explicacion": {"tipo": "tabla de puntos", "puntos_que_duplican_no_impago": POINTS_TO_DOUBLE, "mayor_error_de_la_tabla": results["error"],
                        "tabla_de_puntos": results["points"].round({"coeficiente": 6, "puntos": 2}).to_dict(orient="records")},
        "datos_sha256": data_hash, "semilla": config["seed"],
    }
    written += save_s3_reserve(models_dir, version, lambda p: registry.write_json(p, results["final"].to_dict()), metadata,
                               "Se explica con su tabla de puntos; las gráficas SHAP de la interfaz son del XGBoost y no aplican.")
    results["version"] = version
    loaded = load_s3(models_dir, version)
    results["checks"]["load_s3 la carga y da las mismas tasas"] = bool(np.allclose(loaded.predict_rate(frame), results["final_pred"], rtol=1e-9))
    return written


# ===== 4. Gráficas =====
def make_charts(results: dict, config: dict) -> list:
    """Barras de puntos por variable: más puntos, menos impago."""
    t = results["points"]
    figs = []
    for variable in t.loc[t["variable"] != BASE, "variable"].unique():
        s = t[t["variable"] == variable]
        labels = np.where(s["familia"] != "", s["familia"] + ": " + s["valor"], s["valor"])
        note = np.where(s["con_historia"], "", "<br>Sin historia: 0 no es una estimación")
        fig = go.Figure(go.Bar(x=labels, y=s["puntos"], marker_color=[CATEGORICAL[0] if h else "#b5b4ae" for h in s["con_historia"]],
                               text=[f"{p:+.0f}" for p in s["puntos"]], textposition="outside", cliponaxis=False, customdata=note,
                               hovertemplate="%{x}: %{y:+.1f} puntos%{customdata}<extra></extra>"))
        fig.update_layout(height=420)
        figs.append(style(fig, f"{variable}: puntos por valor (más puntos, menos impago; en gris, sin historia)", "", "Puntos"))
    path = get_path(config, "reports_dir") / "02_modelos_prediccion" / "graficas" / "s3_scorecard_puntos.html"
    return [save_html_page(figs, path, "Scorecard de S3: tabla de puntos")]


# ===== 5. Programa principal =====
def main() -> int:
    """Corre el paso completo. Devuelve 1 si alguna comprobación falla."""
    args = parse_args()
    config = load_config()
    set_seed(config["seed"])
    results = compute(config)
    written = save_results(results, config)
    if not args.sin_graficas:
        written += make_charts(results, config)

    a, b = results["platt"]
    print(f"{NAME} de S3 (reserva): C = {results['best_c']:g}; cortes del score fusionados: {len(results['merged'])}; Platt a = {a:.4f}, b = {b:.4f}")
    m = results["metrics"]
    for _, row in m[m["desglose"] != "AGE_TAG"].iterrows():
        print(f"  {row['modelo']:24s} validación {row['grupo']:14s} AUC {row['auc']:.4f}  log loss {row['log_loss']:.6f}  obs/pred {row['obs_pred']:.3f}")
    print(f"  Modelo final en muestra: obs/pred {results['final_obs_pred']:.4f}. El conjunto de prueba no se evaluó.")
    unseen = results["points"].loc[~results["points"]["con_historia"], ["variable", "valor"]]
    print("  Categorías sin historia (0 puntos, no es una estimación): " + (", ".join(f"{r.variable} {r.valor}" for r in unseen.itertuples()) or "ninguna"))
    for name, ok in results["checks"].items():
        print(f"  [{'ok' if ok else 'FALLA'}] {name}")
    print(f"  {'Guardado como reserva, sin publicar: models/s3/' + results['version'] if 'version' in results else 'No se guardó la reserva.'}")
    print("Archivos escritos:")
    for path in written:
        print(f"  - {path}")
    return 0 if all(results["checks"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
