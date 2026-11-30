"""01 — Monitoreo del modelo de S3: semáforo de salud por vintage.

Objetivo:
    Decir, para cada vintage posterior al entrenamiento, si el modelo de impago sigue
    funcionando: Estable, Revisar o Reentrenar o activar reserva. Lo mide con tres cosas
    (src/monitoring/health.py):
    - calibración: tasa observada / predicha en las cohortes ya maduras a 6 meses;
    - cambio en la mezcla: PSI de producto, canal, edad y score contra el entrenamiento;
    - perfiles raros: % de cuentas en combinaciones que el entrenamiento no tiene.
    El estado es el peor de los tres. Sin datos suficientes sale "Sin evidencia suficiente".

    Con la base sintética se monitorea el **modelo de evaluación** de S3 (entrenado solo con
    202401–202508), porque es el único con vintages maduras que no vio. No se elige ni se
    reentrena nada: la prueba no se usa para decidir. Con datos reales, la referencia es el
    entrenamiento del modelo publicado y se monitorean las vintages que lleguen después.

Entradas:
    - data/processed/s3_modelado.csv (cohortes maduras a MOB 6, con variables y conjunto).
    - data/processed/base_estandar.csv (mezcla de cuentas en MOB 0 de todas las vintages).
    - models/s3/<publicado>/modelo_evaluacion.json y metadata.json (calibración y vintages).
    - configs/config.json → "monitoreo" (umbrales del semáforo).

Salidas (reports/04c_monitoreo_y_planeacion/):
    - salud_modelo.csv: una fila por vintage con sus medidas, estados y motivo.
    - calibracion_por_vintage.csv: observado/predicho por vintage, total y por estrategia.
    - mezcla_psi.csv: PSI por vintage y variable.
    - graficas/salud_modelo.html.

Cómo correrlo (desde la raíz del repo):
    python scripts/04c_monitoreo_y_planeacion/01_monitoreo_modelo.py

Listo cuando:
    Cada vintage de 202509 a 202609 tiene su estado y su motivo, y la gráfica se genera.
"""

# Encabezado estándar: agrega la raíz del repo a sys.path para poder importar src.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402

import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402

from src.consistency.rules import domain_keys  # noqa: E402
from src.data import catalog as cat  # noqa: E402
from src.features.engineering import TRAIN, feature_columns  # noqa: E402
from src.models import registry  # noqa: E402
from src.models.predict import booster_predict, platt_transform  # noqa: E402
from src.monitoring.health import (  # noqa: E402
    MIX_LABELS, STATUSES, calibration_by_vintage, health_table, mix_shift, rare_share, score_bin,
)
from src.utils import get_path, load_config, set_seed  # noqa: E402
from src.utils.charts import save_html_page  # noqa: E402
from src.viz.monitoring import calibration_chart, health_table_chart  # noqa: E402

OUT_DIR = "04c_monitoreo_y_planeacion"
EVALUATION_FILE = "modelo_evaluacion.json"


# ===== 1. Argumentos =====
def parse_args() -> argparse.Namespace:
    """Lee los argumentos de la línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Semáforo de salud del modelo de S3 por vintage: calibración, cambio en la mezcla y perfiles raros."
    )
    parser.add_argument("--sin-graficas", action="store_true", help="No genera la gráfica HTML.")
    return parser.parse_args()


# ===== 2. Cálculo =====
def load_evaluation_model(config: dict):
    """Booster de evaluación del S3 publicado, sus parámetros de Platt y sus vintages de entrenamiento."""
    found = registry.current(get_path(config, "models_dir"), "s3")
    if found is None:
        raise FileNotFoundError("No hay S3 publicado (falta models/s3/actual.json).")
    folder, metadata = found
    booster = xgb.Booster()
    booster.load_model(str(folder / EVALUATION_FILE))
    cal = metadata["calibracion"]
    return booster, float(cal["a"]), float(cal["b"]), [int(v) for v in metadata["vintages"]["entrenamiento"]], metadata["version"]


def compute(config: dict) -> dict:
    """Calcula las tres medidas y el estado de cada vintage posterior al entrenamiento."""
    thresholds = config["monitoreo"]
    booster, a, b, train_vintages, version = load_evaluation_model(config)
    processed = get_path(config, "processed_dir")

    # Qué hace: tasa predicha calibrada, p = σ(a · logit(p_xgb) + b), en las cohortes maduras.
    # Por qué: es exactamente la tasa que el modelo de evaluación habría dado a esas cohortes.
    frame = pd.read_csv(processed / "s3_modelado.csv", encoding="utf-8")
    frame["pred"] = platt_transform(booster_predict(booster, frame[feature_columns()]), a, b)

    # Mezcla en MOB 0: las cuentas con que arranca cada vintage, maduras o no.
    base = pd.read_csv(processed / "base_estandar.csv", encoding="utf-8", usecols=cat.COHORT_COLUMNS + ["MOB", "ACCOUNTS"])
    base = base[base["MOB"] == 0].copy()
    base["SCORE_BIN"] = score_bin(base)
    last_train = max(train_vintages)
    reference = base[base["VINTAGE"].isin(train_vintages)]
    recent = base[base["VINTAGE"] > last_train]
    vintages = sorted(int(v) for v in recent["VINTAGE"].unique())

    monitored = frame[frame["VINTAGE"] > last_train]
    total = calibration_by_vintage(monitored, "pred")
    by_strategy = calibration_by_vintage(monitored, "pred", by="STRATEGY")
    mix = mix_shift(reference, recent)
    keys = domain_keys(frame[frame["CONJUNTO"] == TRAIN])
    rare = rare_share(recent, keys)
    health = health_table(total, mix, rare, vintages, thresholds)
    # Qué modelo se monitoreó, para que quien lea el semáforo (p. ej. el reporte ejecutivo) lo sepa.
    health["modelo_monitoreado"] = f"{version} (modelo de evaluación)"
    health["entrenado_hasta"] = last_train
    return {"health": health, "total": total, "by_strategy": by_strategy, "mix": mix, "thresholds": thresholds,
            "version": version, "train_vintages": train_vintages}


# ===== 3. Guardado =====
def save_results(results: dict, config: dict) -> list:
    """Guarda las tablas en reports/04c_monitoreo_y_planeacion/ (UTF-8)."""
    out = get_path(config, "reports_dir") / OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    calibration = pd.concat([results["total"].assign(STRATEGY="Total"), results["by_strategy"]], ignore_index=True)
    tables = {"salud_modelo.csv": results["health"], "calibracion_por_vintage.csv": calibration, "mezcla_psi.csv": results["mix"]}
    written = []
    for name, table in tables.items():
        table.to_csv(out / name, index=False, encoding="utf-8")
        written.append(out / name)
    return written


# ===== 4. Gráficas =====
def make_charts(results: dict, config: dict) -> list:
    """Semáforo de salud y calibración por vintage, en una sola página HTML."""
    path = get_path(config, "reports_dir") / OUT_DIR / "graficas" / "salud_modelo.html"
    figs = [health_table_chart(results["health"]), calibration_chart(results["by_strategy"], results["total"], results["thresholds"])]
    return [save_html_page(figs, path, "Salud del modelo de impago (S3)")]


# ===== 5. Programa principal =====
def main() -> int:
    """Corre el paso completo. Devuelve 1 si alguna vintage queda sin estado o sin motivo."""
    args = parse_args()
    config = load_config()
    set_seed(config["seed"])
    results = compute(config)
    written = save_results(results, config)
    if not args.sin_graficas:
        written += make_charts(results, config)

    h = results["health"]
    tv = results["train_vintages"]
    print(f"Monitoreo del modelo de evaluación de {results['version']} (entrenado con {min(tv)}–{max(tv)}): {len(h)} vintages")
    for _, r in h.iterrows():
        cal = f"{r['obs_pred']:.3f}" if pd.notna(r["obs_pred"]) else "  —  "
        print(f"  {r['VINTAGE']}  obs/pred {cal}  PSI {r['psi_max']:.3f} ({r['psi_variable']:8s})  raros {r['fraccion_raros']:6.1%}  → {r['estado']}")
    print("Estados: " + " · ".join(f"{s} {int((h['estado'] == s).sum())}" for s in STATUSES))
    print(f"Variables de la mezcla: {', '.join(MIX_LABELS.values())}")
    print("Archivos escritos:")
    for path in written:
        print(f"  - {path}")
    complete = h["estado"].isin(STATUSES).all() and h["motivo"].str.len().gt(0).all()
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
