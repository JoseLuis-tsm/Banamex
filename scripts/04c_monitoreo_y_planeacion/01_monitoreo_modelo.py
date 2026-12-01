"""01 — Monitoreo del modelo de S3: semáforo de salud por vintage.

Objetivo:
    Decir, para cada vintage posterior al entrenamiento, si el modelo de impago sigue
    funcionando: Estable, Revisar o Reentrenar o activar reserva. Lo mide con tres cosas
    (src/monitoring/health.py):
    - calibración: tasa observada / predicha en las cohortes ya maduras a 6 meses;
    - cambio en la mezcla: PSI de producto, canal, edad y score contra el entrenamiento;
    - perfiles raros: % de cuentas en combinaciones que el entrenamiento no tiene.
    El estado es el peor de los tres. Sin datos suficientes sale "Sin evidencia suficiente".

    Se monitorea el **modelo publicado**: la referencia es su entrenamiento y se revisan las
    vintages posteriores. Con la base sintética ninguna de ellas llega a 6 meses, así que su
    calibración sale "Sin evidencia suficiente" hasta que haya datos nuevos.

    Además, si existe modelo_evaluacion.json, se repite con el **modelo de evaluación** (entrenado
    solo con 202401–202508) como demostración: es el único con vintages maduras que no vio. Sus
    salidas van en archivos aparte y no describen al modelo publicado. No se elige ni se
    reentrena nada.

Entradas:
    - data/processed/s3_modelado.csv (cohortes maduras a MOB 6, con variables y conjunto).
    - data/processed/base_estandar.csv (mezcla de cuentas en MOB 0 de todas las vintages).
    - models/s3/<publicado>/metadata.json (calibración y vintages) y modelo.json (solo hace falta
      si hay vintages maduras posteriores al entrenamiento).
    - models/s3/<publicado>/modelo_evaluacion.json (opcional, para la demostración).
    - configs/config.json → "monitoreo" (umbrales del semáforo).

Salidas (reports/04c_monitoreo_y_planeacion/):
    - salud_modelo.csv: modelo publicado, una fila por vintage con sus medidas, estados y motivo.
    - calibracion_por_vintage.csv: modelo publicado, observado/predicho por vintage (columna
      STRATEGY: "Total" o la estrategia). Sin filas mientras ninguna vintage haya madurado.
    - mezcla_psi.csv: modelo publicado, PSI por vintage y variable.
    - salud_modelo_evaluacion.csv y calibracion_evaluacion.csv: la demostración, si se pudo hacer.
    - graficas/salud_modelo.html.

Cómo correrlo (desde la raíz del repo):
    python scripts/04c_monitoreo_y_planeacion/01_monitoreo_modelo.py

Listo cuando:
    Cada vintage posterior al entrenamiento tiene su estado y su motivo, y la gráfica se genera.
"""

# Encabezado estándar: agrega la raíz del repo a sys.path para poder importar src.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
from typing import Callable  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402

from src.consistency.rules import domain_keys  # noqa: E402
from src.data import catalog as cat  # noqa: E402
from src.models import registry  # noqa: E402
from src.models.predict import S3Model, load_s3  # noqa: E402
from src.monitoring.health import (  # noqa: E402
    MIX_LABELS, STATUSES, calibration_by_vintage, health_table, mix_shift, rare_share, score_bin,
)
from src.utils import get_path, load_config, set_seed  # noqa: E402
from src.utils.charts import save_html_page  # noqa: E402
from src.viz.monitoring import TOTAL, calibration_chart, health_table_chart  # noqa: E402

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
def load_booster(path: Path) -> xgb.Booster:
    """Booster guardado en JSON. FileNotFoundError si el archivo no está."""
    if not path.exists():
        raise FileNotFoundError(f"Falta {path}: los binarios de los modelos no van a git.")
    booster = xgb.Booster()
    booster.load_model(str(path))
    return booster


def load_inputs(config: dict) -> dict:
    """Carpeta y metadata del S3 publicado, cohortes maduras y mezcla en MOB 0 de todas las vintages."""
    found = registry.current(get_path(config, "models_dir"), "s3")
    if found is None:
        raise FileNotFoundError("No hay S3 publicado (falta models/s3/actual.json).")
    processed = get_path(config, "processed_dir")
    base = pd.read_csv(processed / "base_estandar.csv", encoding="utf-8", usecols=cat.COHORT_COLUMNS + ["MOB", "ACCOUNTS"])
    base = base[base["MOB"] == 0].copy()
    base["SCORE_BIN"] = score_bin(base)
    return {"folder": found[0], "metadata": found[1], "base": base,
            "frame": pd.read_csv(processed / "s3_modelado.csv", encoding="utf-8")}


def monitor(inputs: dict, train_vintages: list, predict: Callable[[pd.DataFrame], np.ndarray], label: str, thresholds: dict) -> dict:
    """Las tres medidas y el estado de cada vintage posterior a `train_vintages`.

    Parámetros:
        inputs: load_inputs(...).
        train_vintages: vintages con que se entrenó el modelo que se monitorea (la referencia).
        predict: recibe cohortes y devuelve la tasa calibrada; solo se llama si hay vintages maduras
            que medir (así no hace falta el binario si no las hay).
        label: cómo se llama el modelo en las salidas (columna modelo_monitoreado).
    """
    frame, base = inputs["frame"], inputs["base"]
    last_train = max(train_vintages)
    reference = base[base["VINTAGE"].isin(train_vintages)]
    recent = base[base["VINTAGE"] > last_train]

    # Qué hace: tasa predicha calibrada en las cohortes maduras posteriores al entrenamiento.
    # Por qué: es la tasa que el modelo habría dado a esas cohortes.
    matured = frame[frame["VINTAGE"] > last_train].copy()
    matured["pred"] = predict(matured) if len(matured) else pd.Series(dtype=float)
    total = calibration_by_vintage(matured, "pred")
    by_strategy = calibration_by_vintage(matured, "pred", by="STRATEGY")

    mix = mix_shift(reference, recent)
    rare = rare_share(recent, domain_keys(frame[frame["VINTAGE"].isin(train_vintages)]))
    health = health_table(total, mix, rare, sorted(int(v) for v in recent["VINTAGE"].unique()), thresholds)
    # Qué modelo se monitoreó, para que quien lea el semáforo (p. ej. el reporte ejecutivo) lo sepa.
    health["modelo_monitoreado"] = label
    health["entrenado_hasta"] = last_train
    return {"health": health, "total": total, "by_strategy": by_strategy, "mix": mix, "label": label,
            "train_vintages": train_vintages}


def compute(config: dict) -> dict:
    """Monitorea el modelo publicado y, si está su archivo, el de evaluación como demostración."""
    inputs, thresholds = load_inputs(config), config["monitoreo"]
    version, vintages = inputs["metadata"]["version"], inputs["metadata"]["vintages"]
    folder, models_dir = inputs["folder"], get_path(config, "models_dir")
    published = monitor(inputs, [int(v) for v in vintages["modelo_final"]], lambda d: load_s3(models_dir).predict_rate(d),
                        f"{version} (modelo publicado)", thresholds)
    evaluation = None
    if (folder / EVALUATION_FILE).exists():
        evaluation = monitor(inputs, [int(v) for v in vintages["entrenamiento"]],
                             lambda d: S3Model(load_booster(folder / EVALUATION_FILE), inputs["metadata"]).predict_rate(d),
                             f"{version} (modelo de evaluación)", thresholds)
    return {"published": published, "evaluation": evaluation, "thresholds": thresholds}


# ===== 3. Guardado =====
def calibration_table(result: dict) -> pd.DataFrame:
    """Calibración por vintage: filas del total (STRATEGY = "Total") y de cada estrategia."""
    return pd.concat([result["total"].assign(STRATEGY=TOTAL), result["by_strategy"]], ignore_index=True)


def save_results(results: dict, config: dict) -> list:
    """Guarda las tablas en reports/04c_monitoreo_y_planeacion/ (UTF-8)."""
    out = get_path(config, "reports_dir") / OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    pub, ev = results["published"], results["evaluation"]
    tables = {"salud_modelo.csv": pub["health"], "calibracion_por_vintage.csv": calibration_table(pub), "mezcla_psi.csv": pub["mix"]}
    if ev is not None:
        tables.update({"salud_modelo_evaluacion.csv": ev["health"], "calibracion_evaluacion.csv": calibration_table(ev)})
    written = []
    for name, table in tables.items():
        table.to_csv(out / name, index=False, encoding="utf-8")
        written.append(out / name)
    return written


# ===== 4. Gráficas =====
def make_charts(results: dict, config: dict) -> list:
    """Semáforo y calibración del modelo publicado y, aparte, la demostración con el de evaluación."""
    path = get_path(config, "reports_dir") / OUT_DIR / "graficas" / "salud_modelo.html"
    pub, ev, th = results["published"], results["evaluation"], results["thresholds"]
    figs = [health_table_chart(pub["health"]), calibration_chart(pub["by_strategy"], pub["total"], th)]
    if ev is not None:
        figs += [health_table_chart(ev["health"], f"Demostración: modelo de evaluación, entrenado hasta {max(ev['train_vintages'])} "
                                                  "(no es el publicado)"),
                 calibration_chart(ev["by_strategy"], ev["total"], th,
                                   "Demostración: ¿la tasa observada se parece a la del modelo de evaluación?")]
    return [save_html_page(figs, path, "Salud del modelo de impago (S3)")]


# ===== 5. Programa principal =====
def print_health(result: dict) -> None:
    """Resumen en terminal de un modelo monitoreado."""
    h, tv = result["health"], result["train_vintages"]
    print(f"Monitoreo de {result['label']} (entrenado con {min(tv)}–{max(tv)}): {len(h)} vintages")
    for _, r in h.iterrows():
        cal = f"{r['obs_pred']:.3f}" if pd.notna(r["obs_pred"]) else "  —  "
        print(f"  {r['VINTAGE']}  obs/pred {cal}  PSI {r['psi_max']:.3f} ({r['psi_variable']:8s})  raros {r['fraccion_raros']:6.1%}  → {r['estado']}")
    print("  Estados: " + " · ".join(f"{s} {int((h['estado'] == s).sum())}" for s in STATUSES))


def main() -> int:
    """Corre el paso completo. Devuelve 1 si alguna vintage queda sin estado o sin motivo."""
    args = parse_args()
    config = load_config()
    set_seed(config["seed"])
    results = compute(config)
    written = save_results(results, config)
    if not args.sin_graficas:
        written += make_charts(results, config)

    print_health(results["published"])
    if results["evaluation"] is not None:
        print_health(results["evaluation"])
    else:
        print(f"Sin demostración con el modelo de evaluación: no está {EVALUATION_FILE} en esta máquina (es opcional).")
    print(f"Variables de la mezcla: {', '.join(MIX_LABELS.values())}")
    print("Archivos escritos:")
    for path in written:
        print(f"  - {path}")
    h = results["published"]["health"]
    complete = h["estado"].isin(STATUSES).all() and h["motivo"].str.len().gt(0).all()
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
