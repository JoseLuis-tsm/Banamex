"""04 — Rangos de incertidumbre de S1 y S3 por perfil.

Objetivo:
    Dar a cada perfil del lote de prueba un rango para su línea (S1) y su tasa (S3): los
    percentiles 5 y 95 de un bootstrap por vintage (src/models/uncertainty.py). Cada réplica
    remuestrea con reemplazo las vintages del modelo publicado y lo vuelve a ajustar igual.
    El rango mide la variabilidad del modelo entre vintages, no dónde caerá la tasa real.
    Los perfiles sin línea o sin tasa no reciben rango (docs/especificacion.md §2.12).

    Después agrega los rangos a la exportación de resultados (src/export/tables.py).

Entradas:
    - reports/03_estrategia_y_explicabilidad/consistencia_prueba.csv y s4_sugerencia.csv.
    - data/processed/s1_modelado.csv y s3_modelado.csv.
    - models/s1/ y models/s3/ publicados (metadata.json: vintages, hiperparámetros, rondas, Platt).
    - configs/config.json → "rangos" (réplicas) y la semilla.

Salidas (reports/04c_monitoreo_y_planeacion/):
    - rangos_lote.csv: el lote con linea_rango_bajo/alto y tasa_rango_bajo/alto.
    - resultados_lote_con_rangos.csv: la exportación para personas con los rangos al final.
    - graficas/rangos.html.

Cómo correrlo (desde la raíz del repo):
    python scripts/04c_monitoreo_y_planeacion/04_rangos_incertidumbre.py
    python scripts/04c_monitoreo_y_planeacion/04_rangos_incertidumbre.py --replicas 50

Listo cuando:
    Cada perfil con línea o tasa tiene su rango, el rango bajo no pasa del alto y el valor
    publicado cae dentro del rango en al menos 95% de los perfiles (si no, sale con código 1).
"""

# Encabezado estándar: agrega la raíz del repo a sys.path para poder importar src.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.consistency.rules import CONFIDENCE_LEVELS  # noqa: E402
from src.export.files import read_batch_results, write_csv_for_people  # noqa: E402
from src.export.tables import results_table  # noqa: E402
from src.models import registry  # noqa: E402
from src.models.predict import load_s1  # noqa: E402
from src.models.refit import refit_s3  # noqa: E402
from src.models.uncertainty import inside_share, percentile_range, s1_replicas, s3_replicas, s3_replicas_refit  # noqa: E402
from src.utils import get_path, load_config, set_seed  # noqa: E402
from src.utils.charts import save_html_page  # noqa: E402
from src.viz.ranges import range_examples, width_by_confidence  # noqa: E402

OUT_DIR = "04c_monitoreo_y_planeacion"
MIN_INSIDE = 0.95  # fracción mínima de perfiles con el valor publicado dentro de su rango
N_EXAMPLES = 12


# ===== 1. Argumentos =====
def parse_args(default_replicas: int) -> argparse.Namespace:
    """Lee los argumentos de la línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Rangos de incertidumbre (5% a 95%) de la línea y la tasa de cada perfil del lote de prueba, "
                    "con un bootstrap por vintage de los modelos publicados."
    )
    parser.add_argument("--replicas", type=int, default=default_replicas,
                        help=f"Réplicas del bootstrap (por omisión {default_replicas}, de configs/config.json).")
    parser.add_argument("--sin-graficas", action="store_true", help="No genera la gráfica HTML.")
    return parser.parse_args()


# ===== 2. Cálculo =====
def compute(config: dict, n_replicas: int) -> dict:
    """Corre los dos bootstraps y agrega los rangos al lote."""
    seed = config["seed"]
    reports = get_path(config, "reports_dir") / "03_estrategia_y_explicabilidad"
    batch = read_batch_results(reports / "consistencia_prueba.csv")
    decision = pd.read_csv(reports / "s4_sugerencia.csv", encoding="utf-8")
    processed, models = get_path(config, "processed_dir"), get_path(config, "models_dir")

    # S3: mismas vintages, hiperparámetros, rondas y Platt que el modelo publicado.
    _, m3 = registry.current(models, "s3")
    s3_train = pd.read_csv(processed / "s3_modelado.csv", encoding="utf-8")
    s3_train = s3_train[s3_train["VINTAGE"].isin(m3["vintages"]["modelo_final"])]
    has_rate = batch["tasa_impago"].notna().to_numpy()
    if m3.get("tipo_modelo", "xgboost") == "xgboost":
        params = {**m3["hiperparametros"], "nthread": 4}
        platt = (float(m3["calibracion"]["a"]), float(m3["calibracion"]["b"]))
        reps3 = s3_replicas(s3_train, params, int(m3["rondas"]), platt, batch.loc[has_rate], n_replicas, seed)
    else:  # una reserva activada (scorecard o GLM)
        reps3 = s3_replicas_refit(s3_train, lambda train: refit_s3(m3, train), batch.loc[has_rate], n_replicas, seed)

    # S1: la tabla producto × score publicada, con sus mismas vintages y niveles de respaldo.
    s1 = load_s1(models)
    s1_train = pd.read_csv(processed / "s1_modelado.csv", encoding="utf-8")
    s1_train = s1_train[s1_train["VINTAGE"].isin(s1.metadata["vintages"]["modelo_final"])]
    has_line = batch["linea_promedio"].notna().to_numpy()
    reps1 = s1_replicas(s1_train, s1.model.levels, batch.loc[has_line], n_replicas, seed)

    out = batch.copy()
    for prefix, mask, reps in (("tasa", has_rate, reps3), ("linea", has_line, reps1)):
        lo, hi = percentile_range(reps)
        out[f"{prefix}_rango_bajo"], out[f"{prefix}_rango_alto"] = np.nan, np.nan
        out.loc[mask, f"{prefix}_rango_bajo"], out.loc[mask, f"{prefix}_rango_alto"] = lo, hi
    return {"batch": out, "export": results_table(out, decision), "replicas": n_replicas,
            "inside": {"tasa": inside_share(out["tasa_impago"].to_numpy(), out["tasa_rango_bajo"].to_numpy(), out["tasa_rango_alto"].to_numpy()),
                       "linea": inside_share(out["linea_promedio"].to_numpy(), out["linea_rango_bajo"].to_numpy(), out["linea_rango_alto"].to_numpy())}}


def checks(results: dict) -> dict:
    """Comprobaciones del paso: cobertura de rangos, orden y valor publicado dentro."""
    b = results["batch"]
    out = {}
    for prefix, value in (("tasa", "tasa_impago"), ("linea", "linea_promedio")):
        has = b[value].notna()
        out[f"{prefix}: cada perfil con valor tiene rango y los demás no"] = bool(
            b.loc[has, f"{prefix}_rango_bajo"].notna().all() and b.loc[~has, f"{prefix}_rango_bajo"].isna().all())
        out[f"{prefix}: rango bajo ≤ rango alto"] = bool((b.loc[has, f"{prefix}_rango_bajo"] <= b.loc[has, f"{prefix}_rango_alto"]).all())
        out[f"{prefix}: valor publicado dentro del rango en ≥ {MIN_INSIDE:.0%} de los perfiles"] = results["inside"][prefix] >= MIN_INSIDE
    return out


# ===== 3. Guardado =====
def save_results(results: dict, config: dict) -> list:
    """Guarda el lote con rangos y la exportación para personas (UTF-8)."""
    out = get_path(config, "reports_dir") / OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    results["batch"].to_csv(out / "rangos_lote.csv", index=False, encoding="utf-8")
    return [out / "rangos_lote.csv", write_csv_for_people(results["export"], out / "resultados_lote_con_rangos.csv")]


# ===== 4. Gráficas =====
def make_charts(results: dict, config: dict) -> list:
    """Ejemplos de perfiles con su rango y ancho del rango por confianza, en una página HTML."""
    b = results["batch"]
    rated = b[b["tasa_rango_bajo"].notna()]
    # Ejemplos: los perfiles con más cuentas planeadas de cada nivel de confianza (4 por nivel).
    examples = pd.concat([rated[rated["confianza"] == c].nlargest(N_EXAMPLES // len(CONFIDENCE_LEVELS), "cuentas_planeadas")
                          for c in CONFIDENCE_LEVELS])
    path = get_path(config, "reports_dir") / OUT_DIR / "graficas" / "rangos.html"
    return [save_html_page([range_examples(examples), width_by_confidence(b)], path, "Rangos de incertidumbre de S1 y S3")]


# ===== 5. Programa principal =====
def main() -> int:
    """Corre el paso completo. Devuelve 1 si alguna comprobación falla."""
    config = load_config()
    args = parse_args(config["rangos"]["replicas"])
    set_seed(config["seed"])
    results = compute(config, args.replicas)
    written = save_results(results, config)
    if not args.sin_graficas:
        written += make_charts(results, config)
    result_checks = checks(results)

    b = results["batch"]
    print(f"Rangos de incertidumbre: {results['replicas']} réplicas por vintage, {len(b):,} perfiles del lote de prueba")
    for prefix, value in (("tasa", "tasa_impago"), ("linea", "linea_promedio")):
        d = b[b[value].notna()]
        width = (d[f"{prefix}_rango_alto"] - d[f"{prefix}_rango_bajo"]) / d[value]
        print(f"  {prefix}: {len(d):,} perfiles con rango; ancho mediano {width.median():.1%} del valor; "
              f"valor publicado dentro del rango en {results['inside'][prefix]:.1%}")
    d = b[b["tasa_impago"].notna()]
    width = (d["tasa_rango_alto"] - d["tasa_rango_bajo"]) / d["tasa_impago"]
    for level in CONFIDENCE_LEVELS:
        w = width[d["confianza"] == level]
        if len(w):
            print(f"    confianza {level:5s}: ancho mediano de la tasa {w.median():.1%} ({len(w):,} perfiles)")
    print("Comprobaciones:")
    for name, ok in result_checks.items():
        print(f"  [{'ok' if ok else 'FALLA'}] {name}")
    print("Archivos escritos:")
    for path in written:
        print(f"  - {path}")
    return 0 if all(result_checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
