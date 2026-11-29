"""02 — Ficha de un perfil.

Objetivo:
    Probar las gráficas de src/viz/profile.py con perfiles de ejemplo del lote de prueba de la
    Fase 3: semáforo del nivel de riesgo, línea comparada con la del producto y la global,
    factores que suben y bajan la línea (S1) y la tasa (S3) con sus frases, y la tabla de
    resultado (confianza, estado y motivo). Cada ficha es un solo HTML.

    Sin parámetros se hace una ficha por cada estado del lote (evaluable, no evaluable en
    riesgo, fuera de dominio…): el perfil con más cuentas planeadas de ese estado. Así se ven
    todos los casos que la app tendrá que mostrar.

Entradas:
    - reports/03_estrategia_y_explicabilidad/consistencia_prueba.csv (lote de prueba ya
      evaluado con apply_rules, de 05_reglas_consistencia.py).
    - models/s1/ y models/s3/ (modelos publicados y umbrales de riesgo).
    - src/explain/profile.py y src/viz/profile.py.

Salidas:
    - reports/04b_interpretabilidad/fichas_ejemplo.csv: perfiles elegidos con su frase de
      resultado y sus factores.
    - reports/04b_interpretabilidad/graficas/ficha_<estado>.html (se omiten con --sin-graficas).

Cómo correrlo (desde la raíz del repo):
    python scripts/04b_interpretabilidad/02_graficas_perfil.py
    python scripts/04b_interpretabilidad/02_graficas_perfil.py --filas 0 15 230

Listo cuando:
    Cada perfil de ejemplo produce su ficha y la línea de la ficha coincide con la del lote
    (si no, sale con código 1).
"""

# Encabezado estándar: agrega la raíz del repo a sys.path para poder importar src.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.consistency.rules import STATUS_OK  # noqa: E402
from src.data import catalog as cat  # noqa: E402
from src.explain.profile import FACTOR_COLUMNS, OUTPUT_S1, OUTPUT_S3, explain_profiles, line_references, result_phrase  # noqa: E402
from src.explain.s1_factors import S1_SCALE_NOTE  # noqa: E402
from src.explain.shap_values import SCALE_NOTE  # noqa: E402
from src.export.files import read_batch_results, write_csv_for_people  # noqa: E402
from src.models.predict import load_s1, load_s3  # noqa: E402
from src.utils import get_path, load_config, set_seed  # noqa: E402
from src.utils.charts import save_html_page  # noqa: E402
from src.viz.profile import factor_chart, line_comparison, result_table, risk_traffic_light  # noqa: E402


# ===== 1. Argumentos =====
def parse_args() -> argparse.Namespace:
    """Lee los argumentos de la línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Genera la ficha (semáforo de riesgo, línea comparada, factores y resultado) de perfiles del lote de "
                    "prueba. Sin --filas elige un perfil por estado."
    )
    parser.add_argument("--filas", type=int, nargs="+", default=None,
                        help="Posiciones (desde 0) de los perfiles del lote de prueba que se quieren ver.")
    parser.add_argument("--sin-graficas", action="store_true", help="No genera las fichas HTML (solo la tabla).")
    return parser.parse_args()


# ===== 2. Cálculo =====
def example_rows(batch: pd.DataFrame) -> list:
    """Un perfil por estado: el de más cuentas planeadas (empates: por la llave, en orden)."""
    ordered = batch.sort_values(["cuentas_planeadas"] + cat.COHORT_COLUMNS, ascending=[False] + [True] * 7, kind="mergesort")
    picked = ordered.drop_duplicates("estado")
    order = {STATUS_OK: 0}  # el evaluable primero; los demás en orden alfabético
    return sorted(picked.index, key=lambda i: (order.get(batch.at[i, "estado"], 1), batch.at[i, "estado"]))


def compute(config: dict, rows: list = None) -> dict:
    """Resultado, referencias de la línea y factores de cada perfil elegido."""
    batch_path = get_path(config, "reports_dir") / "03_estrategia_y_explicabilidad" / "consistencia_prueba.csv"
    batch = read_batch_results(batch_path)
    by_status = rows is None
    rows = example_rows(batch) if by_status else rows
    bad = [r for r in rows if not 0 <= r < len(batch)]
    if bad:
        raise ValueError(f"Filas fuera del lote (0 a {len(batch) - 1}): {bad}")
    chosen = batch.loc[rows].reset_index(drop=True)
    models = get_path(config, "models_dir")
    s1, s3 = load_s1(models), load_s3(models)
    thresholds = {k: s3.metadata["umbrales_riesgo"][k] for k in ("p50", "p80", "p95")}

    # Qué hace: referencias de la línea (global y del producto) y factores de S1 y S3, con las
    # funciones de src/explain/profile.py. Por qué: la ficha solo muestra cifras ya calculadas.
    profiles = chosen[cat.COHORT_COLUMNS]
    refs = line_references(s1.model, profiles)
    factors = explain_profiles(profiles, s1.model, s3.booster, chosen["linea_promedio"].notna(), chosen["tasa_impago"].notna())
    # Verificación: la línea de la descomposición es la línea del lote (donde hay línea).
    has_line = chosen["linea_promedio"].notna()
    line_ok = bool(np.allclose(refs.loc[has_line, "linea_estimada"], chosen.loc[has_line, "linea_promedio"], rtol=1e-9))
    return {"batch_rows": rows, "chosen": chosen, "refs": refs, "factors": factors, "thresholds": thresholds,
            "line_ok": line_ok, "horizon": int(config["horizon_mob"]), "by_status": by_status}


def summary_table(results: dict) -> pd.DataFrame:
    """Una fila por perfil elegido: posición en el lote, llave, estado, frase de resultado y factores."""
    chosen, factors = results["chosen"], results["factors"]
    rows = []
    for i, row in chosen.iterrows():
        f = factors[factors["fila"] == i]
        rows.append({"fila_lote": results["batch_rows"][i], **{c: row[c] for c in cat.COHORT_COLUMNS}, "estado": row["estado"],
                     "frase_resultado": result_phrase(row),
                     "factores_s1": " | ".join(f.loc[f["salida"] == OUTPUT_S1, "frase"]),
                     "factores_s3": " | ".join(f.loc[f["salida"] == OUTPUT_S3, "frase"])})
    return pd.DataFrame(rows)


# ===== 3. Guardado =====
def save_results(results: dict, config: dict) -> list:
    """Guarda la tabla de perfiles de ejemplo (UTF-8)."""
    out = get_path(config, "reports_dir") / "04b_interpretabilidad" / "fichas_ejemplo.csv"
    return [write_csv_for_people(summary_table(results), out)]


# ===== 4. Gráficas =====
def profile_figures(row: pd.Series, refs: pd.Series, factors: pd.DataFrame, thresholds: dict, horizon: int) -> list:
    """Las cuatro piezas de la ficha de un perfil, en el orden en que se leen."""
    reason = row["motivo"]
    f1 = factors.loc[factors["salida"] == OUTPUT_S1, FACTOR_COLUMNS]
    f3 = factors.loc[factors["salida"] == OUTPUT_S3, FACTOR_COLUMNS]
    return [
        result_table(row),
        risk_traffic_light(row["tasa_impago"], row["nivel_riesgo"], thresholds, reason, horizon),
        line_comparison(row["linea_promedio"], refs["linea_producto"], refs["linea_global"], row["PRODUCT"], reason),
        factor_chart(f1, OUTPUT_S1, S1_SCALE_NOTE, reason if pd.isna(row["linea_promedio"]) else ""),
        factor_chart(f3, OUTPUT_S3, SCALE_NOTE, reason if pd.isna(row["tasa_impago"]) else ""),
    ]


def make_charts(results: dict, config: dict) -> list:
    """Una ficha HTML por perfil: ficha_<estado>.html (o ficha_fila_<n>.html si se dieron --filas)."""
    out = get_path(config, "reports_dir") / "04b_interpretabilidad" / "graficas"
    chosen, refs, factors = results["chosen"], results["refs"], results["factors"]
    written = []
    for i, row in chosen.iterrows():
        figs = profile_figures(row, refs.loc[i], factors[factors["fila"] == i], results["thresholds"], results["horizon"])
        name = row["estado"].replace(" ", "_") if results["by_status"] else f"fila_{results['batch_rows'][i]}"
        title = f"Ficha del perfil: {row['STRATEGY']} · {row['PRODUCT']} · {row['CHANNEL']} · {row['AGE_TAG']} · score {row['SCORE_TAG']} · vintage {row['VINTAGE']}"
        written.append(save_html_page(figs, out / f"ficha_{name}.html", title))
    return written


# ===== 5. Programa principal =====
def main() -> int:
    """Corre el paso completo. Devuelve 1 si una fila no existe o la línea no coincide con el lote."""
    args = parse_args()
    config = load_config()
    set_seed(config["seed"])
    try:
        results = compute(config, args.filas)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1
    written = save_results(results, config)
    if not args.sin_graficas:
        written += make_charts(results, config)

    print(f"Fichas de {len(results['chosen'])} perfiles del lote de prueba:")
    for _, row in summary_table(results).iterrows():
        print(f"  - fila {row['fila_lote']} ({row['estado']}): {row['frase_resultado']}")
    print(f"  La línea de la ficha coincide con la del lote: {'sí' if results['line_ok'] else 'NO'}")
    print("Archivos escritos:")
    for path in written:
        print(f"  - {path}")
    return 0 if results["line_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
