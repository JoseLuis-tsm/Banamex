"""03 — Lectura temprana de las vintages que todavía no llegan a 6 meses.

Objetivo:
    Para cada vintage inmadura (202604–202609) y estrategia, comparar el Over30 que lleva en
    su último MOB contra el que tenían a esa misma edad los mismos perfiles en las vintages
    maduras de la estrategia (O/E), y leerlo contra su rango habitual: por encima, en línea o
    por debajo de lo habitual (src/monitoring/early.py). Sin datos suficientes sale "Sin
    evidencia suficiente"; DARIA 2.0, "No evaluable en riesgo". No afirma causas.

    El rango habitual es el O/E de cada vintage madura contra las demás (5% a 95%), así que
    "por encima" quiere decir más de lo que suele variar una vintage normal.

Entradas:
    - data/processed/base_estandar.csv (cohortes por MOB).
    - configs/config.json → "monitoreo" (min_expuestas, min_vintages_referencia) y horizon_mob.

Salidas (reports/04c_monitoreo_y_planeacion/):
    - lectura_temprana.csv: una fila por vintage inmadura y estrategia, con su lectura y motivo.
    - graficas/lectura_temprana.html.

Cómo correrlo (desde la raíz del repo):
    python scripts/04c_monitoreo_y_planeacion/03_lectura_temprana.py

Listo cuando:
    Cada vintage inmadura y estrategia tiene su lectura o su motivo (si no, sale con código 1).
"""

# Encabezado estándar: agrega la raíz del repo a sys.path para poder importar src.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402

import pandas as pd  # noqa: E402

from src.data import catalog as cat  # noqa: E402
from src.data.cohorts import mature_vintages  # noqa: E402
from src.monitoring.early import READINGS, coverage_note, early_reading  # noqa: E402
from src.utils import get_path, load_config, set_seed  # noqa: E402
from src.utils.charts import save_html_page  # noqa: E402
from src.viz.monitoring import early_chart  # noqa: E402

OUT_DIR = "04c_monitoreo_y_planeacion"


# ===== 1. Argumentos =====
def parse_args() -> argparse.Namespace:
    """Lee los argumentos de la línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Lectura temprana: compara el Over30 de cada vintage inmadura con el de los mismos perfiles a su "
                    "misma edad en las vintages maduras, contra su rango habitual."
    )
    parser.add_argument("--sin-graficas", action="store_true", help="No genera la gráfica HTML.")
    return parser.parse_args()


# ===== 2. Cálculo =====
def compute(config: dict) -> dict:
    """Lee las cohortes hasta MOB H − 1 y calcula la lectura de cada vintage inmadura."""
    horizon = config["horizon_mob"]
    base = pd.read_csv(get_path(config, "processed_dir") / "base_estandar.csv", encoding="utf-8",
                       usecols=cat.COHORT_COLUMNS + ["MOB", "ENRACCTS", "OVER30ACCTS"])
    # Qué hace: solo MOB < H; las inmaduras no pasan de H − 1, así que no hace falta más.
    base = base[base["MOB"] < horizon]
    vintages = sorted(int(v) for v in base["VINTAGE"].unique())
    mature = mature_vintages(vintages, horizon)
    immature = [v for v in vintages if v not in set(mature)]
    table = early_reading(base, immature, mature, config["monitoreo"])
    return {"table": table, "mature": mature, "immature": immature}


# ===== 3. Guardado =====
def save_results(results: dict, config: dict) -> list:
    """Guarda la lectura en reports/04c_monitoreo_y_planeacion/ (UTF-8)."""
    out = get_path(config, "reports_dir") / OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    results["table"].to_csv(out / "lectura_temprana.csv", index=False, encoding="utf-8")
    return [out / "lectura_temprana.csv"]


# ===== 4. Gráficas =====
def make_charts(results: dict, config: dict) -> list:
    """Lectura temprana contra el rango habitual, en una página HTML."""
    path = get_path(config, "reports_dir") / OUT_DIR / "graficas" / "lectura_temprana.html"
    return [save_html_page([early_chart(results["table"])], path, "Lectura temprana de las vintages inmaduras")]


# ===== 5. Programa principal =====
def main() -> int:
    """Corre el paso completo. Devuelve 1 si alguna fila queda sin lectura o sin motivo."""
    args = parse_args()
    config = load_config()
    set_seed(config["seed"])
    results = compute(config)
    written = save_results(results, config)
    if not args.sin_graficas:
        written += make_charts(results, config)

    t = results["table"]
    print(f"Lectura temprana: {len(results['immature'])} vintages inmaduras, referencia {len(results['mature'])} vintages maduras")
    for r in t.itertuples():
        oe = f"O/E {r.oe:.2f} (habitual {r.rango_bajo:.2f}–{r.rango_alto:.2f})" if pd.notna(r.rango_bajo) else "—"
        print(f"  {r.VINTAGE} MOB {r.MOB} {r.STRATEGY:13s} {oe:36s} → {r.lectura}")
    note = coverage_note(t.dropna(subset=["cobertura"]))
    print(f"  {note}" if note else "  Cobertura de referencia: 90% o más en todas las lecturas.")
    print("Archivos escritos:")
    for path in written:
        print(f"  - {path}")
    complete = t["lectura"].isin(READINGS).all() and t["motivo"].str.len().gt(0).all()
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
