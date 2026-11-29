"""03 — Vista de un lote de perfiles.

Objetivo:
    Probar las gráficas de src/viz/batch.py con el lote de prueba de la Fase 3: cuántos
    perfiles caen en cada nivel de riesgo, de confianza, de estado y con alerta; la tabla de
    perfiles con alerta de revisión (riesgo Crítico), y el mapa de calor de la tasa esperada
    por producto × canal. Todo va en un solo HTML.

Entradas:
    - reports/03_estrategia_y_explicabilidad/consistencia_prueba.csv (lote de prueba ya
      evaluado con apply_rules, de 05_reglas_consistencia.py).
    - src/export/tables.py (conteos) y src/viz/batch.py (gráficas).

Salidas:
    - reports/04b_interpretabilidad/graficas/lote.html (se omite con --sin-graficas).

Cómo correrlo (desde la raíz del repo):
    python scripts/04b_interpretabilidad/03_graficas_lote.py

Listo cuando:
    El lote de prueba produce las gráficas y, en cada indicador, los perfiles contados suman
    el total del lote (si no, sale con código 1).
"""

# Encabezado estándar: agrega la raíz del repo a sys.path para poder importar src.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402

from src.export.files import read_batch_results  # noqa: E402
from src.export.tables import INDICATORS, supervision_summary  # noqa: E402
from src.utils import get_path, load_config, set_seed  # noqa: E402
from src.utils.charts import save_html_page  # noqa: E402
from src.viz.batch import alerts_table, counts_chart, rate_heatmap  # noqa: E402


# ===== 1. Argumentos =====
def parse_args() -> argparse.Namespace:
    """Lee los argumentos de la línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Genera la vista de un lote: perfiles por nivel de riesgo, confianza, estado y alerta; tabla de "
                    "alertas y mapa de calor de la tasa por producto × canal."
    )
    parser.add_argument("--max-alertas", type=int, default=20, help="Cuántos perfiles con alerta muestra la tabla (20 por omisión).")
    parser.add_argument("--sin-graficas", action="store_true", help="No genera el HTML (solo revisa los conteos).")
    return parser.parse_args()


# ===== 2. Cálculo =====
def compute(config: dict) -> dict:
    """Lee el lote de prueba y cuenta sus perfiles por indicador."""
    path = get_path(config, "reports_dir") / "03_estrategia_y_explicabilidad" / "consistencia_prueba.csv"
    results = read_batch_results(path)
    summary = supervision_summary(results)
    # Verificación: en cada indicador, las categorías cubren todo el lote.
    totals = summary.groupby("Indicador")["Perfiles"].sum()
    return {"results": results, "summary": summary, "complete": bool((totals == len(results)).all())}


# ===== 3. Gráficas =====
def make_charts(results: dict, config: dict, max_alerts: int) -> list:
    """Un solo HTML con los conteos, la tabla de alertas y el mapa de calor."""
    figs = [counts_chart(results["summary"], indicator) for indicator in INDICATORS]
    figs += [alerts_table(results["results"], max_alerts), rate_heatmap(results["results"])]
    out = get_path(config, "reports_dir") / "04b_interpretabilidad" / "graficas" / "lote.html"
    return [save_html_page(figs, out, f"Lote de prueba: {len(results['results']):,} perfiles")]


# ===== 4. Programa principal =====
def main() -> int:
    """Corre el paso completo. Devuelve 1 si algún indicador no cubre todo el lote."""
    args = parse_args()
    config = load_config()
    set_seed(config["seed"])
    results = compute(config)
    written = [] if args.sin_graficas else make_charts(results, config, args.max_alertas)

    s = results["summary"]
    print(f"Lote de prueba: {len(results['results']):,} perfiles")
    for indicator in INDICATORS:
        parts = [f"{r['Categoría']} {r['Perfiles']:,} ({r['% de perfiles']:.1f}%)" for _, r in s[s["Indicador"] == indicator].iterrows()]
        print(f"  {indicator}: " + " · ".join(parts))
    print(f"  Cada indicador cubre todo el lote: {'sí' if results['complete'] else 'NO'}")
    print("Archivos escritos:")
    for path in written:
        print(f"  - {path}")
    return 0 if results["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
