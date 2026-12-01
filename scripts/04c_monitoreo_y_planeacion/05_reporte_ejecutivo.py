"""05 — Reporte ejecutivo de un lote: una página HTML para la gerencia.

Objetivo:
    Juntar en una sola página lo que ya calculan la 4B y la 4C para el lote de prueba: cifras
    clave, lo que hay que saber, crédito, riesgo, perfiles por revisar, estrategias, salud del
    modelo y alcance (src/viz/report_page.py). No estima nada nuevo; al final comprueba cada
    cifra de las tarjetas contra su tabla de origen. La interfaz genera el mismo reporte con el
    lote que cargue el usuario.

Entradas:
    - reports/03_estrategia_y_explicabilidad/consistencia_prueba.csv y s4_sugerencia.csv.
    - reports/04c_monitoreo_y_planeacion/salud_modelo.csv (de 01) y lectura_temprana.csv (de 03). Si
      falta alguna, el reporte sale sin esa parte y dice por qué.

Salidas (reports/04c_monitoreo_y_planeacion/):
    - reporte_ejecutivo.html
    - reporte_cifras.csv (las cifras de las tarjetas, para revisarlas)

Cómo correrlo (desde la raíz del repo):
    python scripts/04c_monitoreo_y_planeacion/05_reporte_ejecutivo.py

Listo cuando:
    El reporte se genera y todas sus cifras coinciden con las de sus fuentes (si no, sale
    con código 1).
"""

# Encabezado estándar: agrega la raíz del repo a sys.path para poder importar src.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.export.report import executive_report, report_sources, test_batch  # noqa: E402
from src.strategy.s4 import CHALLENGER, CHAMPION, NO_CONCLUSIVE  # noqa: E402
from src.utils import get_path, load_config, set_seed  # noqa: E402
from src.viz.report import decision_for, key_numbers, tiles  # noqa: E402

OUT_DIR = "04c_monitoreo_y_planeacion"


# ===== 1. Argumentos =====
def parse_args() -> argparse.Namespace:
    """Lee los argumentos de la línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Reporte ejecutivo del lote de prueba en una página HTML: cifras clave, riesgo, alertas, "
                    "estrategias, salud del modelo y lectura temprana."
    )
    parser.add_argument("--sin-graficas", action="store_true",
                        help="Solo escribe las cifras (reporte_cifras.csv), sin la página HTML.")
    return parser.parse_args()


# ===== 2. Cálculo =====
def compute(config: dict) -> dict:
    """Lee las fuentes y arma las cifras clave."""
    batch, sources = test_batch(config), report_sources(config)
    decision = decision_for(batch, sources["decision"])
    numbers = key_numbers(batch, decision, sources["health"], sources["early"])
    return {**sources, "batch": batch, "decision": decision, "numbers": numbers}


# ===== 3. Comprobación contra las fuentes =====
def verify(results: dict) -> dict:
    """Recalcula las cifras de las tarjetas por otro camino, directo de las tablas de origen."""
    b, n = results["batch"], results["numbers"]
    s4 = results["decision"]["sugerencia"].value_counts()
    rated = b[b["tasa_impago"].notna()]
    lined = b[b["linea_promedio"].notna()]
    checks = {
        "perfiles = filas del lote": n["perfiles"] == len(b),
        "crédito total = Σ cuentas planeadas × línea": bool(np.isclose(n["credito_total"], (lined["cuentas_planeadas"] * lined["linea_promedio"]).sum(), rtol=1e-9)),
        "tasa del lote = promedio de la tasa ponderado por cuentas": bool(np.isclose(n["tasa_mezcla"], np.average(rated["tasa_impago"], weights=rated["cuentas_planeadas"]), rtol=1e-12)),
        "alertas = perfiles con riesgo Crítico": n["alertas"] == int((b["nivel_riesgo"] == "Crítico").sum()),
        "sugerencias de S4 = conteos de la decisión": (n["s4_champ"], n["s4_daria"], n["s4_sin_diferencia"]) == tuple(
            float(s4.get(k, 0)) for k in (CHAMPION, CHALLENGER, NO_CONCLUSIVE)),
    }
    if results["health"] is not None:
        checks["salud: Estable + Revisar + Reentrenar = vintages monitoreadas"] = (
            n["salud_estable"] + n["salud_revisar"] + n["salud_reentrenar"] == len(results["health"]))
    if results["early"] is not None:
        checks["lectura temprana: lecturas = filas con rango habitual"] = (
            n["temprana_encima"] + n["temprana_linea"] + n["temprana_debajo"] == int(results["early"]["rango_bajo"].notna().sum()))
    return checks


# ===== 4. Guardado =====
def save_results(results: dict, config: dict) -> list:
    """Guarda las cifras de las tarjetas (UTF-8)."""
    out = get_path(config, "reports_dir") / OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tiles(results["numbers"]), columns=["Tarjeta", "Cifra", "Nota"]).to_csv(
        out / "reporte_cifras.csv", index=False, encoding="utf-8")
    return [out / "reporte_cifras.csv"]


# ===== 5. Gráficas =====
def make_charts(results: dict, config: dict) -> list:
    """La página del reporte."""
    path = get_path(config, "reports_dir") / OUT_DIR / "reporte_ejecutivo.html"
    path.write_text(executive_report(config, results["batch"], "Lote de prueba del proyecto."), encoding="utf-8")
    return [path]


# ===== 6. Programa principal =====
def main() -> int:
    """Corre el paso completo. Devuelve 1 si alguna cifra no coincide con su fuente."""
    args = parse_args()
    config = load_config()
    set_seed(config["seed"])
    results = compute(config)
    written = save_results(results, config)
    if not args.sin_graficas:
        written += make_charts(results, config)
    checks = verify(results)

    print("Reporte ejecutivo del lote de prueba:")
    for title, value, note in tiles(results["numbers"]):
        print(f"  {title}: {value} — {note}")
    print("Comprobaciones contra las fuentes:")
    for name, ok in checks.items():
        print(f"  [{'ok' if ok else 'FALLA'}] {name}")
    print("Archivos escritos:")
    for path in written:
        print(f"  - {path}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
