"""02 — Planeador de colocación: escenarios de cartera comparados.

Objetivo:
    Probar src/strategy/portfolio.py con dos escenarios armados del lote de prueba de la Fase 3:
    - «Mezcla completa»: todos los perfiles de una vintage (por omisión 202608, que incluye
      DARIA 2.0 y así ejercita los perfiles sin tasa), con sus cuentas como cuentas planeadas;
    - «Sin el score más bajo»: la misma mezcla sin el rango de score más bajo de cada familia.
    Por escenario: crédito total, línea promedio, tasa de impago de la mezcla, cuentas en
    Over30 de cada 1,000 expuestas (decisión de Luis, opción A), reparto por nivel de riesgo y
    confianza, y los perfiles sin tasa con su motivo. Es un escenario, no una recomendación.
    Después comprueba que las cifras coinciden con las del lote.

Entradas:
    - reports/03_estrategia_y_explicabilidad/consistencia_prueba.csv (perfiles evaluados).
    - models/s3/<publicado>/metadata.json (umbral P80, el límite de ejemplo).

Salidas (reports/04c_monitoreo_y_planeacion/):
    - planeador_comparacion.csv, planeador_niveles.csv, planeador_sin_tasa.csv,
      planeador_frases.csv y graficas/planeador.html.

Cómo correrlo (desde la raíz del repo):
    python scripts/04c_monitoreo_y_planeacion/02_planeador_colocacion.py
    python scripts/04c_monitoreo_y_planeacion/02_planeador_colocacion.py --vintage 202603 --limite 0.08

Listo cuando:
    Los dos escenarios salen comparados y todas las comprobaciones contra el lote pasan (si
    no, sale con código 1).
"""

# Encabezado estándar: agrega la raíz del repo a sys.path para poder importar src.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data import catalog as cat  # noqa: E402
from src.export.files import read_batch_results  # noqa: E402
from src.models import registry  # noqa: E402
from src.strategy.portfolio import (  # noqa: E402
    PER, compare_mixes, excluded_profiles, level_table, mix_phrase, summarize_mix,
)
from src.utils import get_path, load_config, set_seed  # noqa: E402
from src.utils.charts import save_html_page  # noqa: E402
from src.viz.portfolio import comparison_chart, levels_chart  # noqa: E402

OUT_DIR = "04c_monitoreo_y_planeacion"
FULL, NO_LOW = "Mezcla completa", "Sin el score más bajo"


# ===== 1. Argumentos =====
def parse_args() -> argparse.Namespace:
    """Lee los argumentos de la línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Compara dos escenarios de colocación armados del lote de prueba: crédito total, tasa de impago "
                    "de la mezcla, Over30 de cada 1,000 expuestas y reparto por nivel de riesgo."
    )
    parser.add_argument("--vintage", type=int, default=202608, help="Vintage del lote de prueba que forma la mezcla (por omisión 202608).")
    parser.add_argument("--limite", type=float, default=None,
                        help="Tasa máxima de la mezcla, como fracción (por omisión, el umbral de riesgo Alto, P80, de S3).")
    parser.add_argument("--sin-graficas", action="store_true", help="No genera la gráfica HTML.")
    return parser.parse_args()


# ===== 2. Cálculo =====
def lowest_score(df: pd.DataFrame) -> np.ndarray:
    """True si el perfil está en el rango de score más bajo de su familia."""
    family = df["STRATEGY"].map(cat.STRATEGY_FAMILY)
    return np.array([s == cat.SCORES_BY_FAMILY[f][0] for s, f in zip(df["SCORE_TAG"], family)])


def compute(config: dict, vintage: int, limit) -> dict:
    """Arma los dos escenarios y los compara."""
    batch = read_batch_results(get_path(config, "reports_dir") / "03_estrategia_y_explicabilidad" / "consistencia_prueba.csv")
    if vintage not in set(batch["VINTAGE"]):
        raise ValueError(f"La vintage {vintage} no está en el lote de prueba ({batch['VINTAGE'].min()}–{batch['VINTAGE'].max()}).")
    if limit is None:
        _, metadata = registry.current(get_path(config, "models_dir"), "s3")
        limit = float(metadata["umbrales_riesgo"]["p80"])
    full = batch[batch["VINTAGE"] == vintage].reset_index(drop=True)
    scenarios = {FULL: full, NO_LOW: full[~lowest_score(full)].reset_index(drop=True)}
    excluded = pd.concat([excluded_profiles(df).assign(Escenario=name) for name, df in scenarios.items()], ignore_index=True)
    phrases = pd.DataFrame({"Escenario": list(scenarios), "Frase de lectura": [mix_phrase(n, df, limit) for n, df in scenarios.items()]})
    return {"scenarios": scenarios, "limit": limit, "vintage": vintage, "comparison": compare_mixes(scenarios, limit),
            "levels": level_table(scenarios), "excluded": excluded, "phrases": phrases}


# ===== 3. Guardado =====
def save_results(results: dict, config: dict) -> list:
    """Guarda las tablas en reports/04c_monitoreo_y_planeacion/ (UTF-8)."""
    out = get_path(config, "reports_dir") / OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for key, name in (("comparison", "planeador_comparacion.csv"), ("levels", "planeador_niveles.csv"),
                      ("excluded", "planeador_sin_tasa.csv"), ("phrases", "planeador_frases.csv")):
        results[key].to_csv(out / name, index=False, encoding="utf-8")
        written.append(out / name)
    return written


# ===== 4. Comprobación contra el lote =====
def verify(results: dict) -> dict:
    """Recalcula cada cifra directo del lote y la compara con la del planeador."""
    checks = {}
    for name, df in results["scenarios"].items():
        s = summarize_mix(df)
        rated = df[df["tasa_impago"].notna()]
        manual_rate = float((rated["cuentas_planeadas"] * rated["tasa_impago"]).sum() / rated["cuentas_planeadas"].sum())
        lv = results["levels"]
        lv = lv[(lv["Escenario"] == name) & (lv["Indicador"] == "Nivel de riesgo")]
        checks[f"{name}: crédito total = Σ monto del lote"] = np.isclose(s["credito_total"], df["monto_total"].sum(), rtol=1e-12)
        checks[f"{name}: tasa de la mezcla = promedio ponderado del lote"] = np.isclose(s["tasa_mezcla"], manual_rate, rtol=1e-12)
        checks[f"{name}: Over30 de cada {PER:,} = {PER:,} × tasa"] = np.isclose(s["over30_por_1000"], PER * manual_rate, rtol=1e-12)
        checks[f"{name}: niveles suman las cuentas planeadas"] = np.isclose(lv["Cuentas planeadas"].sum(), df["cuentas_planeadas"].sum())
        checks[f"{name}: cuentas con tasa + sin tasa = total"] = np.isclose(s["cuentas_con_tasa"] + s["cuentas_sin_tasa"], s["cuentas_planeadas"])
    return {k: bool(v) for k, v in checks.items()}


# ===== 5. Gráficas =====
def make_charts(results: dict, config: dict) -> list:
    """Comparación de escenarios y reparto por nivel de riesgo, en una página HTML."""
    path = get_path(config, "reports_dir") / OUT_DIR / "graficas" / "planeador.html"
    figs = [comparison_chart(results["comparison"]), levels_chart(results["levels"])]
    return [save_html_page(figs, path, f"Planeador de colocación (escenarios con la vintage {results['vintage']})")]


# ===== 6. Programa principal =====
def main() -> int:
    """Corre el paso completo. Devuelve 1 si alguna comprobación contra el lote falla."""
    args = parse_args()
    config = load_config()
    set_seed(config["seed"])
    results = compute(config, args.vintage, args.limite)
    written = save_results(results, config)
    if not args.sin_graficas:
        written += make_charts(results, config)
    checks = verify(results)

    print(f"Planeador de colocación: vintage {results['vintage']}, límite de tasa {results['limit']:.2%}")
    for phrase in results["phrases"]["Frase de lectura"]:
        print(f"  - {phrase}")
    print("Comprobaciones contra el lote:")
    for name, ok in checks.items():
        print(f"  [{'ok' if ok else 'FALLA'}] {name}")
    print("Archivos escritos:")
    for path in written:
        print(f"  - {path}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
