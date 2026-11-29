"""04 — Gráficas de contexto.

Objetivo:
    Probar las gráficas de src/viz/context.py con los datos de las Fases 1 y 3:
    - cómo crece Over30 mes a mes después del booking, para entender qué significa "a 6 meses";
    - la comparación de estrategias (S4): la diferencia de impago por perfil con su intervalo
      y la sugerencia, explicada en frases, más un perfil de ejemplo por cada resultado
      (r.Reca champ, DARIA 1.6 y sin diferencia concluyente).
    Todo va en un solo HTML.

Entradas:
    - reports/01_datos/curvas_over30_estrategia.csv (de 04_madurez_y_curvas.py).
    - reports/03_estrategia_y_explicabilidad/s4_sugerencia.csv (de 04_s4_sugerencia_y_validacion.py).

Salidas:
    - reports/04b_interpretabilidad/graficas/contexto.html (se omite con --sin-graficas).

Cómo correrlo (desde la raíz del repo):
    python scripts/04b_interpretabilidad/04_graficas_contexto.py

Listo cuando:
    Las dos gráficas se generan y ninguna frase de S4 usa lenguaje causal (si no, sale con
    código 1).
"""

# Encabezado estándar: agrega la raíz del repo a sys.path para poder importar src.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402

import pandas as pd  # noqa: E402

from src.explain.phrases import causal_terms  # noqa: E402
from src.strategy.s4 import CHALLENGER, CHAMPION, NO_CONCLUSIVE, comparison_phrase  # noqa: E402
from src.utils import get_path, load_config, set_seed  # noqa: E402
from src.utils.charts import save_html_page  # noqa: E402
from src.viz.context import over30_curve, s4_overview, s4_profile  # noqa: E402


# ===== 1. Argumentos =====
def parse_args() -> argparse.Namespace:
    """Lee los argumentos de la línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Genera las gráficas de contexto: curva de Over30 por MOB y comparación de estrategias (S4) con su "
                    "intervalo y sus frases."
    )
    parser.add_argument("--max-mob", type=int, default=12, help="Último MOB de la curva de Over30 (12 por omisión).")
    parser.add_argument("--sin-graficas", action="store_true", help="No genera el HTML (solo revisa las frases).")
    return parser.parse_args()


# ===== 2. Cálculo =====
def example_profiles(decision: pd.DataFrame) -> pd.DataFrame:
    """Un perfil por resultado (r.Reca champ, DARIA 1.6, sin diferencia): el de más cohortes en total."""
    d = decision[decision["sugerencia"].isin([CHAMPION, CHALLENGER, NO_CONCLUSIVE])].copy()
    d["_cohortes"] = d["cohortes_champ"] + d["cohortes_daria"]
    d = d.sort_values(["_cohortes", "PERFIL"], ascending=[False, True], kind="mergesort").drop_duplicates("sugerencia")
    order = {CHAMPION: 0, CHALLENGER: 1, NO_CONCLUSIVE: 2}
    return d.sort_values("sugerencia", key=lambda s: s.map(order)).drop(columns="_cohortes").reset_index(drop=True)


def compute(config: dict) -> dict:
    """Lee las curvas y la decisión de S4, arma las frases y revisa que no usen lenguaje causal."""
    reports = get_path(config, "reports_dir")
    curves = pd.read_csv(reports / "01_datos" / "curvas_over30_estrategia.csv", encoding="utf-8")
    decision = pd.read_csv(reports / "03_estrategia_y_explicabilidad" / "s4_sugerencia.csv", encoding="utf-8")
    phrases = decision.apply(comparison_phrase, axis=1)
    causal = [p for p in phrases if causal_terms(p)]
    return {"curves": curves, "decision": decision, "examples": example_profiles(decision), "phrases": phrases,
            "causal": causal, "horizon": int(config["horizon_mob"])}


# ===== 3. Gráficas =====
def make_charts(results: dict, config: dict, max_mob: int) -> list:
    """Un solo HTML: curva de Over30, panorama de S4 y un perfil de ejemplo por resultado."""
    figs = [over30_curve(results["curves"], results["horizon"], max_mob), s4_overview(results["decision"])]
    figs += [s4_profile(row, results["horizon"]) for _, row in results["examples"].iterrows()]
    out = get_path(config, "reports_dir") / "04b_interpretabilidad" / "graficas" / "contexto.html"
    return [save_html_page(figs, out, "Contexto: el horizonte de 6 meses y la comparación de estrategias")]


# ===== 4. Programa principal =====
def main() -> int:
    """Corre el paso completo. Devuelve 1 si alguna frase de S4 usa lenguaje causal."""
    args = parse_args()
    config = load_config()
    set_seed(config["seed"])
    results = compute(config)
    written = [] if args.sin_graficas else make_charts(results, config, args.max_mob)

    d = results["decision"]
    print(f"Curva de Over30: {results['curves']['STRATEGY'].nunique()} estrategias en el archivo, hasta MOB {args.max_mob}")
    print(f"Comparación S4: {len(d)} filas; con intervalo: {int(d['ic_inferior'].notna().sum())}")
    print("  " + " · ".join(f"{k} {v}" for k, v in d["sugerencia"].value_counts().items()))
    print("Perfiles de ejemplo:")
    for _, row in results["examples"].iterrows():
        print(f"  - {comparison_phrase(row)}")
    print(f"Frases de S4 con lenguaje causal: {len(results['causal'])}")
    print("Archivos escritos:")
    for path in written:
        print(f"  - {path}")
    return 0 if not results["causal"] else 1


if __name__ == "__main__":
    sys.exit(main())
