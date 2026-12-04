"""01 — Glosario de la interfaz.

Objetivo:
    Revisar y exportar el glosario de src/viz/glossary.py: la definición breve, en español
    llano, de cada término que ve el usuario. Lo usan los textos al pasar el cursor de las
    gráficas de la Fase 4B y la app (Fase 4).

Entradas:
    - src/viz/glossary.py (no lee datos).

Salidas:
    - reports/04b_interpretabilidad/glosario.csv (UTF-8): término, categoría,
      definición y clave.

Cómo correrlo (desde la raíz del repo):
    python scripts/04b_interpretabilidad/01_glosario.py

Listo cuando:
    Están todos los términos del glosario de docs/especificacion.md §7 y ninguna definición usa
    lenguaje causal. Si algo falla, sale con código 1.
"""

# Encabezado estándar: agrega la raíz del repo a sys.path para poder importar src.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402

from src.explain.phrases import causal_terms  # noqa: E402
from src.export.files import write_csv_for_people  # noqa: E402
from src.utils import get_path, load_config, set_seed  # noqa: E402
from src.viz.glossary import GLOSSARY, define, glossary_table  # noqa: E402

# Términos del glosario de docs/especificacion.md §7 que deben tener definición (claves de GLOSSARY).
REQUIRED = ["booking", "vintage", "mob", "cohorte", "perfil", "over30", "gcl", "ncl",
            "cuentas_expuestas", "recalibration", "daria", "evidencia"]


# ===== 1. Argumentos =====
def parse_args() -> argparse.Namespace:
    """Lee los argumentos de la línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Revisa el glosario de la interfaz (términos completos, sin lenguaje causal) y lo exporta a CSV."
    )
    parser.add_argument("--sin-graficas", action="store_true", help="Este paso no genera gráficas; se acepta por uniformidad.")
    return parser.parse_args()


# ===== 2. Cálculo =====
def compute() -> dict:
    """Arma la tabla del glosario y revisa que esté completo y sin lenguaje causal."""
    # Qué hace: busca las claves obligatorias que falten y las definiciones con palabras
    # causales (lista de src/explain/phrases.py). Por qué: el usuario final lee estas
    # definiciones al pasar el cursor, y no deben sugerir causas.
    missing = [k for k in REQUIRED if k not in GLOSSARY]
    found = {k: causal_terms(define(k)) for k in GLOSSARY}
    causal = {k: words for k, words in found.items() if words}
    return {"table": glossary_table(), "missing": missing, "causal": causal}


# ===== 3. Guardado =====
def save_results(results: dict, config: dict) -> list:
    """Guarda el glosario en reports/04b_interpretabilidad/glosario.csv (UTF-8)."""
    out = get_path(config, "reports_dir") / "04b_interpretabilidad" / "glosario.csv"
    return [write_csv_for_people(results["table"], out)]


# ===== 4. Programa principal =====
def main() -> int:
    """Corre el paso completo. Devuelve 0 si todo salió bien y 1 si el glosario falla una revisión."""
    parse_args()
    config = load_config()
    set_seed(config["seed"])

    results = compute()
    written = save_results(results, config)

    table = results["table"]
    print(f"Glosario de la interfaz: {len(table)} términos")
    for category, n in table["Categoría"].value_counts(sort=False).items():
        print(f"  {category:14s} {n}")
    ok = not results["missing"] and not results["causal"]
    print(f"  Términos de docs/especificacion.md §7: {'todos' if not results['missing'] else 'faltan ' + ', '.join(results['missing'])}")
    print(f"  Lenguaje causal: {'ninguno' if not results['causal'] else results['causal']}")
    print("Archivos escritos:")
    for path in written:
        print(f"  - {path}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
