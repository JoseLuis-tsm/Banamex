"""09 — Ver y activar modelos: la versión publicada, las reservas y las de registro.

Objetivo:
    Mostrar qué versiones de S1 y S3 hay guardadas y cuál está publicada, y cambiar la
    publicada (por ejemplo, activar una reserva cuando el monitoreo marca "Reentrenar o activar
    reserva", o volver al modelo original). Evita editar models/<salida>/actual.json a mano.

Entradas:
    - models/<salida>/*/metadata.json y models/<salida>/actual.json.

Salidas:
    - Sin argumentos: solo imprime la tabla de versiones (no cambia nada).
    - Con --salida y --version: reescribe models/<salida>/actual.json.

Cómo correrlo (desde la raíz del repo):
    python scripts/02_modelos_prediccion/09_activar_modelo.py
    python scripts/02_modelos_prediccion/09_activar_modelo.py --salida s3 --version s3-20084df2ad
    python scripts/02_modelos_prediccion/09_activar_modelo.py --salida s3 --version s3-e212982330   # volver al original

Listo cuando:
    actual.json apunta a la versión pedida, su binario está en la máquina y el script dice qué
    hay que volver a correr.
"""

# Encabezado estándar: agrega la raíz del repo a sys.path para poder importar src.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402

import pandas as pd  # noqa: E402

from src.models import registry  # noqa: E402
from src.utils import get_path, load_config  # noqa: E402

OUTPUTS = ("s1", "s3")
# Script de la Fase 2 que crea el binario de cada tipo de modelo (los binarios no van a git).
SOURCE_SCRIPT = {
    ("s1", "base_simple"): "01_s1_linea_base.py", ("s1", "glm"): "01_s1_linea_base.py", ("s1", "xgboost"): "02_s1_xgboost.py",
    ("s3", "glm"): "04_s3_linea_base.py", ("s3", "scorecard"): "07_s3_scorecard.py",
}
ROLE_LABELS = {"publicado": "PUBLICADO", "reserva": "reserva", "registro": "registro (no se usa)"}


# ===== 1. Argumentos =====
def parse_args() -> argparse.Namespace:
    """Lee los argumentos de la línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Muestra las versiones de S1 y S3 y, con --salida y --version, cambia la publicada "
                    "(activar una reserva o volver al modelo original).")
    parser.add_argument("--salida", choices=OUTPUTS, help="Salida cuyo modelo publicado se cambia.")
    parser.add_argument("--version", help="Versión que pasa a ser la publicada (por ejemplo s3-20084df2ad).")
    parser.add_argument("--sin-graficas", action="store_true", help="Este paso no genera gráficas; se acepta por uniformidad.")
    args = parser.parse_args()
    if (args.salida is None) != (args.version is None):
        parser.error("--salida y --version van juntos.")
    return args


# ===== 2. Cálculo =====
def source_script(output: str, version_row: pd.Series) -> str:
    """Script de la Fase 2 que vuelve a crear el binario de una versión."""
    if output == "s3" and version_row["tipo_modelo"] == "xgboost":
        return "06_s3_xgboost_aditivo.py" if version_row["papel"] == "reserva" else "05_s3_xgboost.py"
    return SOURCE_SCRIPT.get((output, version_row["tipo_modelo"]), "su script de la Fase 2")


def activation_problem(table: pd.DataFrame, output: str, version: str) -> str:
    """Motivo por el que no se puede activar la versión, o "" si se puede."""
    if not version.startswith(output + "-"):
        return f"La versión {version} no es de {output.upper()}."
    match = table[table["version"] == version]
    if match.empty:
        return f"No existe la versión {version}. Las guardadas son: {', '.join(table['version'])}."
    row = match.iloc[0]
    if not row["binario"]:
        return (f"Falta el archivo del modelo de {version} (los binarios no van a git). "
                f"Créalo con scripts/02_modelos_prediccion/{source_script(output, row)}.")
    return ""


def next_steps(output: str, kind: str) -> list:
    """Qué hay que hacer después de cambiar el modelo publicado."""
    steps = ["Vuelve a correr la Fase 3 (python scripts/run_fase.py 3): S4, reglas, umbrales y explicaciones dependen del modelo.",
             "Vuelve a correr la Fase 4C (python scripts/run_fase.py 4c): el monitoreo mide el modelo publicado.",
             "Reinicia la API (scripts/04_app_api/run_api.py): carga los modelos una sola vez al arrancar."]
    if output == "s3" and kind != "xgboost":
        steps.append("Este modelo no tiene explicación SHAP: los pasos 06, 08 y 10 de la Fase 3, la ficha y las "
                     "explicaciones de la interfaz y la pregunta C1 del asistente no estarán disponibles. "
                     "Se explica con su tabla de puntos o sus coeficientes (docs/fichas/ficha_s3.md).")
    return steps


# ===== 3. Impresión =====
def print_versions(models_dir: Path) -> None:
    """Tabla de versiones de cada salida."""
    for output in OUTPUTS:
        table = registry.list_versions(models_dir, output)
        print(f"{output.upper()}:")
        if table.empty:
            print("  (sin versiones guardadas)")
        for _, row in table.iterrows():
            name = f" — {row['nombre']}" if row["nombre"] else ""
            missing = "" if row["binario"] else f"  [falta el binario: {source_script(output, row)}]"
            print(f"  {row['version']}  {ROLE_LABELS[row['papel']]:22s} {row['tipo_modelo']}{name}{missing}")
    print("Las reservas aparecen en su orden de uso. Para activar una:")
    print("  python scripts/02_modelos_prediccion/09_activar_modelo.py --salida s3 --version <versión>")


# ===== 4. Programa principal =====
def main() -> int:
    """Corre el paso completo. Devuelve 0 si todo salió bien."""
    args = parse_args()
    models_dir = get_path(load_config(), "models_dir")
    if args.salida is None:
        print_versions(models_dir)
        return 0

    table = registry.list_versions(models_dir, args.salida)
    if (table["version"].eq(args.version) & table["papel"].eq("publicado")).any():
        print(f"{args.version} ya es la versión publicada de {args.salida.upper()}; no se cambió nada.")
        return 0
    problem = activation_problem(table, args.salida, args.version)
    if problem:
        print(f"ERROR: {problem}")
        return 1
    before = table.loc[table["papel"] == "publicado", "version"]
    path = registry.publish(models_dir, args.salida, args.version)
    kind = table.loc[table["version"] == args.version, "tipo_modelo"].iloc[0]
    print(f"{args.salida.upper()} publicado: {before.iloc[0] if len(before) else '(ninguno)'} → {args.version} ({kind}).")
    print(f"Archivo escrito: {path}")
    print("Qué sigue:")
    for step in next_steps(args.salida, kind):
        print(f"  - {step}")
    if len(before):
        print(f"Para volver al anterior: --salida {args.salida} --version {before.iloc[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
