"""05 — Exportaciones a CSV para análisis rápido y supervisión.

Objetivo:
    Probar las exportaciones de src/export/tables.py con el lote de prueba de la Fase 3:
    - resultados del lote: por perfil, línea, monto, tasa, nivel de riesgo, confianza, estado,
      motivo, estrategia sugerida (S4), versiones y una frase de lectura;
    - resumen de supervisión: perfiles y porcentaje por nivel de riesgo, confianza, estado y
      alerta, para el total y por cada dimensión pedida;
    - explicaciones: factores de S1 y S3 por perfil con sus frases, y la comparación de S4
      con su intervalo y su frase.
    Después lee de vuelta cada CSV y comprueba que sus cifras coinciden con las de origen.

Entradas:
    - reports/03_estrategia_y_explicabilidad/consistencia_prueba.csv (lote evaluado).
    - reports/03_estrategia_y_explicabilidad/s4_sugerencia.csv (decisión de S4).
    - models/s1/ y models/s3/ (modelos publicados, para las explicaciones).

Salidas (reports/04b_interpretabilidad/exportaciones/, UTF-8):
    - resultados_lote.csv
    - resumen_supervision.csv
    - explicaciones_perfiles.csv
    - explicaciones_s4.csv

Cómo correrlo (desde la raíz del repo):
    python scripts/04b_interpretabilidad/05_exportar_csv.py
    python scripts/04b_interpretabilidad/05_exportar_csv.py --por PRODUCT CHANNEL

Listo cuando:
    Las cuatro exportaciones salen del lote de prueba y todas las comprobaciones contra el
    origen pasan (si no, sale con código 1).
"""

# Encabezado estándar: agrega la raíz del repo a sys.path para poder importar src.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data import catalog as cat  # noqa: E402
from src.explain.profile import explain_profiles, line_references  # noqa: E402
from src.explain.shap_values import NOTE, VARIABLE_LABELS  # noqa: E402
from src.export.files import read_batch_results, write_csv_for_people  # noqa: E402
from src.export.tables import (  # noqa: E402
    BREAKDOWNS, RESULT_COLUMNS, S4_COLUMNS, explanations_table, results_table, s4_table, supervision_summary,
)
from src.models.predict import load_s1, load_s3  # noqa: E402
from src.utils import get_path, load_config, set_seed  # noqa: E402

FILES = {"results": "resultados_lote.csv", "summary": "resumen_supervision.csv",
         "explanations": "explicaciones_perfiles.csv", "s4": "explicaciones_s4.csv"}


# ===== 1. Argumentos =====
def parse_args() -> argparse.Namespace:
    """Lee los argumentos de la línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Exporta a CSV los resultados del lote de prueba, el resumen de supervisión y las explicaciones "
                    "(S1, S3 y S4), y comprueba que sus cifras coinciden con las de origen."
    )
    parser.add_argument("--por", nargs="*", choices=BREAKDOWNS, default=BREAKDOWNS,
                        help="Dimensiones del desglose del resumen (por omisión, todas). Sin valores: solo el total.")
    parser.add_argument("--sin-graficas", action="store_true", help="Este paso no genera gráficas; se acepta por uniformidad.")
    return parser.parse_args()


# ===== 2. Cálculo =====
def compute(config: dict, breakdowns: list) -> dict:
    """Arma las cuatro tablas para personas a partir del lote, la decisión de S4 y los modelos."""
    reports = get_path(config, "reports_dir") / "03_estrategia_y_explicabilidad"
    batch = read_batch_results(reports / "consistencia_prueba.csv")
    decision = pd.read_csv(reports / "s4_sugerencia.csv", encoding="utf-8")
    models = get_path(config, "models_dir")
    s1, s3 = load_s1(models), load_s3(models)

    # Qué hace: factores de S1 y S3 de cada perfil que tiene línea o tasa (src/explain/profile.py).
    # Por qué: las explicaciones salen de los modelos publicados, igual que en la ficha.
    profiles = batch[cat.COHORT_COLUMNS]
    factors = explain_profiles(profiles, s1.model, s3.booster, batch["linea_promedio"].notna(), batch["tasa_impago"].notna())
    summary = pd.concat([supervision_summary(batch)] + [supervision_summary(batch, by) for by in breakdowns], ignore_index=True)
    return {"batch": batch, "decision": decision, "factors": factors,
            "line_global": float(line_references(s1.model, profiles.head(1))["linea_global"].iloc[0]),
            "tables": {"results": results_table(batch, decision), "summary": summary,
                       "explanations": explanations_table(factors, NOTE), "s4": s4_table(decision)}}


# ===== 3. Guardado =====
def save_results(results: dict, config: dict) -> list:
    """Guarda las cuatro tablas en reports/04b_interpretabilidad/exportaciones/ (UTF-8)."""
    out = get_path(config, "reports_dir") / "04b_interpretabilidad" / "exportaciones"
    return [write_csv_for_people(results["tables"][k], out / name) for k, name in FILES.items()]


# ===== 4. Comprobación contra el origen =====
def _same(a: pd.Series, b: pd.Series) -> bool:
    """Igualdad columna a columna: números con tolerancia relativa 1e-12, textos exactos, vacíos con vacíos."""
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        return bool(np.allclose(a.to_numpy(float), b.to_numpy(float), rtol=1e-12, atol=0, equal_nan=True))
    return bool((a.fillna("").astype(str) == b.fillna("").astype(str)).all())


def verify(results: dict, written: list) -> dict:
    """Lee de vuelta cada CSV y compara sus cifras con las de origen. Devuelve {comprobación: pasa}."""
    back = {k: pd.read_csv(p, encoding="utf-8", keep_default_na=False, na_values=[""]) for k, p in zip(FILES, written)}
    batch, decision, factors = results["batch"], results["decision"], results["factors"]
    checks = {}
    r = back["results"]
    checks["resultados: una fila por perfil del lote"] = len(r) == len(batch)
    checks["resultados: cifras y textos iguales al lote"] = all(
        _same(r[name], batch[col]) for col, name in RESULT_COLUMNS.items() if col in batch)
    s = back["summary"]
    groups = s.groupby(["Dimensión", "Grupo", "Indicador"])["Perfiles"].sum()
    checks["resumen: cada indicador suma el lote (total y desgloses)"] = bool(
        groups.groupby(level=[0, 2]).sum().eq(len(batch)).all())
    total_risk = s[(s["Dimensión"] == "Total") & (s["Indicador"] == "Nivel de riesgo")].set_index("Categoría")["Perfiles"]
    checks["resumen: conteo por nivel igual al del lote"] = all(
        total_risk[level] == int((batch["nivel_riesgo"] == level).sum()) for level in ["Bajo", "Medio", "Alto", "Crítico"])
    e = back["explanations"]
    checks["explicaciones: una fila por factor"] = len(e) == len(factors)
    checks["explicaciones: contribuciones iguales a las calculadas"] = _same(e["Contribución"], factors["contribucion"])
    # La línea es exactamente global × factor del producto × factor del score. Los factores
    # menores a 0.05% no se listan, así que se compara con tolerancia relativa de 0.2%.
    s1 = factors[factors["salida"] == "S1"].groupby("fila")["contribucion"].sum()
    rebuilt = results["line_global"] * np.exp(s1.reindex(batch.index[batch["linea_promedio"].notna()], fill_value=0.0))
    checks["explicaciones: global × factores de S1 = línea del lote"] = bool(
        np.allclose(rebuilt, batch.loc[rebuilt.index, "linea_promedio"], rtol=2e-3))
    d = back["s4"]
    checks["S4: cifras iguales a la decisión"] = len(d) == len(decision) and all(
        _same(d[name], decision[col]) for col, name in S4_COLUMNS.items() if col in decision)
    return checks


# ===== 5. Programa principal =====
def main() -> int:
    """Corre el paso completo. Devuelve 1 si alguna comprobación contra el origen falla."""
    args = parse_args()
    config = load_config()
    set_seed(config["seed"])
    results = compute(config, args.por)
    written = save_results(results, config)
    checks = verify(results, written)

    t = results["tables"]
    print(f"Exportaciones del lote de prueba ({len(results['batch']):,} perfiles):")
    print(f"  Resultados: {len(t['results']):,} filas · {len(t['results'].columns)} columnas")
    print(f"  Resumen de supervisión: {len(t['summary']):,} filas (total" + (f" y por {', '.join(VARIABLE_LABELS[b].lower() for b in args.por)})" if args.por else ")"))
    by_output = t["explanations"]["Salida"].value_counts()
    print(f"  Explicaciones: {len(t['explanations']):,} factores (" + " · ".join(f"{k} {v:,}" for k, v in by_output.items()) + ")")
    print(f"  Comparación S4: {len(t['s4'])} perfiles")
    print("Comprobaciones contra el origen:")
    for name, ok in checks.items():
        print(f"  [{'ok' if ok else 'FALLA'}] {name}")
    print("Archivos escritos:")
    for path in written:
        print(f"  - {path}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
