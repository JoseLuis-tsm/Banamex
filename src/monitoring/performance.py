"""Desempeño de los modelos publicados y de sus reservas, para la pestaña de métricas y el asistente.

Fuentes, de la más a la menos segura:
    - metadata.json de cada versión (va en git, así que siempre está): métricas de prueba del
      modelo publicado, por estrategia y por edad, niveles de riesgo y criterio de publicación;
      métricas de validación de las reservas.
    - reports/ (se genera con los scripts; puede faltar en una máquina nueva): comparación contra
      las líneas base, calibración por deciles, S4, reglas de consistencia y aditividad de SHAP.
      Si falta un archivo, su parte sale vacía y su motivo queda en "faltantes".

Solo lee cifras ya calculadas; no vuelve a medir nada.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.models import registry
from src.utils import get_path

MODELS_DIR = "02_modelos_prediccion"
STRATEGY_DIR = "03_estrategia_y_explicabilidad"
S1_METRICS = ["mae", "mape_pct", "r2", "sesgo_pct"]
S3_METRICS = ["auc", "ks", "gini", "log_loss", "brier", "obs_pred"]


def _read(path: Path, missing: List[str], what: str, script: str) -> Optional[pd.DataFrame]:
    """CSV de reports/ o None, anotando en `missing` qué falta y qué script lo genera."""
    if path.exists():
        return pd.read_csv(path, encoding="utf-8")
    missing.append(f"{what}: falta {path.name} (lo genera {script}).")
    return None


def _groups(by_group: Dict[str, Dict[str, Any]], keys: List[str], label: str) -> pd.DataFrame:
    """Métricas por grupo del metadata como tabla: una fila por grupo."""
    return pd.DataFrame([{label: g, **{k: v.get(k) for k in keys + ["peso"]}} for g, v in by_group.items()])


def _test_totals(comparison: Optional[pd.DataFrame], keys: List[str], drop: tuple = ()) -> pd.DataFrame:
    """Fila Total de prueba de cada modelo de una tabla de comparación (s1_ o s3_comparacion.csv)."""
    if comparison is None:
        return pd.DataFrame()
    rows = comparison[(comparison["conjunto"] == "prueba") & (comparison["desglose"] == "Total") & ~comparison["modelo"].isin(drop)]
    return rows[["modelo"] + keys].reset_index(drop=True)


def s1_performance(models_dir: Path, reports: Path, missing: List[str]) -> Dict[str, Any]:
    """S1 publicado: métricas de prueba, por estrategia y contra los demás modelos."""
    found = registry.current(models_dir, "s1")
    if found is None:
        missing.append("S1: no hay modelo publicado (models/s1/actual.json).")
        return {"disponible": False}
    meta = found[1]
    comparison = _read(reports / MODELS_DIR / "s1_comparacion.csv", missing, "Comparación de S1",
                       "scripts/02_modelos_prediccion/02_s1_xgboost.py")
    return {"disponible": True, "version": meta["version"], "tipo_modelo": meta.get("tipo_modelo"),
            "descripcion": meta.get("descripcion", ""), "prueba": {k: meta["metricas"]["prueba"].get(k) for k in S1_METRICS + ["peso", "filas"]},
            "por_estrategia": _groups(meta["metricas"].get("prueba_por_estrategia", {}), S1_METRICS, "estrategia"),
            "comparacion": _test_totals(comparison, S1_METRICS)}


def s3_performance(models_dir: Path, reports: Path, missing: List[str]) -> Dict[str, Any]:
    """S3 publicado: métricas de prueba, por grupo, niveles de riesgo, calibración y criterio."""
    found = registry.current(models_dir, "s3")
    if found is None:
        missing.append("S3: no hay modelo publicado (models/s3/actual.json).")
        return {"disponible": False}
    meta = found[1]
    m = meta["metricas"]
    if "prueba" not in m:  # una reserva activada: solo se midió en validación
        missing.append(f"S3: la versión publicada ({meta['version']}) es una reserva y solo tiene métricas de validación.")
    split = "prueba" if "prueba" in m else "validacion"
    comparison = _read(reports / MODELS_DIR / "s3_comparacion.csv", missing, "Comparación de S3",
                       "scripts/02_modelos_prediccion/05_s3_xgboost.py")
    deciles = _read(reports / MODELS_DIR / "s3_calibracion_deciles.csv", missing, "Calibración de S3 por deciles",
                    "scripts/02_modelos_prediccion/05_s3_xgboost.py")
    criterion = meta.get("criterio") or {}
    return {"disponible": True, "version": meta["version"], "tipo_modelo": meta.get("tipo_modelo"),
            "descripcion": meta.get("descripcion", ""), "conjunto": split, "datos_sha256": meta.get("datos_sha256"),
            "metricas": {k: m[split].get(k) for k in S3_METRICS + ["tasa_observada", "tasa_predicha", "peso", "filas"]},
            "por_estrategia": _groups(m.get(f"{split}_por_estrategia", {}), ["auc", "log_loss", "obs_pred"], "estrategia"),
            "por_edad": _groups(m.get(f"{split}_por_edad", {}), ["auc", "log_loss", "obs_pred"], "rango_edad"),
            "niveles": pd.DataFrame(m.get(f"{split}_por_nivel_riesgo", [])),
            "umbrales": meta.get("umbrales_riesgo", {}),
            "comparacion": _test_totals(comparison, S3_METRICS, drop=("XGBoost sin calibrar",)),
            "deciles": deciles[deciles["conjunto"] == "prueba"].reset_index(drop=True) if deciles is not None else pd.DataFrame(),
            "criterio": {"reglas": criterion.get("reglas"), "resultado": criterion.get("resultado", {}), "aprobado": criterion.get("aprobado")}}


def reserves(models_dir: Path) -> pd.DataFrame:
    """Reservas de S1 y S3 en su orden de uso, con sus métricas de validación y si su binario está."""
    rows = []
    for output, keys in (("s1", ["mae", "r2"]), ("s3", ["auc", "log_loss", "obs_pred"])):
        table = registry.list_versions(models_dir, output)
        # list_versions ya las da en su orden de uso: la posición dentro de la salida es su orden.
        for order, (_, r) in enumerate(table[table["papel"] == "reserva"].iterrows(), start=1):
            meta = registry.read_json(Path(models_dir) / output / r["version"] / "metadata.json")
            val = meta.get("metricas", {}).get("validacion", {})
            rows.append({"salida": output.upper(), "orden": order, "version": r["version"],
                         "modelo": r["nombre"] or r["tipo_modelo"], "binario": bool(r["binario"]),
                         **{f"validacion_{k}": val.get(k) for k in keys}})
    return pd.DataFrame(rows)


def checks(reports: Path, missing: List[str]) -> Dict[str, Any]:
    """S4, reglas de consistencia y aditividad de las explicaciones (lo que dice si el resto es confiable)."""
    out: Dict[str, Any] = {}
    agreement = _read(reports / STRATEGY_DIR / "s4_concordancia.csv", missing, "Concordancia de S4",
                      "scripts/03_estrategia_y_explicabilidad/04_s4_sugerencia_y_validacion.py")
    if agreement is not None and len(agreement):
        row = agreement.iloc[0]  # la primera fila es la que decide (fuera de muestra)
        out["s4"] = {"perfiles_concluyentes": int(row["perfiles_concluyentes"]), "coinciden": int(row["coinciden"]),
                     "concordancia": float(row["concordancia"]), "umbral": float(row["umbral"]), "cumple": bool(row["cumple"])}
    suggestion = _read(reports / STRATEGY_DIR / "s4_sugerencia.csv", missing, "Sugerencias de S4",
                       "scripts/03_estrategia_y_explicabilidad/04_s4_sugerencia_y_validacion.py")
    if suggestion is not None:
        out["s4_sugerencias"] = {str(k): int(v) for k, v in suggestion["sugerencia"].value_counts().items()}
    rules = _read(reports / STRATEGY_DIR / "consistencia_reglas.csv", missing, "Reglas de consistencia",
                  "scripts/03_estrategia_y_explicabilidad/05_reglas_consistencia.py")
    if rules is not None:
        rules = rules[rules["corrida"] == "producción"]  # la corrida de diagnóstico es solo de revisión
        out["consistencia"] = {"reglas": int(len(rules)), "cumplen": int(rules["cumple_100"].sum()),
                               "filas": int(rules["filas_revisadas"].max())}
    additivity = _read(reports / STRATEGY_DIR / "shap_aditividad.csv", missing, "Aditividad de las explicaciones",
                       "scripts/03_estrategia_y_explicabilidad/10_verificar_aditividad.py")
    if additivity is not None:
        out["aditividad"] = {"pruebas": int(len(additivity)), "pasan": int(additivity["pasa"].sum())}
    return out


def model_performance(config: Dict[str, Any]) -> Dict[str, Any]:
    """Todo el desempeño de los modelos: S1, S3, reservas, comprobaciones y lo que falte (con su motivo)."""
    models_dir, reports = get_path(config, "models_dir"), get_path(config, "reports_dir")
    missing: List[str] = []
    return {"s1": s1_performance(models_dir, reports, missing), "s3": s3_performance(models_dir, reports, missing),
            "reservas": reserves(models_dir), "comprobaciones": checks(reports, missing), "faltantes": missing}


# ===== Lectura en lenguaje llano =====
def s3_phrases(metrics: Dict[str, Any]) -> List[str]:
    """Qué significan AUC, KS y observado/predicho para alguien sin formación técnica."""
    out = []
    if metrics.get("auc") is not None:
        out.append(f"Orden: si se toma al azar una cuenta que cayó en Over30 y una que no, el modelo le da una tasa más alta "
                   f"a la que cayó en {metrics['auc'] * 100:.0f} de cada 100 casos (AUC {metrics['auc']:.3f}; 50 sería azar).")
    if metrics.get("ks") is not None:
        out.append(f"Separación: en su mejor punto de corte, el modelo separa {metrics['ks'] * 100:.0f} puntos porcentuales "
                   f"a las cuentas que cayeron de las que no (KS {metrics['ks']:.3f}).")
    if metrics.get("obs_pred") is not None:
        out.append(f"Calibración: por cada 100 cuentas en Over30 que el modelo esperaba, se observaron {metrics['obs_pred'] * 100:.0f} "
                   f"(observado/predicho {metrics['obs_pred']:.3f}; el rango aceptado es 0.95 a 1.05).")
    return out


def s1_phrases(metrics: Dict[str, Any]) -> List[str]:
    """Qué significan el error y el sesgo de S1 para alguien sin formación técnica."""
    out = []
    if metrics.get("mae") is not None:
        out.append(f"Error: en promedio, la línea estimada se aleja {metrics['mae']:,.0f} de la línea real de la cohorte.")
    if metrics.get("sesgo_pct") is not None:
        # sesgo_pct = Σ w·ŷ / Σ w·y − 1 (src/models/metrics.py): negativo = la estimación se queda corta.
        side = "por debajo" if metrics["sesgo_pct"] < 0 else "por encima"
        out.append(f"Sesgo: en conjunto, la estimación queda {abs(metrics['sesgo_pct']):.1f}% {side} de la línea real.")
    if metrics.get("r2") is not None:
        out.append(f"Ajuste: explica {metrics['r2'] * 100:.0f}% de las diferencias de línea entre cohortes (R² {metrics['r2']:.3f}).")
    return out
