"""Herramientas del agente sobre los modelos: cómo funciona cada uno y qué reglas pasó un perfil.

1. explain_model(modelo): cómo funciona S1, S2, S3, S4 o las reglas de consistencia.
   Fuentes: la base documental (data/knowledge/*.md), las fichas de los modelos (docs/fichas/),
   las decisiones de la Fase 3 (docs/consistencia_fase3.md) y el metadata.json de la versión
   publicada (métricas de prueba, umbrales, calibración). No calcula nada: junta lo documentado.

2. profile_rules(perfil): revisa para UN perfil las reglas de consistencia de cada modelo, con las
   mismas funciones que la herramienta usa al predecir (src/consistency/rules.py: apply_rules y
   check_rules, de Luis) y explica cada una con los valores de ese perfil: dominio de S1 y de S3,
   estrategia evaluable, tasa recortada a [0, 1], nivel según los umbrales, alerta, confianza por
   cuentas similares, S2 = cuentas × línea, estado y versiones; y si S4 puede comparar estrategias.

Los paquetes tienen la forma del contrato de evidencia (cifras, tablas, frases_base, fragmentos),
así la barrera numérica del agente los revisa igual que a C1–C8.
"""

import json
import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.data import profiles
from src.rag.chunking import split_fragments
from src.utils import PROJECT_ROOT, get_path

MAX_FRAGMENTOS = 6
MAX_CARACTERES = 900

# Documentos de cada modelo: (ruta, filtro de secciones por título o None para todas).
DOCUMENTOS = {
    "S1": [("data/knowledge/linea_promedio_s1.md", None), ("docs/fichas/ficha_s1.md", None)],
    "S2": [("data/knowledge/monto_total_s2.md", None)],
    "S3": [("data/knowledge/tasa_impago_s3.md", None), ("docs/fichas/ficha_s3.md", None)],
    "S4": [("data/knowledge/estrategia_sugerida_s4.md", None), ("docs/consistencia_fase3.md", r"^4\.")],
    "reglas": [("docs/consistencia_fase3.md", r"^[123]\.")],
}
NOMBRES = {"S1": "S1 (línea promedio esperada)", "S2": "S2 (monto total esperado)",
           "S3": "S3 (tasa de impago esperada)", "S4": "S4 (estrategia sugerida)",
           "reglas": "las reglas de consistencia"}
ALIAS = {"s1": "S1", "linea": "S1", "línea": "S1", "s2": "S2", "monto": "S2", "s3": "S3", "riesgo": "S3",
         "impago": "S3", "tasa": "S3", "s4": "S4", "estrategia": "S4", "estrategias": "S4", "reglas": "reglas",
         "consistencia": "reglas", "reglas de consistencia": "reglas"}


def _package(funcion: str, estado: str, parametros: Dict[str, Any], motivo: Optional[str] = None,
             **fields: Any) -> Dict[str, Any]:
    base = {"consulta_id": None, "estado": estado, "funcion": funcion, "parametros": parametros, "cifras": {},
            "tablas": [], "frases_base": [], "fragmentos": [], "versiones": {}, "motivo": motivo, "simulado": False}
    base.update(fields)
    return base


def _trim(text: str) -> str:
    if len(text) <= MAX_CARACTERES:
        return text
    cut = text[:MAX_CARACTERES]
    return cut[:cut.rfind(". ") + 1] if ". " in cut else cut


def _metadata(config: Dict[str, Any], salida: str) -> Optional[Dict[str, Any]]:
    """metadata.json de la versión publicada de s1 o s3 (None si no está en la máquina)."""
    models = get_path(config, "models_dir")
    try:
        actual = json.loads((models / salida / "actual.json").read_text(encoding="utf-8"))
        return json.loads((models / actual["ruta"] / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, KeyError, json.JSONDecodeError):
        return None


def normalize_model(modelo: Any) -> Optional[str]:
    text = str(modelo or "").strip().lower()
    return ALIAS.get(text) or ALIAS.get(text.replace("modelo ", "").strip())


# ===== 1. Cómo funciona un modelo =====
def explain_model(modelo: Any, config: Dict[str, Any]) -> Dict[str, Any]:
    key = normalize_model(modelo)
    funcion = "assistant.explain_model"
    if key is None:
        return _package(funcion, "sin_evidencia", {"modelo": modelo},
                        "Puedo explicar S1 (línea), S2 (monto total), S3 (tasa de impago), S4 (estrategia sugerida) "
                        "o las reglas de consistencia.")
    fragmentos: List[Dict[str, Any]] = []
    for ruta, filtro in DOCUMENTOS[key]:
        path = PROJECT_ROOT / ruta
        if not path.exists():
            continue
        for f in split_fragments(path.read_text(encoding="utf-8"), ruta):
            if filtro and not re.match(filtro, f["titulo"] or ""):
                continue
            if f["texto"]:
                fragmentos.append({"fuente": ruta, "titulo": f["titulo"], "texto": _trim(f["texto"])})
    fragmentos = fragmentos[:MAX_FRAGMENTOS]

    cifras: Dict[str, Any] = {}
    frases: List[str] = []
    versiones: Dict[str, str] = {}
    meta = _metadata(config, "s1" if key in ("S1", "S2") else "s3") if key != "reglas" else _metadata(config, "s3")
    if meta and key in ("S1", "S2", "S3", "reglas"):
        versiones["modelo_" + ("s1" if key in ("S1", "S2") else "s3")] = meta.get("version", "")
        if key in ("S1", "S3"):
            frases.append(f"Versión publicada {meta.get('version')}: {meta.get('descripcion', '')}")
            prueba = {k: v for k, v in (meta.get("metricas", {}).get("prueba") or {}).items()
                      if isinstance(v, (int, float)) and k not in ("peso", "filas")}
            cifras.update({f"prueba_{k}": round(float(v), 4) for k, v in prueba.items()})
        if key in ("S3", "reglas") and meta.get("umbrales_riesgo"):
            u = meta["umbrales_riesgo"]
            cifras.update({f"umbral_{p}": round(float(u[p]), 4) for p in ("p50", "p80", "p95") if p in u})
        if key == "S3" and meta.get("calibracion"):
            frases.append(f"Calibración {meta['calibracion'].get('metodo', '')}: {meta['calibracion'].get('formula', '')}.")
        if key == "S1" and meta.get("niveles_respaldo"):
            frases.append("Si la combinación producto × score no tiene historia, usa solo el producto y, si tampoco, "
                          "el promedio global.")
    if key == "reglas":
        cifras.update({"confianza_alta_desde": 1000, "confianza_media_desde": 200})
    if not fragmentos and not frases:
        return _package(funcion, "sin_evidencia", {"modelo": key}, f"No encontré la documentación de {NOMBRES[key]}.")
    return _package(funcion, "ok", {"modelo": key}, cifras=cifras, frases_base=frases, fragmentos=fragmentos,
                    versiones=versiones)


# ===== 2. Reglas de consistencia de un perfil =====
REGLAS_POR_MODELO = {
    "línea = S1 dentro del dominio": "S1",
    "S2 = cuentas planeadas × S1": "S2",
    "tasa en [0, 1]": "S3",
    "tasa = S3 recortada": "S3",
    "no evaluable en riesgo sin tasa": "S3",
    "fuera de dominio sin la salida del modelo": "S1 y S3",
    "nivel de riesgo según umbrales": "S3",
    "alerta si y solo si Crítico": "S3",
    "confianza según cuentas similares": "Confianza",
    "evaluable con tasa y línea": "General",
    "estado no evaluable lleva motivo": "General",
    "versiones presentes": "General",
}


def _pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def _money(v: float) -> str:
    return f"${v:,.2f}"


def profile_rules(perfil: Dict[str, Any], config: Dict[str, Any], cuentas: Optional[int] = None,
                  engine: Any = None) -> Dict[str, Any]:
    """Paquete con las reglas de consistencia aplicadas a un perfil, una por fila, con su explicación."""
    from src.consistency.rules import CONFIDENCE_HIGH, CONFIDENCE_MEDIUM, STATUS_OK, apply_rules, check_rules
    funcion = "assistant.profile_rules"
    params = {"perfil": perfil, **({"cuentas_planeadas": cuentas} if cuentas else {})}
    errors = profiles.validate_profile(perfil)
    if errors:
        return _package(funcion, "sin_evidencia", params, " ".join(errors))
    if engine is None:
        from src.serving.engine import get_engine, list_missing_inputs
        if config.get("evidence_mode") != "real" or list_missing_inputs(config):
            return _package(funcion, "sin_evidencia", params,
                            "Las reglas se revisan con los modelos publicados, que no están cargados en esta máquina.")
        engine = get_engine(config)
    from src.serving.engine import expand_months, representative_vintages, to_real
    from src.data import catalog as cat

    df = pd.DataFrame([{**{k: perfil[k] for k in profiles.PERFIL_CLAVES}, "vintage": None}])
    real = to_real(df)
    expanded = expand_months(real)
    dims = expanded[cat.COHORT_COLUMNS]
    line = engine._averaged(engine.s1.predict_line(dims), expanded["ORIGEN"], 1)
    rate = engine._averaged(engine.s3.predict_rate(dims), expanded["ORIGEN"], 1)
    ctx = engine.context
    planned = np.array([float(cuentas)]) if cuentas else None
    ruled = apply_rules(real.assign(VINTAGE=representative_vintages(real)), line, rate, ctx["thresholds"],
                        ctx["domain_s1"], ctx["domain_s3"], ctx["similar"], engine.versions(), planned_accounts=planned)
    checks = check_rules(ruled, rate, line, ctx["thresholds"]).set_index("regla")
    row = ruled.iloc[0]
    thr = ctx["thresholds"]
    familia = profiles.family_of(perfil["estrategia"])
    combo = f"{familia} / {perfil['segmento_estrategia']} / {perfil['producto']} / {perfil['canal']}"
    tasa, linea = row["tasa_impago"], row["linea_promedio"]
    raw = float(rate[0])

    cifras: Dict[str, Any] = {"umbral_p50": round(float(thr["p50"]), 4), "umbral_p80": round(float(thr["p80"]), 4),
                              "umbral_p95": round(float(thr["p95"]), 4), "cuentas_similares": int(row["cuentas_similares"]),
                              "confianza_alta_desde": CONFIDENCE_HIGH, "confianza_media_desde": CONFIDENCE_MEDIUM,
                              "nivel_riesgo": row["nivel_riesgo"], "confianza": row["confianza"], "estado": row["estado"],
                              "horizonte_meses": int(row["horizonte_mob"])}
    if pd.notna(linea):
        cifras["linea_s1"] = round(float(linea), 2)
    if pd.notna(tasa):
        cifras["tasa_s3"] = round(float(tasa), 4)
        cifras["tasa_s3_sin_recortar"] = round(raw, 4)
    if cuentas and pd.notna(row["monto_total"]):
        cifras["cuentas_planeadas"] = int(cuentas)
        cifras["monto_total_s2"] = round(float(row["monto_total"]), 2)

    in1 = row["estado"] != "fuera de dominio en línea"
    evaluable = perfil["estrategia"] not in profiles.ESTRATEGIAS_NO_EVALUABLES_RIESGO
    in3 = row["estado"] == STATUS_OK or (evaluable and row["estado"] != "fuera de dominio en riesgo" and in1)
    filas: List[List[Any]] = []

    def add(modelo: str, regla: str, aplica: bool, cumple: Any, detalle: str) -> None:
        filas.append([modelo, regla, "sí" if aplica else "no", cumple, detalle])

    def check(regla: str) -> Any:
        if regla not in checks.index or checks.loc[regla, "filas_revisadas"] == 0:
            return "no aplica"
        return "sí" if bool(checks.loc[regla, "cumple_100"]) else "no"

    add("S1", "Dominio de S1", True, "sí" if in1 else "no",
        f"La combinación {combo} {'sí' if in1 else 'no'} aparece en los datos de entrenamiento de S1"
        + (": se estima la línea." if in1 else ": no se estima la línea ni el monto."))
    add("S1", "Línea = salida de S1", in1, check("línea = S1 dentro del dominio"),
        f"Línea promedio esperada: {_money(linea)}." if pd.notna(linea) else "Sin línea (fuera del dominio de S1).")
    if cuentas:
        add("S2", "Monto = cuentas planeadas × línea", True, check("S2 = cuentas planeadas × S1"),
            f"{int(cuentas):,} cuentas × {_money(linea)} = {_money(row['monto_total'])}." if pd.notna(row["monto_total"])
            else "Sin monto: el perfil no tiene línea.")
    else:
        add("S2", "Monto = cuentas planeadas × línea", False, "no aplica",
            "No se indicaron cuentas planeadas, así que no se calcula el monto total.")
    add("S3", "Estrategia evaluable en riesgo", True, "sí" if evaluable else "no",
        f"{perfil['estrategia']} {'tiene' if evaluable else 'no tiene'} desempeño de riesgo a 6 meses"
        + ("." if evaluable else " (solo MOB 0 y 1): no recibe tasa."))
    add("S3", "Dominio de S3", evaluable, ("sí" if in3 else "no") if evaluable else "no aplica",
        f"La combinación {combo} {'sí' if in3 else 'no'} aparece en los datos de entrenamiento de S3." if evaluable
        else "No se revisa: la estrategia no es evaluable en riesgo.")
    if pd.notna(tasa):
        recortada = not np.isclose(raw, float(tasa))
        add("S3", "Tasa entre 0 y 1 (recortada)", True, check("tasa = S3 recortada"),
            f"La tasa estimada es {_pct(float(tasa))}" + (" (se recortó al rango de 0 a 1)." if recortada
                                                         else "; ya estaba entre 0 y 1, no se recortó."))
        add("S3", "Nivel de riesgo según umbrales", True, check("nivel de riesgo según umbrales"),
            f"Se compara con P50 {_pct(thr['p50'])}, P80 {_pct(thr['p80'])} y P95 {_pct(thr['p95'])}: "
            f"nivel {row['nivel_riesgo']}.")
        add("S3", "Alerta solo si es Crítico", True, check("alerta si y solo si Crítico"),
            "Tiene alerta de revisión: riesgo Crítico (la herramienta no aprueba ni rechaza)." if row["alerta"]
            else f"Sin alerta: el nivel es {row['nivel_riesgo']}, no Crítico.")
    else:
        add("S3", "Sin tasa cuando no se puede estimar", True, check("no evaluable en riesgo sin tasa")
            if not evaluable else check("fuera de dominio sin la salida del modelo"),
            "El perfil no recibe tasa ni nivel de riesgo, como pide la regla.")
    add("Confianza", "Confianza por cuentas similares", True, check("confianza según cuentas similares"),
        f"{int(row['cuentas_similares']):,} cuentas maduras en perfiles similares (misma familia, segmento, producto, "
        f"canal y edad; cualquier score). Alta desde {CONFIDENCE_HIGH:,}, Media desde {CONFIDENCE_MEDIUM}: "
        f"confianza {row['confianza']}.")
    add("General", "Estado y motivo", True, check("estado no evaluable lleva motivo") if row["estado"] != STATUS_OK
        else check("evaluable con tasa y línea"),
        f"Estado: {row['estado']}" + (f" ({row['motivo']})." if row["motivo"] else "."))
    add("General", "Versiones registradas", True, check("versiones presentes"),
        f"Modelos {row['modelo_s1']} y {row['modelo_s3']}, horizonte de {row['horizonte_mob']} meses.")

    # S4: solo compara estrategias en la ventana con asignación aleatoria y en el soporte común.
    s4 = engine.strategy(perfil) if hasattr(engine, "strategy") else None
    if s4 is None:
        add("S4", "Ventana aleatoria y soporte común", True, "no aplica",
            "El perfil (producto, canal y edad) no está en la ventana con asignación aleatoria: S4 no compara.")
    else:
        sug = s4.get("sugerencia")
        add("S4", "Ventana aleatoria y soporte común", True, "sí" if s4.get("estimable") is True else "no aplica",
            f"Resultado de S4: {sug} ({s4.get('motivo')}).")

    cumplen = sum(1 for f in filas if f[3] == "sí")
    revisadas = sum(1 for f in filas if f[3] in ("sí", "no"))
    cifras.update({"reglas_revisadas": revisadas, "reglas_que_cumple": cumplen})
    frases = [f"Para este perfil se revisaron {revisadas} reglas de consistencia de S1, S2, S3, la confianza y S4; "
              f"{cumplen} se cumplen (las demás no aplican o marcan un límite del perfil)."]
    frases += [f"{f[0]} · {f[1]}: {f[4]}" for f in filas]
    versiones = {k: str(row[k]) for k in ("modelo_s1", "modelo_s3", "datos_sha256", "horizonte_mob") if k in row}
    return _package(funcion, "ok", params, cifras=cifras, frases_base=frases, versiones=versiones,
                    tablas=[{"nombre": "reglas_del_perfil", "columnas": ["modelo", "regla", "aplica", "cumple", "detalle"],
                             "filas": filas}])
