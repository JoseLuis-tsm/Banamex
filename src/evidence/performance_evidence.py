"""Evidencia C8 (describe_performance): desempeño de los modelos o recursos de la herramienta.

Dos aspectos (parámetro `aspecto`):
    - "modelos": métricas de prueba de S3 y S1 publicados, comparación de S3 contra el GLM,
      concordancia de S4, reglas de consistencia y las reservas en su orden de uso
      (src/monitoring/performance.py: metadata.json de cada versión y reports/ si existe).
    - "sistema": CPU, RAM, disco y GPU de la máquina, modelos cargados en Ollama y tiempos de
      respuesta del registro de uso de la API (src/monitoring/system.py y usage.py).

Las frases se arman desde las cifras ya redondeadas del paquete, así cada número del texto
tiene respaldo exacto para la barrera numérica (src/assistant/guard.py): por eso dicen "64.6% de
los casos" (AUC × 100) y no "65 de cada 100", y no citan rutas de archivos con dígitos.
"""

from typing import Any, Dict, List

import pandas as pd

from src.evidence.packaging import build_package, plural, table
from src.utils import get_path

ASPECTOS = ("modelos", "sistema")
OBS_PRED_RANGE = (0.95, 1.05)  # rango aceptado de observado/estimado (docs/especificacion.md §5)


def _r(x: Any, digits: int = 3) -> Any:
    """Número redondeado (None si no hay valor)."""
    return None if x is None or pd.isna(x) else round(float(x), digits)


def _models_package(config: Dict[str, Any]) -> Dict[str, Any]:
    """Paquete del aspecto "modelos"."""
    from src.monitoring.performance import model_performance

    perf = model_performance(config)
    s1, s3 = perf["s1"], perf["s3"]
    params = {"aspecto": "modelos"}
    if not s3.get("disponible") and not s1.get("disponible"):
        return build_package("C8", "sin_evidencia", params, motivo="No hay modelos publicados (models/<salida>/actual.json).")

    cifras: Dict[str, Any] = {}
    frases: List[str] = []
    tablas = []
    versiones: Dict[str, Any] = {"horizonte_mob": int(config.get("horizon_mob", 6))}
    if s3.get("disponible"):
        m = s3["metricas"]
        versiones.update(modelo_s3=s3["version"], datos_sha256=s3.get("datos_sha256") or "no_indicado")
        cifras.update(auc_s3=_r(m["auc"]), ks_s3=_r(m["ks"]), observado_entre_estimado_s3=_r(m["obs_pred"]),
                      tasa_observada_s3=_r(m["tasa_observada"]), tasa_estimada_s3=_r(m["tasa_predicha"]),
                      auc_azar=0.5, rango_aceptado_min=OBS_PRED_RANGE[0], rango_aceptado_max=OBS_PRED_RANGE[1])
        split = "prueba" if s3["conjunto"] == "prueba" else "validación"
        frases.append(f"Modelo de riesgo (S3), medido en {split}: si se toman al azar una cuenta que llegó a Over30 y una que "
                      f"no, le da una tasa más alta a la que llegó en {cifras['auc_s3'] * 100:.1f}% de los casos "
                      f"(AUC {cifras['auc_s3']}; {cifras['auc_azar'] * 100:.0f}% sería azar).")
        frases.append(f"Su KS es {cifras['ks_s3']}: en su mejor punto de corte separa {cifras['ks_s3'] * 100:.1f} puntos "
                      "porcentuales a las cuentas que llegaron a Over30 de las que no.")
        inside = OBS_PRED_RANGE[0] <= cifras["observado_entre_estimado_s3"] <= OBS_PRED_RANGE[1]
        frases.append(f"La tasa observada fue {cifras['tasa_observada_s3'] * 100:.1f}% y la estimada {cifras['tasa_estimada_s3'] * 100:.1f}%: "
                      f"observado entre estimado de {cifras['observado_entre_estimado_s3']}, "
                      f"{'dentro' if inside else 'fuera'} del rango aceptado de {OBS_PRED_RANGE[0]} a {OBS_PRED_RANGE[1]}.")
        comp = s3.get("comparacion")
        if isinstance(comp, pd.DataFrame) and not comp.empty:
            tablas.append(table("s3_contra_referencias", ["modelo", "auc", "ks", "observado_entre_estimado"],
                                [[r["modelo"], _r(r["auc"]), _r(r["ks"]), _r(r["obs_pred"])] for _, r in comp.iterrows()]))
            glm = comp[comp["modelo"] == "GLM binomial"]
            if len(glm):
                cifras["auc_glm"] = _r(glm["auc"].iloc[0])
                frases.append(f"El modelo de referencia (GLM binomial) logra un AUC de {cifras['auc_glm']}.")
    if s1.get("disponible"):
        p = s1["prueba"]
        versiones["modelo_s1"] = s1["version"]
        cifras.update(error_medio_s1=round(float(p["mae"])), r2_s1=_r(p["r2"]), sesgo_pct_s1=_r(p["sesgo_pct"], 1))
        side = "por debajo" if cifras["sesgo_pct_s1"] < 0 else "por encima"
        frases.append(f"Modelo de línea (S1): en promedio, la línea estimada se aleja {cifras['error_medio_s1']:,} "
                      f"de la línea real de la cohorte; en conjunto queda {abs(cifras['sesgo_pct_s1'])}% {side}, y su R² es {cifras['r2_s1']}.")
    checks = perf["comprobaciones"]
    if "s4" in checks:
        cifras["concordancia_s4"] = _r(checks["s4"]["concordancia"])
        frases.append(f"En la estrategia sugerida (S4), los dos métodos de comparación coinciden en {cifras['concordancia_s4'] * 100:.1f}% "
                      "de los perfiles con diferencia clara.")
    reserves = perf["reservas"]
    if not reserves.empty:
        s3_res = reserves[reserves["salida"] == "S3"]
        cifras["reservas_s3"] = int(len(s3_res))
        tablas.append(table("modelos_de_reserva", ["salida", "orden", "modelo", "version"],
                            [[r["salida"], int(r["orden"]), r["modelo"], r["version"]] for _, r in reserves.iterrows()]))
        if len(s3_res):
            names = ", ".join(s3_res["modelo"])
            frases.append(f"Hay {cifras['reservas_s3']} {plural(cifras['reservas_s3'], 'modelo', 'modelos')} de reserva para el "
                          f"riesgo, en su orden de uso: {names}. Cómo activarlos: docs/modelos_reserva.md.")
    return build_package("C8", "ok", params, cifras, tablas, frases, versiones)


def _system_package(config: Dict[str, Any]) -> Dict[str, Any]:
    """Paquete del aspecto "sistema"."""
    from src.monitoring import usage
    from src.monitoring.system import system_snapshot

    snap = system_snapshot(config)
    machine, gpu, llm = snap["maquina"], snap["gpu"], snap["ollama"]
    cifras: Dict[str, Any] = {
        "cpu_uso_pct": _r(machine["cpu_uso_pct"], 0), "nucleos": int(machine["cpu_nucleos_logicos"] or 0),
        "ram_usada_gb": _r(machine["ram_usada_gb"], 1), "ram_total_gb": _r(machine["ram_total_gb"], 1),
        "disco_libre_gb": _r(machine["disco_libre_gb"], 0),
    }
    frases = [f"En este momento la computadora usa {cifras['cpu_uso_pct']:.0f}% de CPU ({cifras['nucleos']} núcleos) y "
              f"{cifras['ram_usada_gb']} de {cifras['ram_total_gb']} GB de memoria; quedan {cifras['disco_libre_gb']:.0f} GB libres en disco."]
    procs = [[p["proceso"], int(p["instancias"]), _r(p["ram_mb"], 0)] for p in snap["procesos"]]
    tablas = [table("procesos_de_la_herramienta", ["proceso", "corriendo", "memoria_mb"], procs)]
    if gpu["disponible"]:
        g = gpu["gpus"][0]
        cifras.update(gpu=g["nombre"], gpu_memoria_usada_mb=_r(g["memoria_usada_mb"], 0), gpu_memoria_total_mb=_r(g["memoria_total_mb"], 0))
        frases.append(f"La GPU ({g['nombre']}) usa {cifras['gpu_memoria_usada_mb']:,.0f} de {cifras['gpu_memoria_total_mb']:,.0f} MB de memoria.")
    else:
        frases.append(gpu["motivo"])
    if llm["responde"]:
        cifras["modelos_de_lenguaje_cargados"] = len(llm["modelos"])
        frases.append(f"Ollama responde y tiene {cifras['modelos_de_lenguaje_cargados']} "
                      f"{plural(cifras['modelos_de_lenguaje_cargados'], 'modelo cargado', 'modelos cargados')} en memoria.")
    else:
        frases.append("Ollama no responde, así que el asistente redacta con plantillas.")
    log_path = get_path(config, "usage_log") if "usage_log" in config.get("paths", {}) else None
    summary = usage.summarize(usage.read_log(log_path)) if log_path else {"peticiones": 0}
    if summary["peticiones"]:
        all_times = usage.read_log(log_path)["segundos"]
        cifras.update(peticiones=summary["peticiones"], errores=summary["errores"], percentil_alto=0.95,
                      tiempo_mediano_s=_r(all_times.median(), 2), tiempo_p95_s=_r(all_times.quantile(0.95), 2))
        frases.append(f"La API ha atendido {cifras['peticiones']:,} {plural(cifras['peticiones'], 'petición', 'peticiones')} con "
                      f"{cifras['errores']} {plural(cifras['errores'], 'error', 'errores')}; la mitad tardó menos de "
                      f"{cifras['tiempo_mediano_s']} segundos y el {cifras['percentil_alto'] * 100:.0f}%, menos de {cifras['tiempo_p95_s']}.")
    else:
        frases.append("Todavía no hay peticiones registradas en el registro de uso de la API.")
    return build_package("C8", "ok", {"aspecto": "sistema"}, cifras, tablas, frases, {})


def describe_performance(aspecto: str, config: Dict[str, Any]) -> Dict[str, Any]:
    """C8: desempeño de los modelos (aspecto "modelos") o recursos de la herramienta ("sistema").

    Devuelve:
        Paquete C8 (ok); sin_evidencia si no hay modelos publicados; no_evaluable si el aspecto
        no es uno de ASPECTOS.
    """
    if aspecto not in ASPECTOS:
        return build_package("C8", "no_evaluable", {"aspecto": aspecto},
                             motivo=f"El aspecto {aspecto!r} no existe; usa {' o '.join(ASPECTOS)}.")
    return _models_package(config) if aspecto == "modelos" else _system_package(config)
