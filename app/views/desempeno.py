"""Desempeño: qué tan buenos son los modelos y cuántos recursos usa la herramienta desplegada."""

import pandas as pd
import streamlit as st

from app.client import ApiError
from app.ui import get_client, page_header, plotly_figures

page_header("Desempeño",
            "¿Qué tan bien estiman los modelos? ¿Qué modelos de respaldo hay? ¿Cuánta memoria, CPU y GPU usa la "
            "herramienta y cuánto tarda en responder? Las métricas de los modelos son las del conjunto de prueba, "
            "que los modelos no vieron al entrenarse.")
client = get_client()

S3_NAMES = {"auc": "AUC", "ks": "KS", "gini": "Gini", "log_loss": "Log loss", "brier": "Brier", "obs_pred": "Observado/estimado"}
S1_NAMES = {"mae": "Error medio ($)", "mape_pct": "Error medio (%)", "r2": "R²", "sesgo_pct": "Sesgo (%)"}
CHECK_NAMES = {"log_loss_no_peor_que_glm": "Log loss no peor que el GLM", "auc_no_peor_que_glm": "AUC no peor que el GLM",
               "obs_pred_en_rango": "Observado/estimado entre 0.95 y 1.05", "tasa_crece_con_nivel": "La tasa crece con el nivel de riesgo",
               "monotonia_en_score": "Un mejor score nunca sube la tasa"}


def table(rows: list, names: dict, first: str, first_label: str, decimals: int = 3) -> None:
    """Tabla con nombres en español y decimales fijos."""
    if not rows:
        st.caption("Sin datos.")
        return
    df = pd.DataFrame(rows)
    keep = [first] + [c for c in names if c in df]
    config = {first: st.column_config.TextColumn(first_label)}
    config.update({c: st.column_config.NumberColumn(names[c], format=f"%.{decimals}f") for c in keep[1:]})
    st.dataframe(df[keep], hide_index=True, use_container_width=True, column_config=config)


t_modelos, t_sistema = st.tabs([":material/query_stats: Modelos", ":material/memory: Sistema y uso"])

# ===== Modelos =====
with t_modelos:
    try:
        perf = client.desempeno_modelos()
    except ApiError as exc:
        st.error(str(exc), icon=":material/cloud_off:")
        perf = None
    if perf:
        s3, s1 = perf["s3"], perf["s1"]
        if s3.get("disponible"):
            st.markdown(f"#### Tasa de impago (S3) · versión `{s3['version']}`")
            m = s3["metricas"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("AUC", f"{m['auc']:.3f}", help="Qué tan bien ordena: 0.5 es azar y 1 es perfecto.")
            c2.metric("KS", f"{m['ks']:.3f}", help="Separación en el mejor punto de corte entre cuentas que caen y que no.")
            c3.metric("Observado / estimado", f"{m['obs_pred']:.3f}", help="1 es perfecto; el rango aceptado es 0.95 a 1.05.")
            c4.metric("Tasa observada / estimada", f"{m['tasa_observada']:.1%} / {m['tasa_predicha']:.1%}",
                      help="Fracción de cuentas expuestas que llegó a Over30 a 6 meses, y la que estimó el modelo.")
            for phrase in perf["frases_s3"]:
                st.markdown(f"- {phrase}")
            crit = s3.get("criterio") or {}
            if crit.get("resultado"):
                with st.expander("Criterio de publicación " + ("✔ aprobado" if crit.get("aprobado") else "✘ no aprobado")):
                    for key, ok in crit["resultado"].items():
                        st.markdown(f"{'✔' if ok else '✘'} {CHECK_NAMES.get(key, key)}")
            plotly_figures(perf["figuras"], key="desempeno_s3")
            st.markdown("**Contra los modelos de referencia** (prueba)")
            table(s3["comparacion"], S3_NAMES, "modelo", "Modelo")
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Por estrategia**")
                table(s3["por_estrategia"], S3_NAMES, "estrategia", "Estrategia")
            with col_b:
                st.markdown("**Por rango de edad** (variable demográfica)")
                table(s3["por_edad"], S3_NAMES, "rango_edad", "Rango de edad")

        if s1.get("disponible"):
            st.markdown(f"#### Línea promedio (S1) · versión `{s1['version']}`")
            p = s1["prueba"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Error medio por cuenta", f"${p['mae']:,.0f}")
            c2.metric("R²", f"{p['r2']:.3f}", help="Qué parte de las diferencias de línea entre cohortes explica (1 = todas).")
            c3.metric("Sesgo", f"{p['sesgo_pct']:+.1f}%", help="Negativo: en conjunto estima por debajo de la línea real.")
            for phrase in perf["frases_s1"]:
                st.markdown(f"- {phrase}")
            st.markdown("**Contra los otros modelos probados** (prueba)")
            table(s1["comparacion"], S1_NAMES, "modelo", "Modelo", decimals=2)

        checks = perf.get("comprobaciones", {})
        st.markdown("#### Comprobaciones del resto del sistema")
        c1, c2, c3 = st.columns(3)
        if "s4" in checks:
            s4 = checks["s4"]
            c1.metric("Estrategia sugerida (S4)", f"{s4['concordancia']:.1%}",
                      f"{s4['coinciden']} de {s4['perfiles_concluyentes']} perfiles; mínimo {s4['umbral']:.0%}", delta_color="off",
                      delta_arrow="off", help="Qué tanto coinciden los dos métodos de comparación de estrategias.")
        if "consistencia" in checks:
            k = checks["consistencia"]
            c2.metric("Reglas de consistencia", f"{k['cumplen']} de {k['reglas']}", f"en {k['filas']:,} filas de prueba", delta_color="off",
                      delta_arrow="off")
        if "aditividad" in checks:
            a = checks["aditividad"]
            c3.metric("Explicaciones exactas", f"{a['pasan']} de {a['pruebas']}", "suman la predicción (±0.0001)", delta_color="off",
                      delta_arrow="off")

        st.markdown("#### Modelos de reserva")
        st.markdown("Respaldos ya entrenados que se pueden activar sin volver a entrenar, en su orden de uso. Sus métricas "
                    "son de **validación**. Cómo activarlos: `docs/modelos_reserva.md`.")
        if perf["reservas"]:
            res = pd.DataFrame(perf["reservas"])
            res["binario"] = res["binario"].map({True: "Sí", False: "Falta (créalo con su script de la Fase 2)"})
            metric_cols = {"S3": {"validacion_auc": ("AUC", "%.3f"), "validacion_log_loss": ("Log loss", "%.4f"),
                                  "validacion_obs_pred": ("Observado/estimado", "%.3f")},
                           "S1": {"validacion_mae": ("Error medio ($)", "%.0f"), "validacion_r2": ("R²", "%.3f")}}
            for output, cols in metric_cols.items():  # una tabla por salida: cada una tiene sus propias métricas
                part = res[res["salida"] == output]
                if part.empty:
                    continue
                st.markdown(f"**{output}**")
                st.dataframe(part[["orden", "version", "modelo", "binario"] + [c for c in cols if c in part]], hide_index=True,
                             use_container_width=True, column_config={
                                 "orden": "Orden", "version": "Versión", "modelo": "Modelo", "binario": "Archivo en esta máquina",
                                 **{c: st.column_config.NumberColumn(label, format=fmt) for c, (label, fmt) in cols.items()}})
        for reason in perf.get("faltantes", []):
            st.info(reason, icon=":material/info:")

# ===== Sistema y uso =====
with t_sistema:
    if st.button("Actualizar", icon=":material/refresh:"):
        st.rerun()
    try:
        sysinfo = client.desempeno_sistema()
    except ApiError as exc:
        st.error(str(exc), icon=":material/cloud_off:")
        sysinfo = None
    if sysinfo:
        machine = sysinfo["recursos"]["maquina"]
        st.markdown("#### La máquina, en este momento")
        c1, c2, c3 = st.columns(3)
        c1.metric("CPU", f"{machine['cpu_uso_pct']:.0f}%", f"{machine['cpu_nucleos_logicos']} núcleos", delta_color="off", delta_arrow="off")
        c2.metric("RAM en uso", f"{machine['ram_usada_gb']:.1f} de {machine['ram_total_gb']:.1f} GB", f"{machine['ram_uso_pct']:.0f}%",
                  delta_color="off", delta_arrow="off")
        c3.metric("Disco libre", f"{machine['disco_libre_gb']:.0f} GB", f"de {machine['disco_total_gb']:.0f} GB", delta_color="off",
                  delta_arrow="off")

        st.markdown("#### GPU")
        gpu = sysinfo["recursos"]["gpu"]
        if gpu["disponible"]:
            for g in gpu["gpus"]:
                c1, c2, c3 = st.columns(3)
                c1.metric(g["nombre"], f"{g['uso_pct']:.0f}% de uso" if g["uso_pct"] is not None else "uso sin dato")
                if g["memoria_total_mb"]:
                    c2.metric("Memoria de la GPU", f"{g['memoria_usada_mb']:,.0f} de {g['memoria_total_mb']:,.0f} MB")
                if g["temperatura_c"] is not None:
                    c3.metric("Temperatura", f"{g['temperatura_c']:.0f} °C")
        else:
            st.info(gpu["motivo"], icon=":material/info:")

        st.markdown("#### Procesos de la herramienta")
        procs = pd.DataFrame(sysinfo["recursos"]["procesos"])
        st.dataframe(procs, hide_index=True, use_container_width=True, column_config={
            "proceso": "Proceso", "instancias": "Corriendo",
            "ram_mb": st.column_config.NumberColumn("Memoria (MB)", format="%.0f"),
            "cpu_pct": st.column_config.NumberColumn("CPU (% de la máquina)", format="%.1f")})

        st.markdown("#### Modelo de lenguaje (Ollama)")
        llm = sysinfo["recursos"]["ollama"]
        if not llm["responde"]:
            st.warning(llm["motivo"] + " El asistente responde con plantillas mientras tanto.", icon=":material/smart_toy:")
        elif not llm["modelos"]:
            st.info(f"Ollama {llm['version']} responde, pero no tiene ningún modelo cargado en memoria ahora "
                    "(lo carga con la primera pregunta).", icon=":material/smart_toy:")
        else:
            st.caption(f"Ollama {llm['version']}. Si un modelo no está 100% en la GPU, parte corre en CPU y responde más lento.")
            st.dataframe(pd.DataFrame(llm["modelos"]), hide_index=True, use_container_width=True, column_config={
                "modelo": "Modelo", "memoria_gb": st.column_config.NumberColumn("Memoria (GB)", format="%.1f"),
                "en_gpu_gb": st.column_config.NumberColumn("En la GPU (GB)", format="%.1f"),
                "en_gpu_pct": st.column_config.NumberColumn("En la GPU (%)", format="%.0f")})

        st.markdown("#### Uso de la API")
        use = sysinfo["uso"]
        if not sysinfo["registrando"]:
            st.info("Esta API no está anotando su uso (solo lo hace la que se levanta con scripts/04_app_api/run_api.py).",
                    icon=":material/info:")
        if use["peticiones"]:
            c1, c2, c3 = st.columns(3)
            c1.metric("Peticiones registradas", f"{use['peticiones']:,}")
            c2.metric("Errores de la herramienta", f"{use['errores']:,}", help="Respuestas con código 500 o mayor.")
            c3.metric("Rechazos", f"{use['rechazos']:,}", help="Archivos o datos inválidos (códigos 400 a 499): no son fallas.")
            st.caption(f"Desde {use['desde'][:16].replace('T', ' ')} hasta {use['hasta'][:16].replace('T', ' ')} (UTC). "
                       f"Registro: {sysinfo['registro']}. No guarda el contenido de los lotes ni de las preguntas.")
            plotly_figures(sysinfo["figuras"], key="desempeno_uso")
        else:
            st.caption("Todavía no hay peticiones registradas.")
