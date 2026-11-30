"""Monitoreo y contexto (Fase 4C): salud del modelo, lectura temprana, rangos y reporte ejecutivo."""

import streamlit as st

from app.client import ApiError
from app.ui import get_client, page_header, plotly_figures

page_header("Monitoreo y contexto",
            "¿Sigue funcionando bien el modelo de riesgo con las vintages nuevas? ¿Cómo van las que todavía no "
            "cumplen 6 meses? ¿Qué tan seguras son las estimaciones? Todo se calcula con las salidas de la Fase 4C.")
client = get_client()


@st.cache_data(ttl=600, show_spinner=False)
def load(_client):
    return _client.monitoreo(), _client.contexto(), _client.reporte()


try:
    with st.spinner("Cargando el monitoreo…"):
        mon, ctx, report = load(client)
except ApiError as exc:
    st.error(str(exc), icon=":material/cloud_off:")
    st.stop()
if not mon.get("disponible"):
    st.info(mon["motivo"], icon=":material/info:")
    st.stop()

health = mon.get("salud_modelo") or {}
if health.get("reentrenar"):
    st.error(health["motivo"], icon=":material/monitor_heart:")
elif health.get("disponible"):
    st.success("El monitoreo no marca el modelo de riesgo para reentrenar.", icon=":material/verified:")

t_salud, t_temprana, t_rangos, t_contexto = st.tabs(
    [":material/monitor_heart: Salud del modelo", ":material/schedule: Lectura temprana",
     ":material/straighten: Rangos de incertidumbre", ":material/timeline: Contexto"])
with t_salud:
    st.markdown("Para cada vintage posterior al entrenamiento: si la tasa observada coincide con la estimada "
                "(calibración), si cambió la mezcla de clientes y cuántos perfiles son raros para el modelo.")
    if mon.get("salud"):
        plotly_figures(mon["salud"], key="salud")
    else:
        st.warning("La revisión de salud del modelo todavía no está disponible en esta computadora. Las demás "
                   "pestañas sí funcionan.", icon=":material/hourglass_empty:")
        with st.expander("Detalle técnico"):
            st.caption(mon.get("salud_motivo", "Sin datos de salud del modelo."))
with t_temprana:
    st.markdown("Las vintages que todavía no llegan a 6 meses: cuánto atraso llevan contra lo que llevaban a la misma "
                "edad los perfiles parecidos del pasado.")
    if mon.get("lectura_temprana"):
        plotly_figures(mon["lectura_temprana"], key="temprana")
    else:
        st.info("Sin lectura temprana: la genera scripts/04c_monitoreo_y_planeacion/03_lectura_temprana.py.",
                icon=":material/info:")
with t_rangos:
    st.markdown("Cuánto podría cambiar cada estimación si el modelo se hubiera entrenado con otra muestra de vintages "
                "(percentiles 5 y 95). No es el rango de la tasa que se observará.")
    if mon.get("rangos"):
        plotly_figures(mon["rangos"], key="rangos")
    else:
        st.info("Sin rangos: los genera scripts/04c_monitoreo_y_planeacion/04_rangos_incertidumbre.py.",
                icon=":material/info:")
with t_contexto:
    st.markdown("Qué significa «a 6 meses» (cómo crece el atraso acumulado mes a mes) y el panorama de la comparación "
                "de estrategias en todos los perfiles.")
    if ctx.get("disponible"):
        plotly_figures(ctx["figuras"], key="contexto")

st.markdown("#### Reporte ejecutivo")
if report:
    st.download_button("Descargar reporte ejecutivo (HTML)", report, file_name="reporte_ejecutivo.html",
                       mime="text/html", icon=":material/download:")
else:
    st.caption("El reporte ejecutivo se genera con scripts/04c_monitoreo_y_planeacion/05_reporte_ejecutivo.py "
               "cuando está la salud del modelo.")
