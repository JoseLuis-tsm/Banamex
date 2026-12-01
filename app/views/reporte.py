"""Reporte ejecutivo: generarlo en la interfaz, verlo y descargarlo."""

import streamlit as st

from app.client import ApiError
from app.ui import get_client, page_header

SESSION_BATCH, TEST_BATCH = "El lote que cargué", "El lote de prueba del proyecto"
DEFAULT_TITLE = "Reporte ejecutivo del lote"

page_header("Reporte ejecutivo",
            "Una página para la gerencia con el crédito, el riesgo, los perfiles por revisar, la estrategia sugerida y "
            "la salud del modelo. Se genera al momento y se puede descargar o guardar como PDF.",
            ["Elige el lote", "Genera el reporte", "Descárgalo o imprímelo"])
client = get_client()
lote_id = st.session_state.get("lote_id")

with st.container(border=True):
    left, right = st.columns([3, 2], gap="large")
    source = left.radio("¿De qué lote?", [SESSION_BATCH, TEST_BATCH] if lote_id else [TEST_BATCH], horizontal=True)
    own = source == SESSION_BATCH
    if own:
        title = left.text_input("Título del reporte", DEFAULT_TITLE, max_chars=120)
    else:
        title = DEFAULT_TITLE
    if not lote_id:
        left.page_link("views/lote.py", label="Cargar mi propio lote", icon=":material/upload_file:")
    run = right.button("Generar reporte", type="primary", icon=":material/summarize:", use_container_width=True)

if run:
    # Primero se borra el anterior: si este falla, no queda a la vista el de otro lote.
    st.session_state["reporte"] = None
    with st.spinner("Generando el reporte…"):
        try:
            html = client.reporte(lote_id, title) if own else client.reporte()
            st.session_state["reporte"] = {"html": html, "fuente": source, "lote_id": lote_id if own else None}
        except ApiError as exc:
            st.error(str(exc), icon=":material/error:")

report = st.session_state.get("reporte")
if report:
    if report["lote_id"] and report["lote_id"] != lote_id:
        st.warning("Este reporte es de un lote anterior. Genéralo otra vez para ver el que tienes cargado.", icon=":material/update:")
    right.download_button("Descargar reporte (HTML)", report["html"], file_name="reporte_ejecutivo.html", mime="text/html",
                          icon=":material/download:", use_container_width=True, on_click="ignore",
                          help="Funciona sin internet. Para un PDF, ábrelo y usa «Imprimir o guardar como PDF».")
    st.components.v1.html(report["html"].decode("utf-8"), height=1000, scrolling=True)
elif not run:
    st.info("Todavía no hay un reporte. Elige el lote y presiona «Generar reporte».", icon=":material/summarize:")
