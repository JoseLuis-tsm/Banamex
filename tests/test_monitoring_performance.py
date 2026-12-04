"""Pruebas de la pestaña de desempeño: métricas de los modelos, recursos de la máquina y registro de uso."""

import copy
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from src.monitoring import usage
from src.monitoring.performance import model_performance, s1_phrases, s3_phrases
from src.monitoring.system import classify_process, ollama_status, parse_nvidia_smi
from src.utils import load_config


# ===== Desempeño de los modelos =====
def test_desempeno_lee_el_metadata_aunque_falten_los_reportes(tmp_path):
    config = copy.deepcopy(load_config())
    config["paths"]["reports_dir"] = str(tmp_path)  # máquina nueva: sin reports/
    perf = model_performance(config)
    s3 = perf["s3"]
    assert s3["disponible"] and s3["conjunto"] == "prueba" and 0.5 < s3["metricas"]["auc"] < 1
    assert set(s3["por_edad"]["rango_edad"]) == {"01| Young < 25", "02| Young 25-30", "03| Mature >30"}
    assert list(s3["niveles"]["nivel"]) == ["Bajo", "Medio", "Alto", "Crítico"]
    assert perf["s1"]["disponible"] and s3["comparacion"].empty and s3["deciles"].empty
    assert any("s3_comparacion.csv" in m for m in perf["faltantes"]) and perf["comprobaciones"] == {}
    reserves = perf["reservas"]
    assert list(reserves.loc[reserves["salida"] == "S3", "modelo"]) == ["XGBoost aditivo", "Scorecard", "GLM"]
    assert list(reserves.loc[reserves["salida"] == "S3", "orden"]) == [1, 2, 3]


def test_frases_en_lenguaje_llano():
    s3 = s3_phrases({"auc": 0.646, "ks": 0.212, "obs_pred": 1.012})
    assert "65 de cada 100" in s3[0] and "21 puntos" in s3[1] and "se observaron 101" in s3[2]
    s1 = s1_phrases({"mae": 15443.1, "sesgo_pct": -0.9, "r2": 0.758})
    assert "15,443" in s1[0] and "por debajo" in s1[1] and "76%" in s1[2]
    assert "por encima" in s1_phrases({"sesgo_pct": 2.0})[0] and s3_phrases({}) == []


# ===== Recursos de la máquina =====
def test_nvidia_smi_se_lee_y_tolera_datos_faltantes():
    gpus = parse_nvidia_smi("NVIDIA GeForce GTX 1650 Ti, 3, 51, 4096, 41\nTesla T4, [N/A], 10, 15360, [N/A]\nbasura\n")
    assert gpus[0] == {"nombre": "NVIDIA GeForce GTX 1650 Ti", "uso_pct": 3.0, "memoria_usada_mb": 51.0,
                       "memoria_total_mb": 4096.0, "temperatura_c": 41.0}
    assert gpus[1]["uso_pct"] is None and gpus[1]["temperatura_c"] is None and len(gpus) == 2


def test_procesos_de_la_herramienta_por_nombre_de_archivo():
    assert classify_process([r"C:\venv\python.exe", "scripts/04_app_api/run_api.py"]) == "API (FastAPI)"
    assert classify_process(["python", "-m", "streamlit", "run", r"C:\repo\app\streamlit_app.py"]) == "Interfaz (Streamlit)"
    assert classify_process(["/usr/local/bin/ollama", "serve"]) == "Modelo de lenguaje (Ollama)"
    # Un comando que solo menciona el script en un texto no es la API.
    assert classify_process(["python", "-c", "print('run_api.py')"]) is None and classify_process([]) is None


def test_ollama_apagado_da_motivo_en_vez_de_error():
    status = ollama_status("http://127.0.0.1:9", timeout=0.2)  # puerto 9: nadie escucha
    assert status["responde"] is False and "no responde" in status["motivo"] and status["modelos"] == []


# ===== Registro de uso =====
def test_registro_resume_por_servicio_y_por_hora(tmp_path):
    log = tmp_path / "logs" / "uso.csv"
    start = datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc)
    for i, (service, status, secs) in enumerate([("/predecir", 200, 1.0), ("/predecir", 200, 3.0), ("/predecir", 500, 2.0),
                                                 ("/validar", 422, 0.1), ("/chat", 200, 5.0)]):
        usage.record(log, service, "POST", status, secs, 0.1, 300 + i, now=start + timedelta(minutes=40 * i))
    table = usage.read_log(log)
    assert list(table.columns) == usage.COLUMNS and len(table) == 5
    s = usage.summarize(table)
    assert (s["peticiones"], s["errores"], s["rechazos"]) == (5, 1, 1)
    pred = s["por_servicio"].set_index("servicio").loc["/predecir"]
    assert pred["peticiones"] == 3 and pred["errores"] == 1 and pred["mediana_s"] == 2.0
    assert list(s["por_hora"]["peticiones"]) == [2, 1, 2] and s["por_hora"]["ram_max_mb"].iloc[-1] == 304


def test_registro_rota_al_pasar_del_limite_y_no_existe_vacio(tmp_path):
    log = tmp_path / "uso.csv"
    assert usage.read_log(log).empty and usage.summarize(usage.read_log(log))["peticiones"] == 0
    for _ in range(3):
        usage.record(log, "/estado", "GET", 200, 0.01, 0.0, 100.0, max_mb=0.0001)  # ~100 bytes: rota en cada fila
    assert usage.previous_file(log).exists() and len(usage.read_log(log)) == 1


# ===== Servicios de la API =====
@pytest.fixture()
def api(tmp_path):
    from fastapi.testclient import TestClient

    from api.main import create_app
    config = copy.deepcopy(load_config())
    config["paths"]["usage_log"] = str(tmp_path / "uso.csv")
    return TestClient(create_app(config=config, record_usage=True)), tmp_path / "uso.csv"


def test_servicios_de_desempeno_y_registro_sin_contenido(api):
    client, log = api
    models = client.get("/desempeno/modelos").json()
    assert models["s3"]["disponible"] and models["frases_s3"] and len(models["figuras"]) == 2
    assert {r["salida"] for r in models["reservas"]} == {"S1", "S3"}
    client.get("/lote/lote-secreto-123/reporte")
    system = client.get("/desempeno/sistema").json()
    assert system["registrando"] and system["recursos"]["maquina"]["ram_total_gb"] > 0
    assert len(system["recursos"]["procesos"]) == 3 and system["uso"]["peticiones"] >= 2
    text = log.read_text(encoding="utf-8")
    assert "/lote/{lote_id}/reporte" in text and "lote-secreto-123" not in text  # la ruta, nunca sus valores


def test_sin_registro_la_api_no_escribe(tmp_path):
    from fastapi.testclient import TestClient

    from api.main import create_app
    config = copy.deepcopy(load_config())
    config["paths"]["usage_log"] = str(tmp_path / "uso.csv")
    client = TestClient(create_app(config=config))
    assert client.get("/desempeno/sistema").json()["registrando"] is False
    assert not (tmp_path / "uso.csv").exists()


def test_reporte_desempeno_con_horas_como_texto():
    from src.viz.performance import requests_chart
    hours = pd.DataFrame({"hora": pd.to_datetime(["2026-01-01T10:00Z"]), "peticiones": [3], "mediana_s": [0.5], "ram_max_mb": [300.0]})
    assert list(requests_chart(hours).data[0].x) == ["01/01 10:00"]


# ===== Consulta C8 del asistente =====
@pytest.mark.parametrize("question, aspect", [
    ("¿Qué tan bueno es el modelo de impago?", "modelos"), ("¿Qué AUC tiene el modelo de riesgo?", "modelos"),
    ("¿Qué modelos de reserva hay?", "modelos"), ("¿Qué es el KS?", "modelos"),
    ("¿Cuánta memoria usa la herramienta?", "sistema"), ("¿Cuánto tarda en responder?", "sistema"),
    ("¿Cuánto consume la GPU?", "sistema"),
])
def test_c8_clasifica_por_reglas_y_elige_el_aspecto(question, aspect):
    from src.assistant.intent import classify
    result = classify(question)
    assert result.consulta_id == "C8" and result.parametros == {"aspecto": aspect} and not result.errores


def test_c8_no_le_quita_preguntas_a_las_demas_consultas():
    from src.assistant.intent import classify
    assert classify("¿Qué significa GCL?").consulta_id == "C7"
    assert classify("¿Cómo afecta el canal a la tasa de impago?").consulta_id == "C2"
    assert classify("¿Cómo entreno un nuevo modelo desde la interfaz?").consulta_id is None


@pytest.mark.parametrize("aspect", ["modelos", "sistema"])
def test_c8_real_cumple_el_contrato_y_pasa_la_barrera(aspect):
    from src.assistant import guard, templates
    from src.evidence import validate_evidence
    from src.evidence.performance_evidence import describe_performance
    package = describe_performance(aspect, load_config())
    assert validate_evidence(package) == [] and package["estado"] == "ok" and package["simulado"] is False
    result = guard.check(templates.verified_answer(package), package)
    assert result.aprobada, result.cifras_sin_respaldo


def test_c8_aspecto_desconocido_se_abstiene_y_modelos_trae_grafica():
    from src.assistant.charts import chart_for
    from src.evidence import validate_evidence
    from src.evidence.performance_evidence import describe_performance
    bad = describe_performance("otro", load_config())
    assert bad["estado"] == "no_evaluable" and validate_evidence(bad) == [] and "modelos o sistema" in bad["motivo"]
    package = describe_performance("modelos", load_config())
    spec = chart_for(package)
    if any(t["nombre"] == "s3_contra_referencias" for t in package["tablas"]):
        assert spec["tipo"] == "barras" and "XGBoost calibrado" in spec["categorias"]
    else:  # copia sin reports/ (la comparación sale de 05_s3_xgboost.py): no hay gráfica que dibujar
        assert spec is None
