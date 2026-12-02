"""Recursos de la máquina donde corre la herramienta: CPU, RAM, disco, GPU y el modelo de lenguaje.

Qué mide (una foto del momento, sin guardar nada):
    - CPU: núcleos y porcentaje de uso de toda la máquina (psutil).
    - RAM: total, en uso y disponible (psutil).
    - Disco: espacio libre donde está el repositorio (psutil).
    - Procesos de la herramienta: memoria y CPU de la API, la interfaz y Ollama, buscados por
      su línea de comandos (psutil).
    - GPU: nombre, uso, memoria y temperatura de las tarjetas NVIDIA (nvidia-smi; si no hay
      tarjeta NVIDIA o el programa no está, se dice así).
    - Modelo de lenguaje: si Ollama responde, su versión y qué modelos tiene cargados en memoria
      y cuánto de cada uno está en la GPU (API local de Ollama en configs/config.json).

Todo es local: nvidia-smi es un programa de la máquina y Ollama corre en localhost.
"""

import json
import subprocess
import time
import urllib.request
from pathlib import PurePath
from typing import Any, Dict, List, Optional

import psutil

GIB = 1024 ** 3
MIB = 1024 ** 2
# Procesos de la herramienta: nombre para personas -> nombres de archivo que aparecen como argumento
# en su línea de comandos (el ejecutable o el script que corre, sin carpeta ni mayúsculas).
TOOL_PROCESSES = {"API (FastAPI)": ("run_api.py", "uvicorn", "uvicorn.exe"),
                  "Interfaz (Streamlit)": ("run_app.py", "streamlit_app.py", "streamlit", "streamlit.exe"),
                  "Modelo de lenguaje (Ollama)": ("ollama", "ollama.exe", "ollama app.exe")}
GPU_FIELDS = ["name", "utilization.gpu", "memory.used", "memory.total", "temperature.gpu"]


def cpu_ram_disk(path: str = ".") -> Dict[str, Any]:
    """CPU, RAM y disco de la máquina. El uso de CPU se mide durante 0.2 segundos."""
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage(path)
    return {
        "cpu_nucleos_logicos": psutil.cpu_count(),
        "cpu_nucleos_fisicos": psutil.cpu_count(logical=False),
        "cpu_uso_pct": psutil.cpu_percent(interval=0.2),
        "ram_total_gb": memory.total / GIB,
        "ram_usada_gb": (memory.total - memory.available) / GIB,
        "ram_uso_pct": memory.percent,
        "disco_libre_gb": disk.free / GIB,
        "disco_total_gb": disk.total / GIB,
    }


def classify_process(args: List[str]) -> Optional[str]:
    """Proceso de la herramienta al que pertenecen los argumentos de una línea de comandos, o None.

    Compara argumento por argumento (solo el nombre del archivo), no el texto completo: así un
    comando que solo menciona "run_api.py" dentro de un texto no cuenta como la API.
    """
    names = {PurePath(a.replace("\\", "/")).name.lower() for a in args if a}
    for label, markers in TOOL_PROCESSES.items():
        if names & set(markers):
            return label
    return None


def tool_processes(interval: float = 0.2) -> List[Dict[str, Any]]:
    """Memoria y CPU de los procesos de la herramienta (API, interfaz y Ollama), con 0 instancias si no corren.

    Fórmula del CPU: cpu_pct = Σ cpu_percent(proceso) / núcleos lógicos, medido durante `interval`
    segundos. psutil da el porcentaje de UN núcleo (puede pasar de 100); al dividir entre los núcleos
    queda como porcentaje de toda la máquina, comparable con el CPU total.
    """
    found = {label: {"proceso": label, "instancias": 0, "ram_mb": 0.0, "cpu_pct": 0.0} for label in TOOL_PROCESSES}
    tracked = []
    for proc in psutil.process_iter(["name", "cmdline"]):
        try:
            label = classify_process(proc.info["cmdline"] or [proc.info["name"] or ""])
            if label:
                proc.cpu_percent(interval=None)  # primera lectura: fija el punto de partida
                tracked.append((label, proc))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    time.sleep(interval if tracked else 0)
    cores = psutil.cpu_count() or 1
    for label, proc in tracked:
        try:
            cpu, rss = proc.cpu_percent(interval=None), proc.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        found[label]["instancias"] += 1
        found[label]["ram_mb"] += rss / MIB
        found[label]["cpu_pct"] += cpu / cores
    return list(found.values())


def parse_nvidia_smi(text: str) -> List[Dict[str, Any]]:
    """Convierte la salida CSV de nvidia-smi (sin encabezado ni unidades) en una lista de GPU."""
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != len(GPU_FIELDS):
            continue

        def number(value: str) -> Optional[float]:
            try:
                return float(value)
            except ValueError:  # "[N/A]" en tarjetas que no reportan ese dato
                return None

        gpus.append({"nombre": parts[0], "uso_pct": number(parts[1]), "memoria_usada_mb": number(parts[2]),
                     "memoria_total_mb": number(parts[3]), "temperatura_c": number(parts[4])})
    return gpus


def gpu_status(timeout: float = 5.0) -> Dict[str, Any]:
    """GPU NVIDIA con nvidia-smi. disponible = False, con su motivo, si no hay tarjeta o programa."""
    command = ["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader,nounits"]
    try:
        out = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=timeout, check=True)
    except FileNotFoundError:
        return {"disponible": False, "motivo": "No se encontró nvidia-smi: la máquina no tiene una GPU NVIDIA o no tiene su controlador.", "gpus": []}
    except (subprocess.SubprocessError, OSError) as exc:
        return {"disponible": False, "motivo": f"nvidia-smi no respondió ({type(exc).__name__}).", "gpus": []}
    gpus = parse_nvidia_smi(out.stdout)
    return {"disponible": bool(gpus), "motivo": None if gpus else "nvidia-smi no reportó ninguna GPU.", "gpus": gpus}


def _ollama_get(host: str, path: str, timeout: float) -> Dict[str, Any]:
    # "localhost" se cambia por 127.0.0.1: en Windows, si Ollama no corre, "localhost" prueba
    # primero IPv6 y luego IPv4, y la pestaña tardaría varios segundos en decir que no responde.
    host = host.replace("://localhost", "://127.0.0.1")
    with urllib.request.urlopen(host.rstrip("/") + path, timeout=timeout) as response:  # noqa: S310 (solo localhost)
        return json.loads(response.read().decode("utf-8"))


def ollama_status(host: str, timeout: float = 0.5) -> Dict[str, Any]:
    """Versión de Ollama y modelos cargados en memoria, con cuánto de cada uno está en la GPU."""
    try:
        version = _ollama_get(host, "/api/version", timeout).get("version")
        loaded = _ollama_get(host, "/api/ps", timeout).get("models", [])
    except (OSError, ValueError) as exc:
        return {"responde": False, "motivo": f"Ollama no responde en {host} ({type(exc).__name__}).", "version": None, "modelos": []}
    models = []
    for m in loaded:
        size, vram = float(m.get("size", 0)), float(m.get("size_vram", 0))
        # Qué hace: fracción del modelo que está en la GPU = size_vram / size. Por qué: si es menor
        # que 1, parte del modelo corre en CPU y las respuestas tardan más.
        models.append({"modelo": m.get("name"), "memoria_gb": size / GIB, "en_gpu_gb": vram / GIB,
                       "en_gpu_pct": 100 * vram / size if size else None})
    return {"responde": True, "motivo": None, "version": version, "modelos": models}


def system_snapshot(config: Dict[str, Any], path: str = ".") -> Dict[str, Any]:
    """Foto completa de los recursos: máquina, procesos de la herramienta, GPU y modelo de lenguaje."""
    return {"maquina": cpu_ram_disk(path), "procesos": tool_processes(), "gpu": gpu_status(),
            "ollama": ollama_status(config.get("ollama", {}).get("host", "http://localhost:11434"))}
