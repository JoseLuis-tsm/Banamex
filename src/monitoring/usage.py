"""Registro de uso de la API: cuánto tarda cada servicio, cuántas veces falla y cuánta memoria usa.

Qué guarda (una fila por petición, en el CSV de paths.usage_log, fuera de git):
    momento (UTC), servicio (la ruta sin sus valores: "/lote/{lote_id}/reporte"), método, código
    HTTP, segundos de respuesta, segundos de CPU que usó la API para responder y memoria del
    proceso de la API al terminar.

Qué NO guarda: el contenido de los lotes, los perfiles, las preguntas del chat ni ningún
identificador (docs/especificacion.md §2.3 y revisión de seguridad).

Para que el archivo no crezca sin límite, al pasar de uso.max_mb se renombra a *_anterior.csv
(se conserva solo uno anterior) y se empieza uno nuevo.
"""

import csv
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

COLUMNS = ["momento", "servicio", "metodo", "estado_http", "segundos", "cpu_segundos", "ram_proceso_mb"]
_LOCK = threading.Lock()


def previous_file(path: Path) -> Path:
    """Archivo donde queda el registro anterior al rotar."""
    return path.with_name(path.stem + "_anterior" + path.suffix)


def record(path: Path, service: str, method: str, status: int, seconds: float, cpu_seconds: float, ram_mb: float,
           max_mb: float = 20.0, now: Optional[datetime] = None) -> None:
    """Agrega una fila al registro (crea la carpeta y el encabezado si hace falta; rota al pasar de max_mb)."""
    path = Path(path)
    moment = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > max_mb * 1024 * 1024:
            path.replace(previous_file(path))
        new = not path.exists()
        with path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            if new:
                writer.writerow(COLUMNS)
            writer.writerow([moment, service, method, int(status), round(seconds, 4), round(cpu_seconds, 4), round(ram_mb, 1)])


def read_log(path: Path) -> pd.DataFrame:
    """Registro como tabla (vacía si no existe), con momento como fecha UTC."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    log = pd.read_csv(path, encoding="utf-8")
    log["momento"] = pd.to_datetime(log["momento"], utc=True, errors="coerce")
    return log.dropna(subset=["momento"])


def summarize(log: pd.DataFrame) -> Dict[str, Any]:
    """Resumen del registro: totales, una fila por servicio y una por hora.

    Por servicio: peticiones, errores (código ≥ 500: falla de la herramienta), rechazos (400–499:
    datos o archivo inválidos, no son fallas) y los percentiles 50 y 95 del tiempo de respuesta.
    Por hora: peticiones, tiempo mediano, segundos de CPU usados y memoria máxima de la API.
    """
    if log.empty:
        return {"peticiones": 0, "desde": None, "hasta": None, "errores": 0, "rechazos": 0,
                "por_servicio": pd.DataFrame(), "por_hora": pd.DataFrame()}
    log = log.assign(error=log["estado_http"] >= 500, rechazo=log["estado_http"].between(400, 499))
    by_service = (log.groupby("servicio")
                  .agg(peticiones=("segundos", "size"), errores=("error", "sum"), rechazos=("rechazo", "sum"),
                       mediana_s=("segundos", "median"), p95_s=("segundos", lambda s: s.quantile(0.95)),
                       maximo_s=("segundos", "max"), cpu_mediana_s=("cpu_segundos", "median"))
                  .sort_values("peticiones", ascending=False).reset_index())
    by_hour = (log.assign(hora=log["momento"].dt.floor("h"))
               .groupby("hora")
               .agg(peticiones=("segundos", "size"), mediana_s=("segundos", "median"),
                    cpu_total_s=("cpu_segundos", "sum"), ram_max_mb=("ram_proceso_mb", "max"))
               .reset_index())
    return {"peticiones": int(len(log)), "desde": log["momento"].min().isoformat(), "hasta": log["momento"].max().isoformat(),
            "errores": int(log["error"].sum()), "rechazos": int(log["rechazo"].sum()),
            "por_servicio": by_service, "por_hora": by_hour}
