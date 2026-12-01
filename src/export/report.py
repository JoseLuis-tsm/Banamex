"""Fuentes del reporte ejecutivo: lee de reports/ lo que necesita src/viz/report_page.py.

Lo usan el script 05_reporte_ejecutivo.py (lote de prueba) y la API (lote de la sesión o de
prueba), para que los dos lean las mismas fuentes.
"""

from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from src.export.files import read_batch_results
from src.utils import get_path
from src.viz.report_page import TITLE, build_report

STRATEGY_DIR = "03_estrategia_y_explicabilidad"
MONITORING_DIR = "04c_monitoreo_y_planeacion"
TEST_BATCH_FILE = "consistencia_prueba.csv"


def report_sources(config: Dict[str, Any]) -> Dict[str, Optional[pd.DataFrame]]:
    """decision (S4), health y early. Salud y lectura temprana son None si su archivo no está o no trae filas."""
    reports = get_path(config, "reports_dir")

    def optional(path: Path) -> Optional[pd.DataFrame]:
        table = pd.read_csv(path, encoding="utf-8") if path.exists() else None
        return None if table is None or table.empty else table

    return {"decision": pd.read_csv(reports / STRATEGY_DIR / "s4_sugerencia.csv", encoding="utf-8"),
            "health": optional(reports / MONITORING_DIR / "salud_modelo.csv"),
            "early": optional(reports / MONITORING_DIR / "lectura_temprana.csv")}


def test_batch(config: Dict[str, Any]) -> pd.DataFrame:
    """El lote de prueba de la Fase 3, ya evaluado. Lanza FileNotFoundError si no está."""
    return read_batch_results(get_path(config, "reports_dir") / STRATEGY_DIR / TEST_BATCH_FILE)


test_batch.__test__ = False  # no es una prueba de pytest


def batch_scope(batch: pd.DataFrame, name: str) -> list:
    """Renglones de contexto de la portada: qué lote es y qué vintages cubre, si se indicaron.

    `sin_vintage` marca las filas en que el usuario no la dio; su vintage representativa no se muestra.
    """
    vintages = batch["VINTAGE"] if "sin_vintage" not in batch else batch.loc[~batch["sin_vintage"].astype(bool), "VINTAGE"]
    vintages = pd.to_numeric(vintages, errors="coerce").dropna()
    if vintages.empty:
        return [name]
    low, high = int(vintages.min()), int(vintages.max())
    return [name, f"Vintage {low}." if low == high else f"Vintages {low} a {high}."]


def executive_report(config: Dict[str, Any], batch: pd.DataFrame, name: str, title: str = TITLE) -> str:
    """HTML del reporte ejecutivo de un lote evaluado."""
    return build_report(batch, title=title, scope=batch_scope(batch, name), **report_sources(config))
