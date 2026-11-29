"""Escritura de CSV pensados para leerse por personas (Excel u hojas de cálculo).

Se guardan en UTF-8, como todo el repo (CLAUDE.md §4): no hay excepciones de codificación.
"""

from pathlib import Path

import pandas as pd


def write_csv_for_people(table: pd.DataFrame, path: Path) -> Path:
    """Guarda `table` como CSV en UTF-8, sin índice, creando la carpeta si hace falta."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8")
    return path
