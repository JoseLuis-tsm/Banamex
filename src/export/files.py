"""Lectura y escritura de CSV: el lote de resultados y las tablas pensadas para personas.

Todo en UTF-8, como el resto del repo (docs/especificacion.md §2): no hay excepciones de codificación.
"""

from pathlib import Path

import pandas as pd

# Columnas de texto de apply_rules que pueden venir vacías (al leer un CSV llegan como NaN).
TEXT_COLUMNS = ["alerta", "motivo"]


def read_batch_results(path: Path) -> pd.DataFrame:
    """Lee un lote ya evaluado (salida de apply_rules guardada en CSV) y deja '' en alerta y motivo vacíos."""
    table = pd.read_csv(path, encoding="utf-8")
    for column in TEXT_COLUMNS:
        if column in table:
            table[column] = table[column].fillna("").astype(str)
    return table


def write_csv_for_people(table: pd.DataFrame, path: Path) -> Path:
    """Guarda `table` como CSV en UTF-8, sin índice, creando la carpeta si hace falta."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8")
    return path
