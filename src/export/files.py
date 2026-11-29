"""Escritura de CSV pensados para abrirse en Excel u hojas de cálculo.

Se guardan en UTF-8 con BOM (utf-8-sig): sin el BOM, Excel en Windows lee el archivo con
otra codificación y los acentos salen mal. Es la única excepción a la regla de UTF-8 sin BOM
(CLAUDE.md §4); los CSV internos del pipeline no la usan.
"""

from pathlib import Path

import pandas as pd

PEOPLE_ENCODING = "utf-8-sig"


def write_csv_for_people(table: pd.DataFrame, path: Path) -> Path:
    """Guarda `table` como CSV en utf-8-sig, sin índice, creando la carpeta si hace falta."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding=PEOPLE_ENCODING)
    return path
