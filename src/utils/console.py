"""Salida de la terminal en UTF-8.

En Windows, al redirigir la salida a un archivo (`python script.py > salida.txt`), Python usa la
codificación del sistema, que suele ser cp1252, y un símbolo como "→" o "≥" detiene el script. El
proyecto es UTF-8 en todo, también aquí.
"""

import sys


def use_utf8_output() -> None:
    """Pone stdout y stderr en UTF-8 si no lo están (no hace nada si el flujo no lo permite)."""
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "").replace("_", "")
        if encoding != "utf8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
