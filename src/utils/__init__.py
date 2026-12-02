"""Utilidades comunes: configuración, semilla y salida en UTF-8 (se activa al importar este paquete)."""

from src.utils.config import PROJECT_ROOT, get_path, load_config
from src.utils.console import use_utf8_output
from src.utils.seed import set_seed

use_utf8_output()

__all__ = ["PROJECT_ROOT", "get_path", "load_config", "set_seed", "use_utf8_output"]
