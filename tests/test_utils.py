"""Pruebas de src/utils: lector de configuración y set_seed()."""

import io
import random
import sys

import numpy as np

from src.utils import PROJECT_ROOT, get_path, load_config, set_seed, use_utf8_output


def test_load_config_valores_clave():
    config = load_config()
    assert config["seed"] == 42
    assert config["horizon_mob"] == 6
    assert config["split"]["train"] == {"start": 202401, "end": 202508}
    assert config["split"]["validation"] == {"start": 202509, "end": 202511}
    assert config["split"]["test"] == {"start": 202512, "end": 202603}


def test_get_path_es_absoluta_y_dentro_del_repo():
    config = load_config()
    ruta = get_path(config, "models_dir")
    assert ruta.is_absolute()
    assert ruta == PROJECT_ROOT / "models"


def test_set_seed_reproduce_numeros():
    set_seed(42)
    a = (random.random(), np.random.rand(3))
    set_seed(42)
    b = (random.random(), np.random.rand(3))
    assert a[0] == b[0]
    assert np.array_equal(a[1], b[1])


def test_set_seed_devuelve_semilla():
    assert set_seed(7) == 7


def test_la_salida_pasa_a_utf8(monkeypatch):
    # Como al redirigir la salida en Windows: sin el ajuste, "→" lanza UnicodeEncodeError.
    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stream)
    use_utf8_output()
    print("→ ≥ ñ", flush=True)
    assert buffer.getvalue().decode("utf-8").strip() == "→ ≥ ñ"


def test_get_path_crea_las_carpetas_de_salida(tmp_path, monkeypatch):
    import src.utils.config as config_module
    monkeypatch.setattr(config_module, "PROJECT_ROOT", tmp_path)
    config = {"paths": {"reports_dir": "reports/nuevo", "raw_data": "data/raw/x.csv"}}
    assert config_module.get_path(config, "reports_dir").is_dir()
    assert not config_module.get_path(config, "raw_data").exists()  # un archivo no se crea
