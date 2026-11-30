"""Pruebas del glosario de la interfaz (src/viz/glossary.py) y del CSV para personas (src/export/files.py)."""

import pandas as pd
import pytest

from src.explain.phrases import causal_terms
from src.export.files import write_csv_for_people
from src.viz import glossary as g


def test_cada_termino_tiene_categoria_conocida_y_definicion():
    for key, (name, category, definition) in g.GLOSSARY.items():
        assert name and definition.endswith("."), key
        assert category in g.CATEGORIES, key


def test_ninguna_definicion_usa_lenguaje_causal():
    assert [k for k in g.GLOSSARY if causal_terms(g.define(k))] == []


def test_define_y_hover_sin_distinguir_mayusculas():
    assert g.define("Over30") == g.define("over30")
    hover = g.hover_text("tasa_impago", width=30)
    assert hover.startswith("<b>Tasa de impago esperada</b><br>")
    assert all(len(line) <= 30 for line in hover.split("<br>")[1:])
    with pytest.raises(KeyError):
        g.define("no_existe")


def test_tabla_ordenada_por_categoria():
    table = g.glossary_table()
    assert len(table) == len(g.GLOSSARY)
    order = table["Categoría"].map({c: i for i, c in enumerate(g.CATEGORIES)})
    assert order.is_monotonic_increasing


def test_csv_para_personas_en_utf8_sin_bom(tmp_path):
    path = write_csv_for_people(pd.DataFrame({"Término": ["Línea"]}), tmp_path / "sub" / "t.csv")
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")  # UTF-8 sin BOM, como todo el repo
    assert pd.read_csv(path, encoding="utf-8")["Término"].tolist() == ["Línea"]
