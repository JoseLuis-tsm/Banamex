"""Página del reporte ejecutivo: un HTML autocontenido, para pantalla y para imprimir.

build_report arma la página con las cifras de src/viz/report.py y las gráficas de
src/viz/report_charts.py. Secciones: portada, cifras clave, lo que hay que saber, crédito, riesgo,
revisión, estrategias, salud del modelo y alcance. La usan el script
05_reporte_ejecutivo.py y la API (GET /lote/{id}/reporte), así los dos dan el mismo reporte.

Todo texto que viene de los datos se escapa. plotly.js se incrusta una sola vez: el archivo
funciona sin internet.
"""

import re
from html import escape
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from src.explain.shap_values import VARIABLE_LABELS
from src.models.metrics import RISK_LEVELS
from src.monitoring.health import MEASURES, NO_EVIDENCE, RETRAIN, REVIEW
from src.strategy.portfolio import NO_RATE, PER, excluded_profiles
from src.strategy.s4 import CHALLENGER, CHAMPION, NO_CONCLUSIVE
from src.utils.charts import STRATEGY_COLORS
from src.viz import report as rep
from src.viz import report_charts as charts
from src.viz.context import s4_overview
from src.viz.glossary import GLOSSARY, define
from src.viz.monitoring import HEALTH_COLORS, HEALTH_TEXT_COLORS, early_chart
from src.viz.profile import NEUTRAL, RISK_COLORS, RISK_TEXT_COLORS

TITLE = "Reporte ejecutivo del lote"
MAX_ALERTS = 15
MAX_GROUPS = 20
MAX_DIFFERENCES = 8
MAX_CONCENTRATIONS = 8
INK = "#0b0b0b"
# Texto oscuro sobre el naranja de Alto: el blanco no alcanza contraste en letra chica.
LEVEL_TEXT: Dict[str, str] = {**RISK_TEXT_COLORS, "Alto": INK}
SECTIONS: Dict[str, str] = {"resumen": "Resumen", "credito": "Crédito", "riesgo": "Riesgo", "revision": "Revisión",
                            "estrategias": "Estrategias", "modelo": "Modelo", "alcance": "Alcance"}
GLOSSARY_KEYS: Sequence[str] = ("linea", "monto_total", "tasa_impago", "over30", "nivel_riesgo", "alerta", "confianza",
                                "no_evaluable", "fuera_de_dominio", "estrategia_sugerida", "intervalo", "salud_modelo")
# Sección a la que lleva cada tarjeta, en el orden de rep.tiles.
TILE_SECTIONS: Sequence[str] = ("alcance", "credito", "riesgo", "revision", "estrategias", "modelo", "modelo")

CSS = """
:root { --tinta:#1d2633; --tenue:#566272; --linea:#dfe4e8; --papel:#eef2f3; --petroleo:#0b3f4c; --naranja:#ffb066;
  --resumen:#0f5c6e; --credito:#2a78d6; --riesgo:#c2501c; --revision:#b3265e; --estrategias:#0d8a5c; --modelo:#6250d6; --alcance:#566272;
  --bien:#0a7d0a; --atencion:#b57700; --alerta:#c22f2f; --info:#2a78d6; }
* { box-sizing:border-box; }
html { scroll-behavior:smooth; }
body { margin:0; background:var(--papel); color:var(--tinta); font:15px/1.5 "Segoe UI",Helvetica,Arial,sans-serif; }
h1,h2,h3,.cifra { font-family:Bahnschrift,"Segoe UI Semibold","Segoe UI",Arial,sans-serif; font-weight:600; letter-spacing:-.01em; }
h1,h2,h3,p { margin:0; }
.hoja { max-width:1200px; margin:0 auto; padding:0 28px; }
.portada { background:var(--petroleo); color:#fff; padding:34px 0 78px; }
.portada .hoja { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1.05fr); gap:44px; align-items:center; }
.portada h1 { font-size:22px; color:#bfe0e6; }
.portada .titular { font:600 34px/1.18 Bahnschrift,"Segoe UI Semibold","Segoe UI",Arial,sans-serif; margin:12px 0 16px; text-wrap:balance; }
.portada .datos { color:#bfe0e6; font-size:14px; max-width:60ch; }
.portada .pie-cuadricula { color:#dcedf0; font-size:14px; margin-top:8px; }
.portada .pie-cuadricula b { color:var(--naranja); font-size:18px; }
.imprimir { margin-top:20px; padding:9px 16px; border:1px solid #7fb3be; border-radius:4px; background:transparent; color:#fff; font:inherit; cursor:pointer; }
.imprimir:hover { background:#14596a; } .imprimir:focus-visible, nav a:focus-visible, .cifras a:focus-visible { outline:3px solid var(--naranja); outline-offset:2px; }
.cifras { display:grid; grid-template-columns:repeat(12,1fr); background:#fff; margin-top:-48px; border-radius:6px; overflow:hidden; box-shadow:0 8px 28px #0b3f4c2e; }
.cifras a { grid-column:span 3; padding:18px 20px 16px; border-top:5px solid var(--color); color:inherit; text-decoration:none; border-right:1px solid var(--linea); border-bottom:1px solid var(--linea); }
.cifras a:nth-child(n+5) { grid-column:span 4; }
.cifras a:hover { background:#f7fafb; }
.cifras .nombre { font-size:13px; color:var(--tenue); }
.cifras .cifra { font-size:27px; line-height:1.2; color:var(--color); margin:4px 0 6px; font-variant-numeric:tabular-nums; }
.cifras .nota { font-size:12.5px; line-height:1.4; color:var(--tenue); }
nav { position:sticky; top:0; z-index:5; background:var(--papel); padding:14px 0 10px; margin-top:14px; }
nav .hoja { display:flex; flex-wrap:wrap; gap:6px; }
nav a { padding:6px 14px; border-radius:20px; color:var(--tinta); text-decoration:none; font-size:14px; background:#fff; border:1px solid var(--linea); }
nav a::before { content:""; display:inline-block; width:9px; height:9px; border-radius:50%; background:var(--color); margin-right:8px; }
nav a:hover { border-color:var(--color); }
.aviso { display:flex; gap:14px; align-items:center; padding:14px 18px; border-radius:6px; margin:6px 0 4px; font-size:15px; }
.aviso.atencion { background:#fff3d6; color:#5c3d00; } .aviso.alerta { background:#fbdcdc; color:#7a1515; }
.aviso b { white-space:nowrap; }
section { background:#fff; border-radius:6px; margin:16px 0; padding:26px 28px 24px; scroll-margin-top:64px; border-left:8px solid var(--color); }
section > h2 { font-size:25px; color:var(--color); }
section > .entrada { color:var(--tenue); max-width:100ch; margin:4px 0 18px; }
h3 { font-size:17px; margin:26px 0 4px; } .entrada + h3, .columnas h3 { margin-top:0; }
.explica { color:var(--tenue); font-size:13.5px; max-width:110ch; margin-bottom:8px; }
.columnas { display:grid; grid-template-columns:minmax(0,1.6fr) minmax(0,1fr); gap:32px; }
.hallazgos { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px 28px; list-style:none; margin:16px 0 0; padding:0; }
.hallazgos li { display:grid; grid-template-columns:34px 1fr; gap:12px; padding:12px 14px; border-radius:6px; background:var(--fondo); }
.hallazgos li:last-child:nth-child(odd) { grid-column:1/-1; }
.hallazgos .marca { width:34px; height:34px; border-radius:50%; background:var(--tono); color:#fff; display:grid; place-items:center; font:600 17px Bahnschrift,"Segoe UI",sans-serif; }
.hallazgos b { display:block; line-height:1.35; } .hallazgos span { font-size:14px; color:#3c4857; }
.tono-bien { --tono:var(--bien); --fondo:#e9f6ea; } .tono-atencion { --tono:var(--atencion); --fondo:#fff6e0; }
.tono-alerta { --tono:var(--alerta); --fondo:#fdeaea; } .tono-info { --tono:var(--info); --fondo:#e9f1fc; }
.desliza { overflow-x:auto; }
table { border-collapse:collapse; width:100%; font-size:13.5px; font-variant-numeric:tabular-nums; }
th { text-align:left; font-weight:600; color:var(--tenue); border-bottom:2px solid var(--color); padding:7px 10px; white-space:nowrap; }
td { padding:7px 10px; border-bottom:1px solid var(--linea); vertical-align:middle; }
tbody tr:hover td { background:#f6f9fa; }
.num { text-align:right; white-space:nowrap; }
.barra { display:grid; grid-template-columns:minmax(60px,1fr) 108px; gap:8px; align-items:center; min-width:170px; }
.barra.corta { grid-template-columns:minmax(50px,1fr) 52px; min-width:120px; }
.barra i { display:block; height:13px; border-radius:0 3px 3px 0; background:var(--tinte); }
.mezcla { display:flex; height:15px; min-width:150px; border-radius:3px; overflow:hidden; gap:1px; }
.mezcla i { display:block; height:100%; }
.ficha { display:inline-block; padding:2px 10px; border-radius:20px; font-size:12.5px; font-weight:600; white-space:nowrap; }
.leyenda { display:flex; flex-wrap:wrap; gap:4px 18px; font-size:13px; color:var(--tenue); margin:6px 0 10px; align-items:center; }
.leyenda i { display:inline-block; width:12px; height:12px; border-radius:2px; margin-right:6px; vertical-align:-1px; }
.rampa { width:170px; height:12px; border-radius:2px; background:linear-gradient(90deg,#fff1e6,#fdbb84 35%,#e0622a 70%,#8f2d0a); border:1px solid var(--linea); }
.pestanas > input { position:absolute; opacity:0; }
.pestanas > label { display:inline-block; padding:7px 15px; margin:0 4px 12px 0; border-radius:4px; background:#e9f1fc; color:#174a8b; cursor:pointer; font-size:14px; }
.pestanas > input:checked + label { background:var(--credito); color:#fff; } .pestanas > input:focus-visible + label { outline:3px solid var(--naranja); }
.panel { display:none; } .panel > h3 { display:none; }
.reparto { display:flex; height:44px; gap:2px; border-radius:4px; overflow:hidden; margin:8px 0; }
.reparto div { display:grid; place-items:center; font-weight:600; min-width:3px; overflow:hidden; white-space:nowrap; }
.vacio { padding:20px; border-radius:6px; background:#f1f4f5; color:var(--tenue); }
details { border-top:1px solid var(--linea); padding:10px 0; } summary { cursor:pointer; font-weight:600; }
dl { display:grid; grid-template-columns:minmax(140px,220px) 1fr; gap:8px 20px; font-size:14px; margin:12px 0 0; } dt { font-weight:600; } dd { margin:0; color:var(--tenue); }
footer { color:var(--tenue); font-size:13px; padding:6px 0 40px; }
@media (max-width:900px) { .aviso { flex-direction:column; align-items:flex-start; gap:4px; } .aviso b { white-space:normal; } .portada .hoja,.columnas,.hallazgos { grid-template-columns:minmax(0,1fr); } .cifras a,.cifras a:nth-child(n+5) { grid-column:span 6; }
  .portada .titular { font-size:27px; } .hoja { padding:0 16px; } section { padding:20px 16px; border-left-width:5px; } }
@media (max-width:520px) { .cifras a,.cifras a:nth-child(n+5) { grid-column:span 12; } dl { grid-template-columns:1fr; } }
@media (prefers-reduced-motion:reduce) { html { scroll-behavior:auto; } }
@page { size:A4 landscape; margin:10mm; }
@media print { * { -webkit-print-color-adjust:exact; print-color-adjust:exact; } body { background:#fff; font-size:12px; } nav,.imprimir,.pestanas > label { display:none; }
  .portada { padding:22px 0 60px; } section { break-inside:auto; padding:14px 18px; } .cifras { box-shadow:none; border:1px solid var(--linea); }
  h2,h3,.entrada,.explica { break-after:avoid; } tr,.hallazgos li,.grafica,.columnas { break-inside:avoid; }
  .panel { display:block !important; } .panel > h3 { display:block; } .desliza { overflow:visible; } }
"""

# Un clic en un enlace interno baja a la sección. Se hace con JavaScript porque, dentro del marco de la
# interfaz, un enlace "#seccion" cargaría la página de la app en vez de moverse.
SCRIPT = """
document.querySelectorAll('a[data-ir]').forEach(function (a) {
  a.addEventListener('click', function (e) { e.preventDefault(); document.getElementById(a.dataset.ir).scrollIntoView(); });
});
"""


# ===== 1. Piezas de HTML =====
def _figure(fig: go.Figure) -> str:
    """Gráfica Plotly incrustada (sin plotly.js, que va una sola vez en la página)."""
    html = fig.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True, "displayModeBar": False})
    return f'<div class="grafica">{html}</div>'


def _empty(message: str) -> str:
    """Recuadro con el motivo de algo que no se puede mostrar."""
    return f'<p class="vacio">{escape(message)}</p>'


def _chip(text: str, background: str, color: str) -> str:
    return f'<span class="ficha" style="background:{background};color:{color}">{escape(text)}</span>'


def _level_chip(level: object) -> str:
    name = level if isinstance(level, str) else NO_RATE
    return _chip(name, RISK_COLORS.get(name, NEUTRAL), LEVEL_TEXT.get(name, INK))


def _rate(value: float, missing: str = NO_RATE) -> str:
    return f"{value:.1%}" if np.isfinite(value) else missing


def _count(value: float) -> str:
    return f"{value:,.0f}" if np.isfinite(value) else rep.NO_DATA


def _bar(value: float, maximum: float, text: str, tint: str, short: bool = False) -> str:
    """Barra dentro de una celda, proporcional al máximo de la columna, con su cifra escrita."""
    width = 100 * value / maximum if np.isfinite(value) and maximum > 0 else 0
    return (f'<div class="barra{" corta" if short else ""}"><i style="width:{width:.1f}%;--tinte:{tint}"></i>'
            f'<span class="num">{escape(text)}</span></div>')


def _table(headers: List[str], rows: List[List[str]], numeric: Sequence[int] = ()) -> str:
    """Tabla con celdas ya en HTML (quien la llama escapa el texto). `numeric`: columnas a la derecha."""
    css = [' class="num"' if i in numeric else "" for i in range(len(headers))]
    head = "".join(f"<th{c}>{escape(h)}</th>" for h, c in zip(headers, css))
    body = "".join("<tr>" + "".join(f"<td{c}>{v}</td>" for v, c in zip(row, css)) + "</tr>" for row in rows)
    return f'<div class="desliza"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _section(key: str, title: str, lead: str, body: str) -> str:
    return (f'<section id="{key}" style="--color:var(--{key})"><h2>{escape(title)}</h2>'
            f'<p class="entrada">{escape(lead)}</p>{body}</section>')


def _heading(title: str, text: str) -> str:
    return f'<h3>{escape(title)}</h3><p class="explica">{escape(text)}</p>'


def _legend(items: Dict[str, str]) -> str:
    return '<div class="leyenda">' + "".join(f'<span><i style="background:{c}"></i>{escape(t)}</span>' for t, c in items.items()) + "</div>"


# ===== 2. Portada, cifras clave y avisos =====
def _cover(title: str, n: Dict[str, float], scope: List[str]) -> str:
    """Portada: la frase que resume el lote y, a la derecha, 1,000 cuentas expuestas con las esperadas en Over30."""
    credit, rate = n["credito_total"], n["tasa_mezcla"]
    parts = []
    if np.isfinite(credit):
        parts.append(f"{rep.count_text(n['cuentas_planeadas'], 'cuenta planeada', 'cuentas planeadas')} por {rep.money(credit, True)} de crédito esperado")
    else:
        parts.append(rep.count_text(n["perfiles"], "perfil evaluado", "perfiles evaluados"))
    headline = parts[0] + (f", con una tasa de impago esperada de {rate:.1%} a 6 meses." if np.isfinite(rate)
                           else ". La tasa de impago del lote no se puede estimar.")
    waffle = charts.thousand_accounts(n["over30_por_1000"])
    if waffle is not None:
        right = (_figure(waffle) + f'<p class="pie-cuadricula">De cada {PER:,} cuentas expuestas, alrededor de '
                 f'<b>{n["over30_por_1000"]:,.0f}</b> llegarían a Over30 (más de 30 días de atraso) en sus primeros 6 meses.</p>')
    else:
        right = f'<p class="pie-cuadricula">{escape(dict((t, note) for t, _, note in rep.tiles(n))["Tasa de impago esperada del lote"])}</p>'
    lines = "".join(f"<p class='datos'>{escape(line)}</p>" for line in scope)
    return (f'<header class="portada"><div class="hoja"><div><h1>{escape(title)}</h1><p class="titular">{escape(headline)}</p>{lines}'
            f'<button class="imprimir" onclick="window.print()">Imprimir o guardar como PDF</button></div><div>{right}</div></div></header>')


def _tiles(n: Dict[str, float]) -> str:
    cells = "".join(
        f'<a href="#{s}" data-ir="{s}" style="--color:var(--{s})"><div class="nombre">{escape(t)}</div>'
        f'<div class="cifra">{escape(v)}</div><div class="nota">{escape(note)}</div></a>'
        for (t, v, note), s in zip(rep.tiles(n), TILE_SECTIONS))
    return f'<div class="hoja"><div class="cifras">{cells}</div></div>'


def _nav() -> str:
    links = "".join(f'<a href="#{k}" data-ir="{k}" style="--color:var(--{k})">{escape(v)}</a>' for k, v in SECTIONS.items())
    return f'<nav aria-label="Secciones del reporte"><div class="hoja">{links}</div></nav>'


def _health_notice(health: Optional[pd.DataFrame]) -> str:
    """Aviso de certeza (docs/especificacion.md §2.12) si la vintage más reciente sale en Revisar o Reentrenar."""
    if health is None:
        return ""
    last = health.sort_values("VINTAGE").iloc[-1]
    texts = {RETRAIN: ("alerta", "No uses las tasas de impago de este reporte.", "El monitoreo marca el modelo de riesgo para reentrenar o activar su reserva."),
             REVIEW: ("atencion", "Toma las tasas de impago con cautela.", "El monitoreo marca el modelo de riesgo para revisar.")}
    if last["estado"] not in texts:
        return ""
    tone, title, text = texts[last["estado"]]
    return f'<div class="aviso {tone}" role="note"><b>{title}</b><span>{text} Vintage {last["VINTAGE"]}: {escape(str(last["motivo"]))}</span></div>'


def _summary(batch: pd.DataFrame, decision: pd.DataFrame, n: Dict[str, float]) -> str:
    marks = {"bien": "✓", "atencion": "!", "alerta": "!", "info": "i"}
    items = "".join(
        f'<li class="tono-{f["tono"]}"><div class="marca" aria-hidden="true">{marks[f["tono"]]}</div>'
        f'<div><b>{escape(f["titulo"])}</b><span>{escape(f["texto"])}</span></div></li>' for f in rep.findings(batch, decision, n))
    return _section("resumen", "Lo que hay que saber", "Lo más relevante del lote, leído directamente de sus cifras. No indica causas.",
                    f'<ul class="hallazgos">{items}</ul>')


# ===== 3. Crédito =====
def _group_panel(batch: pd.DataFrame, by: str) -> str:
    """Tabla con barras de un desglose: crédito, tasa, reparto por nivel de riesgo y alertas."""
    table = rep.group_table(batch, by)
    shown = table.head(MAX_GROUPS)
    top_credit, top_rate = table["credito_total"].max(), table["tasa_mezcla"].max()
    rows = []
    for _, r in shown.iterrows():
        parts = [(name, r[name]) for name in RISK_LEVELS + [NO_RATE] if r[name] > 0]
        mix = "".join(f'<i style="width:{100 * v:.2f}%;background:{RISK_COLORS.get(name, NEUTRAL)}" title="{name}: {v:.0%}"></i>' for name, v in parts)
        label = ", ".join(f"{name} {v:.0%}" for name, v in parts)
        rows.append([f"<b>{escape(r['grupo'])}</b>", f"{r['perfiles']:,.0f}",
                     _count(r["cuentas_planeadas"]),
                     _bar(r["credito_total"], top_credit, rep.money(r["credito_total"], True), "var(--credito)"),
                     _bar(r["tasa_mezcla"], top_rate, _rate(r["tasa_mezcla"], NO_RATE if r[NO_RATE] == 1 else rep.NO_DATA), "#e0622a", short=True),
                     f'<div class="mezcla" role="img" aria-label="{label}">{mix}</div>', f"{r['alertas']:,}"])
    html = _table([rep.DIMENSIONS[by], "Perfiles", "Cuentas", "Crédito esperado", "Tasa esperada", "Cuentas por nivel de riesgo", "Alertas"],
                  rows, numeric=(1, 2, 6))
    return html + (f'<p class="explica">Se muestran {MAX_GROUPS} de {len(table)}, los de mayor crédito.</p>' if len(table) > MAX_GROUPS else "")


def _credit(batch: pd.DataFrame) -> str:
    fig = charts.credit_map(batch)
    single = len(batch.groupby(["PRODUCT", "CHANNEL"])) == 1
    body = "" if single else _heading("¿Dónde está el crédito y qué tasa se espera ahí?",
                                      "El área es el crédito esperado de cada producto y canal; el color, su tasa de impago. Un clic en un producto lo amplía.")
    if single:  # un mapa de un solo rectángulo no compara nada; el desglose ya da su cifra
        pass
    elif fig is None:
        body += _empty(f"No hay crédito que mostrar: {rep.NO_ACCOUNTS[0].lower()}{rep.NO_ACCOUNTS[1:]}" if not batch["cuentas_planeadas"].notna().any()
                       else "No hay crédito que mostrar: ningún perfil con cuentas planeadas tiene línea.")
    else:
        low, high = charts.rate_range(batch)
        if np.isfinite(low):
            body += (f'<div class="leyenda"><span>Tasa esperada: {low:.1%}</span><span class="rampa"></span><span>{high:.1%}</span>'
                     f'<span><i style="background:{NEUTRAL}"></i>{NO_RATE}</span></div>')
        body += _figure(fig)
    body += _heading("Desglose del lote", "Elige una característica. Las barras se comparan dentro de cada columna.")
    body += _legend({**RISK_COLORS, NO_RATE: NEUTRAL})
    tabs, panels = "", ""
    for i, (by, label) in enumerate(rep.DIMENSIONS.items()):
        tabs += (f'<input type="radio" name="desglose" id="d{i}"{" checked" if i == 0 else ""}><label for="d{i}">{escape(label)}</label>')
        panels += f'<div class="panel p{i}"><h3>{escape(label)}</h3>{_group_panel(batch, by)}</div>'
    rules = "".join(f"#d{i}:checked ~ .p{i} {{ display:block; }}" for i in range(len(rep.DIMENSIONS)))
    body += f'<style>{rules}</style><div class="pestanas">{tabs}{panels}</div>'
    return _section("credito", "Crédito", "Cuánto crédito implica el lote y cómo se reparte. Crédito = cuentas planeadas × línea promedio esperada.", body)


# ===== 4. Riesgo y revisión =====
def _risk(batch: pd.DataFrame) -> str:
    levels = rep.level_shares(batch)
    body = ('<div class="columnas"><div>' + _heading("¿Cómo se reparte el lote por nivel de riesgo?", define("nivel_riesgo"))
            + _figure(charts.level_bars(levels)) + "</div><div>"
            + _heading("¿Con cuánta confianza se estimó?", define("confianza")) + _figure(charts.confidence_bars(batch)) + "</div></div>")
    rows = [[_level_chip(r.nivel), f"{r.perfiles:,}"] + ([_count(r.cuentas), rep.money(r.credito), _rate(r.tasa, NO_RATE if r.nivel == NO_RATE else rep.NO_DATA)]
                                                                if r.perfiles else ["—"] * 3) for r in levels.itertuples()]
    body += _table(["Nivel de riesgo", "Perfiles", "Cuentas planeadas", "Crédito esperado", "Tasa esperada"], rows, numeric=(1, 2, 3, 4))
    body += _heading("¿Dónde se espera más impago?", "Tasa esperada por producto y canal, promediada por cuentas planeadas. Más oscuro, más impago; "
                     "las celdas vacías no tienen perfiles con tasa.")
    fig = charts.heatmap(batch)
    body += _figure(fig) if fig is not None else _empty("Ningún perfil con cuentas planeadas tiene tasa de impago.")
    return _section("riesgo", "Riesgo", "Qué tanto impago se espera a 6 meses y qué tan firme es la estimación.", body)


def _review(batch: pd.DataFrame) -> str:
    alerts = batch[rep.has_alert(batch)].sort_values(["tasa_impago", "cuentas_planeadas"], ascending=False, kind="mergesort")
    lead = "Perfiles con riesgo Crítico, que conviene que una persona revise. La herramienta no aprueba ni rechaza créditos."
    if alerts.empty:
        return _section("revision", "Revisión", lead, _empty("Ningún perfil del lote tiene riesgo Crítico."))
    shown = alerts.head(MAX_ALERTS)
    top = shown["tasa_impago"].max()
    dims = ["PRODUCT", "CHANNEL", "AGE_TAG", "SCORE_TAG", "STRATEGY", "STRATEGY_SEGMENT"]
    rows = [[escape(str(r[c])) for c in dims] + [_bar(r["tasa_impago"], top, _rate(r["tasa_impago"]), RISK_COLORS["Crítico"], short=True),
            f"{r['cuentas_planeadas']:,.0f}" if pd.notna(r["cuentas_planeadas"]) else rep.NO_DATA, rep.money(r["monto_total"]), escape(str(r["confianza"]))]
            for _, r in shown.iterrows()]
    more = f"Los {len(shown)} de tasa más alta, de {len(alerts):,} en total." if len(alerts) > len(shown) else rep.count_text(len(alerts), "perfil.", "perfiles.")
    body = _heading("¿Qué perfiles revisar primero?", more + " Revisa la confianza: con Baja hay poca historia detrás de la tasa.")
    body += _table([VARIABLE_LABELS[c] for c in dims] + ["Tasa esperada", "Cuentas", "Crédito esperado", "Confianza"], rows, numeric=(7, 8))
    body += _heading("¿Dónde se concentran las alertas?", "Perfiles con alerta por segmento y producto, y qué parte de todos los perfiles de ese grupo del lote representan.")
    keys = ["STRATEGY_SEGMENT", "PRODUCT"]
    groups = batch.assign(_alerta=rep.has_alert(batch)).groupby(keys).agg(alertas=("_alerta", "sum"), perfiles=("_alerta", "size")).reset_index()
    groups = groups[groups["alertas"] > 0].sort_values(["alertas", "perfiles"], ascending=False, kind="mergesort")
    shown = groups.head(MAX_CONCENTRATIONS)
    body += _table([VARIABLE_LABELS[k] for k in keys] + ["Alertas", "Parte del grupo"],
                   [[escape(str(r.STRATEGY_SEGMENT)), escape(str(r.PRODUCT)), _bar(r.alertas, shown["alertas"].max(), f"{r.alertas:,}", "var(--revision)", short=True),
                     f"{r.alertas / r.perfiles:.0%} de {r.perfiles:,}"] for r in shown.itertuples()], numeric=(3,))
    return _section("revision", "Revisión", lead, body)


# ===== 5. Estrategias =====
def _strategies(decision: pd.DataFrame) -> str:
    lead = (f"Comparación de {CHAMPION} contra {CHALLENGER} con las cuentas que se asignaron al azar, en los perfiles de producto, canal y edad "
            "del lote. Es una sugerencia para el análisis, no una decisión.")
    if decision.empty:
        return _section("estrategias", "Estrategias", lead, _empty("Sin evidencia: los perfiles del lote no están en la comparación de estrategias."))
    counts = decision["sugerencia"].value_counts()
    colors = {CHAMPION: STRATEGY_COLORS[CHAMPION], CHALLENGER: STRATEGY_COLORS[CHALLENGER], NO_CONCLUSIVE: NEUTRAL}
    order = [CHAMPION, CHALLENGER, NO_CONCLUSIVE] + sorted(set(counts.index) - set(colors))
    parts = [(name, int(counts.get(name, 0)), colors.get(name, "#dcdedd")) for name in order if counts.get(name, 0) > 0]
    body = _heading("¿Cuántos perfiles tienen estrategia sugerida?", define("estrategia_sugerida"))
    body += '<div class="reparto">' + "".join(
        f'<div style="flex:{n};background:{c}" title="{escape(name)}: {n}">{n if n / len(decision) >= 0.04 else ""}</div>' for name, n, c in parts) + "</div>"
    body += _legend({f"{name}: {n}": c for name, n, c in parts})
    if decision["ic_inferior"].notna().any():
        body += _heading("¿En qué perfiles una estrategia tuvo menos impago que la otra?",
                         f"Cada punto es un perfil con su intervalo. Arriba de 0, {CHALLENGER} tuvo más impago; abajo de 0, menos. Pasa el cursor por un punto para leer su comparación.")
        body += _figure(charts.bare(s4_overview(decision), 430, 40, 45, 60))
    clear = decision[decision["sugerencia"].isin([CHAMPION, CHALLENGER])]
    clear = clear.reindex(clear["diferencia_m1"].abs().sort_values(ascending=False, kind="mergesort").index)
    if len(clear):
        shown = clear.head(MAX_DIFFERENCES)
        rows = [[escape(r.PERFIL.replace(" | ", ", ", 2)), f"{r.tasa_champ:.1%}", f"{r.tasa_daria:.1%}", f"{100 * r.diferencia_m1:+.1f}",
                 f"{100 * r.ic_inferior:+.1f} a {100 * r.ic_superior:+.1f}", _chip(r.sugerencia, colors[r.sugerencia], INK)] for r in shown.itertuples()]
        body += _heading("Las diferencias más grandes", f"{len(shown)} de {len(clear)} con sugerencia. Tasas observadas a 6 meses; la diferencia va en puntos porcentuales.")
        body += _table(["Producto, canal y edad", CHAMPION, CHALLENGER, "Diferencia", "Intervalo", "Sugerida"], rows, numeric=(1, 2, 3, 4))
    return _section("estrategias", "Estrategias", lead, body)


# ===== 6. Modelo =====
def _state_chip(state: str, value: str = "") -> str:
    return _chip(f"{value} {state}".strip(), HEALTH_COLORS[state], HEALTH_TEXT_COLORS[state])


def _model(health: Optional[pd.DataFrame], early: Optional[pd.DataFrame]) -> str:
    body = _heading("¿El modelo de impago sigue funcionando con las vintages nuevas?",
                    "Una fila por vintage posterior al entrenamiento. El estado es el peor de las tres medidas.")
    if health is None:
        body += _empty(rep.NO_HEALTH)
    else:
        rows = [[str(r.VINTAGE), _state_chip(r.estado),
                 _state_chip(r.estado_calibracion, "" if r.estado_calibracion == NO_EVIDENCE else f"{r.obs_pred:.3f}"),
                 _state_chip(r.estado_mezcla, f"{r.psi_max:.3f}") + f" en {escape(str(r.psi_variable))}",
                 _state_chip(r.estado_raros, f"{r.fraccion_raros:.1%}")] for r in health.itertuples()]
        body += _table(["Vintage", "Estado", f"{MEASURES['calibracion']} (observado/predicho)", f"{MEASURES['mezcla']} (PSI)",
                        f"{MEASURES['raros']} (% de cuentas)"], rows)
        last = health.sort_values("VINTAGE").iloc[-1]
        body += f'<p class="explica">Medido sobre {escape(str(last["modelo_monitoreado"]))}, entrenado hasta {last["entrenado_hasta"]:.0f}.</p>'
    body += _heading("¿Cómo van las vintages que aún no cumplen 6 meses?",
                     "Over30 observado contra el que tenían a la misma edad los mismos productos y scores. 1 es igual que antes; la barra gris es el rango habitual.")
    if early is None:
        body += _empty(rep.NO_EARLY)
    else:
        rated = early["oe"].notna() & early["rango_bajo"].notna()
        body += _figure(charts.bare(early_chart(early), 400, 40, 70, 60)) if rated.any() else _empty("Ninguna vintage tiene lectura todavía.")
        rest = early[~rated]
        if len(rest):
            body += _table(["Vintage", "Estrategia", "Lectura", "Motivo"],
                           [[str(r.VINTAGE), escape(r.STRATEGY), escape(r.lectura), escape(str(r.motivo))] for r in rest.itertuples()])
    return _section("modelo", "Modelo", "Qué tan vigente es el modelo con el que se estimaron las tasas. No depende del lote.", body)


# ===== 7. Alcance =====
def _scope(batch: pd.DataFrame, n: Dict[str, float]) -> str:
    out = excluded_profiles(batch)
    body = _heading("¿Qué quedó fuera de la tasa del lote?", "Lo que no se puede estimar se muestra con su motivo, nunca con un valor de relleno.")
    if out.empty:
        body += _empty("Todos los perfiles con cuentas planeadas tienen tasa de impago." if n["cuentas_planeadas"] > 0 else rep.NO_ACCOUNTS)
    else:
        body += _table(["Estado", "Motivo", "Perfiles", "Cuentas planeadas"],
                       [[escape(r.estado.capitalize()), escape(re.sub(r"^.", lambda m: m.group().upper(), r.motivo)), f"{r.perfiles:,}", f"{r.cuentas_planeadas:,.0f}"]
                        for r in out.itertuples()], numeric=(2, 3))
    if n["perfiles_sin_cuentas"] > 0:
        body += f'<p class="explica">{rep.count_text(n["perfiles_sin_cuentas"], "perfil", "perfiles")} sin cuentas planeadas: no entran en el crédito ni en la tasa.</p>'
    terms = "".join(f"<dt>{escape(GLOSSARY[k][0])}</dt><dd>{escape(define(k))}</dd>" for k in GLOSSARY_KEYS)
    versions = [(label, ", ".join(sorted(batch[c].dropna().astype(str).unique()))) for label, c in
                (("Modelo de línea (S1)", "modelo_s1"), ("Modelo de impago (S3)", "modelo_s3"), ("Versión de los datos", "datos_sha256")) if c in batch]
    body += f'<h3>Para consultar</h3><details><summary>Glosario</summary><dl>{terms}</dl></details>'
    body += "<details><summary>Modelos y datos</summary><dl>" + "".join(f"<dt>{escape(a)}</dt><dd>{escape(b)}</dd>" for a, b in versions) + "</dl></details>"
    return _section("alcance", "Alcance", "Qué cubre este reporte, qué no y cómo leerlo.", body)


# ===== 8. Página =====
def build_report(batch: pd.DataFrame, decision: pd.DataFrame, health: Optional[pd.DataFrame], early: Optional[pd.DataFrame],
                 title: str = TITLE, scope: Sequence[str] = ()) -> str:
    """El reporte ejecutivo completo de un lote, como texto HTML.

    Parámetros:
        batch: lote evaluado (apply_rules, con cuentas_planeadas y monto_total).
        decision: s4_sugerencia completa; aquí se filtra a los perfiles del lote.
        health, early: salud_modelo y lectura_temprana, o None si no están (se dice por qué).
        title: título del reporte; scope: renglones de contexto de la portada.
    """
    batch = batch.reset_index(drop=True)
    decision = rep.decision_for(batch, decision)
    n = rep.key_numbers(batch, decision, health, early)
    main = (_health_notice(health) + _summary(batch, decision, n) + _credit(batch) + _risk(batch) + _review(batch) + _strategies(decision)
            + _model(health, early) + _scope(batch, n))
    note = ("Todas las cifras salen de los modelos publicados y de las reglas de consistencia. Son estimaciones y comparaciones de escenarios: "
            "no son decisiones de crédito ni indican causas.")
    return (f'<!DOCTYPE html>\n<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{escape(title)}</title><style>{CSS}</style><script>{get_plotlyjs()}</script></head>\n<body>"
            f'{_cover(title, n, list(scope))}{_tiles(n)}{_nav()}<main class="hoja">{main}<footer>{note}</footer></main>'
            f"<script>{SCRIPT}</script></body></html>\n")
