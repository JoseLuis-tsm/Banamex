"""Planeador de colocación: escenarios de cartera a partir de perfiles ya evaluados.

Un escenario es una mezcla de perfiles con sus cuentas planeadas, ya pasada por las reglas
de consistencia (apply_rules: línea, monto, tasa, nivel, confianza y estado por perfil).
Aquí solo se agregan esas cifras; no se estima nada nuevo.

Decisión del equipo: S3 es una tasa sobre cuentas **expuestas** (ENRACCTS), y no
todas las cuentas abiertas quedan expuestas. Por eso las cuentas en Over30 se expresan
"de cada 1,000 cuentas expuestas", sin estimar cuántas quedarán expuestas.

Los perfiles sin tasa (no evaluables en riesgo o fuera de dominio) se reportan aparte con
su motivo; no se imputan (docs/especificacion.md §2.12). Lo mismo los perfiles sin cuentas planeadas (son
opcionales): no entran en las cifras y se dice cuántos son. Es un escenario, no una recomendación.
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.consistency.rules import CONFIDENCE_LEVELS, CONFIDENCE_NOT_APPLICABLE
from src.models.metrics import RISK_LEVELS

NO_RATE = "Sin tasa"
PER = 1000  # cuentas expuestas de referencia

# Indicador → texto para personas, en el orden de la comparación.
SUMMARY_LABELS: Dict[str, str] = {
    "perfiles": "Perfiles",
    "cuentas_planeadas": "Cuentas planeadas",
    "credito_total": "Crédito total esperado",
    "linea_promedio": "Línea promedio de la mezcla",
    "cuentas_con_tasa": "Cuentas planeadas con tasa de impago",
    "tasa_mezcla": "Tasa de impago esperada de la mezcla",
    "over30_por_1000": f"Cuentas en Over30 de cada {PER:,} expuestas",
    "cuentas_sin_linea": "Cuentas planeadas sin línea (fuera de dominio en S1)",
    "cuentas_sin_tasa": "Cuentas planeadas sin tasa (se reportan aparte)",
    "perfiles_sin_cuentas": "Perfiles sin cuentas planeadas (no entran en las cifras)",
}


def with_accounts(evaluated: pd.DataFrame) -> pd.DataFrame:
    """Los perfiles que traen cuentas planeadas (la columna es opcional en la entrada)."""
    return evaluated[evaluated["cuentas_planeadas"].notna()]


def summarize_mix(evaluated: pd.DataFrame) -> Dict[str, float]:
    """Cifras de la mezcla completa.

    Parámetros:
        evaluated: salida de apply_rules con cuentas_planeadas.
    Fórmulas (n_i = cuentas planeadas del perfil i):
        crédito total = Σ monto_total_i (solo perfiles con línea; monto_i = n_i × línea_i, S2)
        línea promedio de la mezcla = crédito total / Σ n_i con línea
        tasa de la mezcla = Σ n_i · tasa_i / Σ n_i, sobre los perfiles con tasa
        Over30 de cada 1,000 expuestas = 1,000 × tasa de la mezcla
    Las sumas usan solo los perfiles con cuentas planeadas. Sin perfiles con línea o con tasa, el
    indicador queda vacío (NaN), nunca en cero.
    """
    total_profiles = len(evaluated)
    evaluated = with_accounts(evaluated)
    n = evaluated["cuentas_planeadas"].to_numpy(float)
    has_line = evaluated["linea_promedio"].notna().to_numpy()
    has_rate = evaluated["tasa_impago"].notna().to_numpy()
    credit = float(evaluated.loc[has_line, "monto_total"].sum())
    n_line, n_rate = float(n[has_line].sum()), float(n[has_rate].sum())
    rate = float(np.sum(n[has_rate] * evaluated.loc[has_rate, "tasa_impago"].to_numpy(float)) / n_rate) if n_rate > 0 else np.nan
    return {
        "perfiles": float(total_profiles),
        "cuentas_planeadas": float(n.sum()) if len(n) else np.nan,
        "credito_total": credit if n_line > 0 else np.nan,
        "linea_promedio": credit / n_line if n_line > 0 else np.nan,
        "cuentas_con_tasa": n_rate,
        "tasa_mezcla": rate,
        "over30_por_1000": PER * rate if n_rate > 0 else np.nan,
        "cuentas_sin_linea": float(n[~has_line].sum()),
        "cuentas_sin_tasa": float(n[~has_rate].sum()),
        "perfiles_sin_cuentas": float(total_profiles - len(evaluated)),
    }


def accounts_by(evaluated: pd.DataFrame, column: str, categories: List[str]) -> pd.Series:
    """Cuentas planeadas por categoría de `column` (todas las categorías, aunque sumen 0).

    El nivel de riesgo vacío cuenta como "Sin tasa".
    """
    values = evaluated[column].astype(object).where(evaluated[column].notna(), NO_RATE)
    return evaluated["cuentas_planeadas"].groupby(values).sum().reindex(categories, fill_value=0.0)


def excluded_profiles(evaluated: pd.DataFrame) -> pd.DataFrame:
    """Perfiles sin tasa, agrupados por estado y motivo, con sus cuentas planeadas."""
    out = with_accounts(evaluated)
    out = out[out["tasa_impago"].isna()]
    return (out.groupby(["estado", "motivo"], dropna=False)
               .agg(perfiles=("cuentas_planeadas", "size"), cuentas_planeadas=("cuentas_planeadas", "sum"))
               .reset_index())


def compare_mixes(scenarios: Dict[str, pd.DataFrame], limit: Optional[float] = None) -> pd.DataFrame:
    """Compara escenarios lado a lado: una fila por indicador y una columna por escenario.

    Parámetros:
        scenarios: {nombre: perfiles evaluados}. La primera es la referencia de la diferencia.
        limit: tasa máxima de la mezcla que da el usuario (fracción), opcional.
    Devuelve: Indicador + una columna por escenario + "Diferencia (<segundo> − <primero>)" si
    hay dos; con `limit`, una fila "Pasa el límite" (Sí, No o "Sin tasa").
    """
    names = list(scenarios)
    sums = {name: summarize_mix(df) for name, df in scenarios.items()}
    table = pd.DataFrame({"Indicador": list(SUMMARY_LABELS.values()),
                          **{name: [sums[name][k] for k in SUMMARY_LABELS] for name in names}})
    if len(names) == 2:
        table[f"Diferencia ({names[1]} − {names[0]})"] = table[names[1]] - table[names[0]]
    if limit is not None:
        row = {"Indicador": f"Pasa el límite de tasa ({limit:.2%})"}
        for name in names:
            r = sums[name]["tasa_mezcla"]
            row[name] = NO_RATE if not np.isfinite(r) else ("Sí" if r > limit else "No")
        if len(names) == 2:
            row[f"Diferencia ({names[1]} − {names[0]})"] = ""
        table = pd.concat([table.astype(object), pd.DataFrame([row])], ignore_index=True)
    return table


def level_table(scenarios: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Cuentas planeadas por nivel de riesgo y por confianza, por escenario (formato largo)."""
    rows = []
    for name, df in scenarios.items():
        for indicator, column, cats in (("Nivel de riesgo", "nivel_riesgo", RISK_LEVELS + [NO_RATE]),
                                        ("Confianza", "confianza", CONFIDENCE_LEVELS + [CONFIDENCE_NOT_APPLICABLE])):
            counts = accounts_by(df, column, cats)
            total = counts.sum()
            for category, value in counts.items():
                rows.append({"Escenario": name, "Indicador": indicator, "Categoría": category,
                             "Cuentas planeadas": float(value), "% de cuentas": 100 * value / total if total else np.nan})
    return pd.DataFrame(rows)


def mix_phrase(name: str, evaluated: pd.DataFrame, limit: Optional[float] = None) -> str:
    """Frase de lectura del escenario (plantilla, sin causalidad). Dice qué quedó fuera y por qué."""
    s = summarize_mix(evaluated)
    if s["perfiles"] == 0:
        return f"Escenario «{name}»: no queda ningún perfil."
    missing = s["perfiles_sin_cuentas"]
    profiles = f"{s['perfiles']:,.0f} " + ("perfil" if s["perfiles"] == 1 else "perfiles")
    if missing == s["perfiles"]:
        return f"Escenario «{name}»: {profiles}. No se puede calcular: ningún perfil trae cuentas planeadas."
    parts = [f"Escenario «{name}»: {s['cuentas_planeadas']:,.0f} cuentas planeadas en {profiles}."]
    if missing > 0:
        parts.append(f"{missing:,.0f} de ellos no " + ("trae" if missing == 1 else "traen") + " cuentas planeadas y no "
                     + ("entra" if missing == 1 else "entran") + " en las cifras.")
    if np.isfinite(s["credito_total"]):
        parts.append(f"Crédito total esperado de {s['credito_total']:,.0f}, con línea promedio de {s['linea_promedio']:,.0f}.")
    if np.isfinite(s["tasa_mezcla"]):
        parts.append(f"Tasa de impago esperada de la mezcla a 6 meses: {s['tasa_mezcla']:.1%}; de cada {PER:,} cuentas "
                     f"expuestas, alrededor de {s['over30_por_1000']:,.0f} en Over30.")
        if limit is not None:
            parts.append(f"{'Pasa' if s['tasa_mezcla'] > limit else 'No pasa'} el límite de {limit:.2%}.")
    else:
        why_not = ("las cuentas planeadas suman cero" if s["cuentas_planeadas"] == 0
                   else "ningún perfil con cuentas planeadas tiene tasa de impago")
        parts.append(f"No se puede estimar la tasa de la mezcla: {why_not}.")
    if s["cuentas_sin_tasa"] > 0:
        reasons = excluded_profiles(evaluated)
        why = ("todas por «" + reasons["estado"].iloc[0] + "»" if len(reasons) == 1
               else "; ".join(f"{r.cuentas_planeadas:,.0f} por «{r.estado}»" for r in reasons.itertuples()))
        covered = s["cuentas_con_tasa"] / s["cuentas_planeadas"]
        parts.append(f"{s['cuentas_sin_tasa']:,.0f} cuentas no tienen tasa ({why}) y quedan fuera de la tasa de la mezcla, "
                     f"que describe solo el {covered:.0%} de las cuentas planeadas.")
    return " ".join(parts)
