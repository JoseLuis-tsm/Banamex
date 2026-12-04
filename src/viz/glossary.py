"""Glosario de la interfaz: definición breve, en español llano, de cada término que ve el usuario.

Lo usan los textos al pasar el cursor de las gráficas (hover_text) y la app (Fase 4, 4.5).
Las definiciones siguen al diccionario de datos y a docs/especificacion.md §7; no usan lenguaje causal.
"""

import textwrap
from typing import Dict, List

import pandas as pd

# Categorías, en el orden en que se muestran.
CATEGORIES: List[str] = ["Datos", "Resultados", "Estrategia", "Explicaciones", "Monitoreo"]

# Clave → (término como se muestra, categoría, definición).
GLOSSARY: Dict[str, tuple] = {
    # --- Datos: qué describe cada fila de la base ---
    "booking": ("Booking", "Datos",
                "Momento en que se abre la cuenta de la tarjeta."),
    "vintage": ("Vintage", "Datos",
                "Mes y año en que se abrieron las cuentas (por ejemplo, 202601 es enero de 2026)."),
    "mob": ("MOB (meses en libros)", "Datos",
            "Meses que han pasado desde que se abrió la cuenta. MOB 0 es el mes de apertura."),
    "perfil": ("Perfil", "Datos",
               "Grupo de cuentas con las mismas características: estrategia, segmento, producto, canal, "
               "rango de edad y rango de score."),
    "cohorte": ("Cohorte", "Datos",
                "Cuentas de un mismo perfil que se abrieron en el mismo mes (vintage)."),
    "segmento": ("Segmento", "Datos",
                 "Grupo de clientes al que pertenece la cuenta dentro de su estrategia de adquisición."),
    "score": ("Rango de score", "Datos",
              "Rango de la calificación de crédito del cliente al abrir la cuenta. Cada familia de "
              "estrategia usa sus propios rangos."),
    "cuentas_expuestas": ("Cuentas expuestas", "Datos",
                          "Cuentas que tienen saldo. Son la base sobre la que se mide la tasa de impago."),
    "over30": ("Over30", "Datos",
               "Cuentas con más de 30 días de atraso en su pago. Se cuentan de forma acumulada: "
               "todas las que han llegado a ese atraso hasta el mes que se observa."),
    "gcl": ("GCL (pérdida bruta)", "Datos",
            "Saldo de las cuentas que se dieron por perdidas, antes de restar lo recuperado."),
    "ncl": ("NCL (pérdida neta)", "Datos",
            "Pérdida bruta menos lo que se logró recuperar (NCL = GCL − recuperación)."),
    # --- Resultados: lo que estima la herramienta ---
    "linea": ("Línea promedio esperada", "Resultados",
              "Límite de crédito promedio que recibe una cuenta de este perfil al abrirse."),
    "monto_total": ("Monto total esperado", "Resultados",
                    "Crédito total que implica abrir el número de cuentas planeado: cuentas planeadas × "
                    "línea promedio esperada."),
    "tasa_impago": ("Tasa de impago esperada", "Resultados",
                    "Fracción estimada de cuentas que habrán llegado a Over30 a los 6 meses de abrirse, "
                    "medida sobre las cuentas expuestas."),
    "nivel_riesgo": ("Nivel de riesgo", "Resultados",
                     "Bajo, Medio, Alto o Crítico, según dónde cae la tasa de impago esperada entre las "
                     "tasas estimadas para las cuentas históricas. Crítico es el 5% más alto."),
    "alerta": ("Alerta de revisión", "Resultados",
               "Aviso para que una persona revise el perfil cuando su riesgo es Crítico. La herramienta no "
               "aprueba ni rechaza créditos."),
    "confianza": ("Confianza", "Resultados",
                  "Cuánta historia hay detrás de la estimación: Alta con 1,000 cuentas o más en perfiles "
                  "parecidos, Media de 200 a 999 y Baja con menos de 200."),
    "fuera_de_dominio": ("Fuera de dominio", "Resultados",
                         "Perfil con una combinación que el modelo no vio al entrenarse. En ese caso no se "
                         "da la estimación."),
    "no_evaluable": ("No evaluable en riesgo", "Resultados",
                     "Perfil del que todavía no hay 6 meses de historia, así que no se estima su tasa de "
                     "impago (por ejemplo, DARIA 2.0)."),
    # --- Estrategia ---
    "estrategia": ("Estrategia de adquisición", "Estrategia",
                   "Reglas con las que el banco decide a quién ofrecer la tarjeta y con qué línea."),
    "recalibration": ("Recalibration y Reca champ", "Estrategia",
                      "Familia de estrategias con la que se abrieron las cuentas desde 2024. Reca champ es "
                      "la versión que se compara contra DARIA."),
    "daria": ("DARIA", "Estrategia",
              "Familia de estrategias nueva que se prueba contra Reca champ, asignando cuentas al azar "
              "(versiones 1.6 y 2.0)."),
    "estrategia_sugerida": ("Estrategia sugerida", "Estrategia",
                            "La estrategia con menor tasa de impago para el perfil, solo cuando la diferencia "
                            "es clara. Es una sugerencia para el análisis, no una decisión."),
    "soporte_comun": ("Soporte común", "Estrategia",
                      "Perfiles que tienen cuentas en las dos estrategias que se comparan. Solo en ellos se "
                      "puede comparar."),
    "intervalo": ("Intervalo", "Estrategia",
                  "Rango de valores en el que se espera que esté la diferencia real. Si incluye el cero, "
                  "la diferencia no es clara."),
    # --- Explicaciones ---
    "contribucion": ("Contribución", "Explicaciones",
                     "Cuánto mueve una característica del perfil la estimación, hacia arriba o hacia abajo, "
                     "según el modelo."),
    "explicacion": ("Explicación del modelo", "Explicaciones",
                    "Describe cómo usa el modelo las características del perfil. No indica las razones "
                    "del impago."),
    "evidencia": ("Evidencia", "Explicaciones",
                  "Cifras y tablas ya calculadas sobre las que el asistente redacta sus respuestas."),
    # --- Monitoreo: si el modelo sigue funcionando ---
    "salud_modelo": ("Salud del modelo", "Monitoreo",
                     "Semáforo que dice si el modelo de impago sigue estimando bien con las vintages nuevas: "
                     "Estable, Revisar o Reentrenar."),
    "calibracion": ("Calibración", "Monitoreo",
                    "Qué tanto se parece la tasa de impago que se observó a la que estimó el modelo. Si la "
                    "razón observado/predicho es cercana a 1, el modelo está bien calibrado."),
    "cambio_mezcla": ("Cambio en la mezcla (PSI)", "Monitoreo",
                      "Mide qué tan distinta es la mezcla de cuentas de una vintage (producto, canal, edad y "
                      "score) respecto de la que usó el modelo para entrenarse. Menos de 0.10 es poco cambio."),
    "rango_estimacion": ("Rango de la estimación", "Monitoreo",
                         "Entre qué valores se movería la estimación si el modelo se hubiera entrenado con otras "
                         "vintages (del 5% al 95%). Mide qué tan estable es el modelo, no dónde caerá la tasa real."),
    "perfiles_raros": ("Perfiles raros", "Monitoreo",
                       "Cuentas con una combinación de estrategia, segmento, producto y canal que el modelo no "
                       "vio al entrenarse. Para ellas el modelo no da estimación."),
}

HOVER_WIDTH = 60  # caracteres por renglón en el texto al pasar el cursor


def _entry(key: str) -> tuple:
    """Entrada del glosario por clave (sin distinguir mayúsculas). KeyError si no existe."""
    k = key.strip().lower()
    if k not in GLOSSARY:
        raise KeyError(f"Término sin definición: {key!r}. Disponibles: {', '.join(sorted(GLOSSARY))}")
    return GLOSSARY[k]


def define(key: str) -> str:
    """Definición en español llano de un término del glosario."""
    return _entry(key)[2]


def hover_text(key: str, width: int = HOVER_WIDTH) -> str:
    """Texto para el hover de Plotly: término en negritas y definición partida en renglones (<br>)."""
    name, _, definition = _entry(key)
    return f"<b>{name}</b><br>" + "<br>".join(textwrap.wrap(definition, width))


def glossary_table() -> pd.DataFrame:
    """Glosario completo como tabla (término, categoría, definición), ordenado por categoría."""
    rows = [{"Término": name, "Categoría": cat, "Definición": definition, "Clave": key}
            for key, (name, cat, definition) in GLOSSARY.items()]
    table = pd.DataFrame(rows)
    table["_orden"] = table["Categoría"].map({c: i for i, c in enumerate(CATEGORIES)})
    return table.sort_values(["_orden"], kind="mergesort").drop(columns="_orden").reset_index(drop=True)
