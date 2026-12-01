# Cómo trabaja el equipo

Reglas para quien modifique el repositorio. Para instalar y usar el proyecto basta el [README](../README.md); el plan de trabajo y los criterios de cada fase están en [PLAN.md](../PLAN.md), y las reglas completas del proyecto en [CLAUDE.md](../CLAUDE.md) (también son el contexto que usa el asistente de programación Claude Code).

---

## 1. Quién mantiene qué

El proyecto tiene dos frentes que avanzan en paralelo y se comunican **solo por contratos** ([docs/contratos/](contratos/)). Cada frente decide dentro de lo suyo; lo que choque al unir los trabajos se resuelve en ese momento. El reparto es para no tropezarse, no una prohibición: cualquiera puede trabajar en lo de la otra persona si avisa y lo anota en la [bitácora](bitacora.md). Cada fase tiene un responsable, que decide sobre ella (la 4 es compartida).

| Frente | Responsable | Carpetas |
|---|---|---|
| Fases 0 a 4C: datos, modelos (S1–S4), consistencia, explicabilidad, interpretabilidad, monitoreo y planeación | Luis | `scripts/01`–`03`, `04b`, `04c`; `src/data` (salvo `profiles.py` y `upload.py`), `features`, `models`, `strategy`, `consistency`, `explain`, `viz`, `export`, `monitoring`; `data/contracts`; `models/` |
| De la Fase 5 en adelante: evidencia (C1–C7), RAG, asistente y cierre; inferencia para la API y la app | Ernesto | `scripts/05a`, `05b`, `06`; `src/evidence`, `assistant`, `rag`, `serving`, y `profiles.py` y `upload.py` de `src/data`; `data/mock`, `eval`, `knowledge`, `chroma` |
| App y API (Fase 4, hechas por Ernesto), contratos, documentación y configuración | Ambos | `api/`, `app/`, `scripts/04_app_api`; `docs/`, `README.md`, `PLAN.md`, `CLAUDE.md`, `requirements/`, `configs/`, `src/utils`, pruebas de contrato |

La evidencia es real (`evidence_mode = "real"` en `configs/config.json`). Los ejemplos simulados de `data/mock/` siguen disponibles con `"mock"`.

---

## 2. Flujo de trabajo en git

1. Antes de empezar: `git switch main`, `git pull` y anotar la tarea en la [bitácora](bitacora.md).
2. Una rama por tarea o fase, con el nombre de quien la hace: `git switch -c luis/fase-1-datos`.
3. Un commit por tarea terminada, en español e imperativo (`Agrega validación del contrato de datos`). Antes de cada commit:
   - el cambio pasa la **revisión de cambios** ([PLAN.md](../PLAN.md) §2): claro, documentado, sencillo, ordenado, probado y consistente;
   - se revisa `git status` y se agregan archivos por nombre, nunca `git add .` a ciegas.
4. Se sube la rama y se abre un *pull request*; la otra persona lo revisa y lo integra a `main`. Nadie trabaja directo en `main`.

**Qué no se sube nunca** (el `.gitignore` ya lo excluye):
- `data/raw/` (incluido el CSV de datos), `data/processed/` y `data/chroma/`;
- `reports/` y `scratch/`;
- los binarios de `models/` (solo se versionan `metadata.json` y `actual.json`);
- `.venv/` y `.claude/settings.local.json`.

**Comandos prohibidos** (pueden borrar trabajo o reescribir historial): `git reset --hard`; cualquier `git push --force`, `-f` o `--force-with-lease`; `git clean -fd`; `git checkout -- .` y `git restore .` sobre cambios sin guardar; `git rebase` de ramas ya subidas y `git filter-branch`. Claude Code los tiene bloqueados en `.claude/settings.json`. Casi siempre hay una salida segura: `git stash`, `git revert` o una rama nueva.

---

## 3. Convenciones

| Qué | Convención | Ejemplo |
|---|---|---|
| Python | 3.10 o superior, sin nada que exija 3.11; solo las librerías de `requirements/` | — |
| Scripts | `scripts/<NN>_<fase>/<NN>_<nombre>.py`, nombre en español; se corren completos desde la raíz | `scripts/01_datos/02_validacion_contrato.py` |
| Funciones y variables | Inglés, `snake_case`; comentarios y docstrings en español (primero qué hace, luego por qué; las fórmulas traducidas a código) | `load_config()`, `get_evidence()` |
| Pruebas | Toda función que se use en más de un script tiene su prueba en `tests/` (`pytest`) | `tests/test_monitoring_health.py` |
| Ramas | `<persona>/<tarea>` | `luis/fase-3-estrategia-shap` |
| Modelos | `models/<salida>/<salida>-<hash>/` con `modelo.*` y `metadata.json`; `actual.json` apunta a la vigente | `models/s3/s3-e212982330/` |
| Formatos | Tablas en CSV, parámetros en JSON, gráficas en HTML (Plotly); todo en UTF-8, sin excepciones | `reports/01_datos/validacion.csv` |
| Aleatoriedad | Semilla 42; XGBoost y Optuna la reciben como parámetro | — |
| Documentación | Sin fechas ni duraciones de calendario: el avance se mide por tareas terminadas | — |

**Script nuevo:** copia `scripts/_plantilla.py` a `scripts/<fase>/NN_nombre.py` y rellénalo (docstring con objetivo, entradas, salidas, cómo correrlo y "listo cuando"; secciones numeradas; `main()`; gráficas en funciones aparte). `run_fase.py` ignora los archivos que empiezan con `_`. Al terminar, súmalo a [docs/pipeline.md](pipeline.md).

**Pruebas personales:** van en `scratch/<persona>/`, que no se sube a git.
