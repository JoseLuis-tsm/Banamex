# Propuesta de despliegue: servidor interno del banco

Cómo pasar la herramienta de una computadora a un **servidor dentro de la red del banco** que usen varias personas, sin que ningún dato salga del banco. Es una propuesta: describe qué hay que poner, qué hay que cambiar en el código antes de lanzarla y cómo operarla. La arquitectura actual está en [arquitectura.md](arquitectura.md). El [plan de escalabilidad](plan_escalabilidad.md) de Ernesto describe el camino con contenedores y varias copias; esta propuesta es la base sin Docker y mantiene el modelo de lenguaje dentro del banco.

---

## 1. Qué tiene que cumplir

| Requisito | De dónde viene |
|---|---|
| Ningún dato sale de la red del banco; sin servicios de terceros ni modelos en la nube | CLAUDE.md §4.3 y la propuesta técnica |
| El modelo de lenguaje corre en el servidor (Ollama con Llama 3.1 8B) | Propuesta técnica §6 |
| Solo la interfaz queda expuesta; la API y Ollama no se alcanzan desde la red | Criterio de despliegue, PLAN.md §5 |
| Cada persona entra con su cuenta del banco y solo ve sus propios lotes | Nuevo: hoy la herramienta es de un solo usuario |
| Los modelos se entrenan fuera de línea; el servidor solo infiere | CLAUDE.md §1 |
| Se puede instalar sin Docker; Docker es opcional | CLAUDE.md §4.4 |
| El rango de edad se revisa con la normativa antes de cualquier uso real | Propuesta técnica §7 y ficha de S3 |

---

## 2. Topología propuesta

```mermaid
flowchart LR
    subgraph RED["Red interna del banco"]
        U(["Personas del banco<br/>(navegador)"])
        SSO["Directorio del banco<br/>(SSO / Active Directory)"]

        subgraph SRV["Servidor de la herramienta"]
            direction LR
            PX["Proxy inverso<br/>HTTPS · puerto 443<br/>autenticación"]
            APP["Interfaz<br/>Streamlit<br/>127.0.0.1:8501"]
            API["API de inferencia<br/>FastAPI<br/>127.0.0.1:8000"]
            OLL["Ollama + Llama 3.1 8B<br/>127.0.0.1:11434<br/>GPU"]
            ART[("Paquete de artefactos<br/>solo lectura")]
            LOG[("Registros<br/>uso y auditoría")]
            HIST[("Historial y memoria<br/>del agente")]
        end

        BUILD["Equipo de construcción<br/>(entrenamiento fuera de línea)"]
    end

    U -- "HTTPS" --> PX
    PX -- "valida la sesión" --> SSO
    PX --> APP --> API
    API --> OLL
    API --> ART
    API --> LOG
    API --> HIST
    BUILD -- "paquete versionado<br/>con huella SHA-256" --> ART
```

- **Un solo punto de entrada:** el proxy inverso (por ejemplo nginx o IIS, según lo que ya use el banco) recibe HTTPS en el puerto 443, valida la sesión contra el directorio del banco y pasa la petición a la interfaz. La interfaz, la API y Ollama siguen escuchando solo en 127.0.0.1, como hoy.
- **Artefactos de solo lectura:** el servidor no entrena. Recibe un paquete construido fuera de línea (código en una etiqueta de git, binarios de los modelos, `data/processed/`, `reports/` y el índice de `data/chroma/`) y lo monta sin permiso de escritura.
- **Equipo de construcción:** donde se corre el pipeline (Fases 1 a 5) con los datos reales. Puede ser otra máquina o el mismo servidor en una ventana de mantenimiento; nunca la interfaz.
- **Dos ambientes:** *pruebas* (para validar cada paquete nuevo) y *producción*. Mismo diseño, distinto servidor.

---

## 3. Qué cambiar en el código antes de lanzarla

Hoy la herramienta está hecha para una persona en su computadora. Para varios usuarios hacen falta estos cambios. Ninguno cambia los modelos ni las cifras.

| # | Cambio | Por qué | Dónde |
|---|---|---|---|
| 1 | Separar los lotes y las conversaciones por usuario, y ponerles caducidad | Hoy los lotes evaluados viven en memoria, compartidos y sin límite, y el historial del asistente (`data/historial/`) lista las conversaciones de todos; con varias personas, una podría ver los lotes o las conversaciones de otra. | `src/evidence/batches.py`, `src/history/store.py`, `api/main.py` |
| 2 | Quitar el estado compartido entre peticiones (`last_ruled`) | Dos cálculos al mismo tiempo pueden cruzar fichas, lotes o reportes. | `src/serving/engine.py`, `api/backend.py`, `api/main.py` |
| 3 | Recibir la identidad del usuario del proxy y anotarla en un registro de auditoría | Saber quién consultó qué, sin guardar el contenido de los lotes. | `api/main.py`, `src/monitoring/usage.py` |
| 4 | Permitir que la interfaz se sirva detrás del proxy | Streamlit necesita su ruta base y saber que hay HTTPS delante. Los lanzadores ya obligan a 127.0.0.1, y eso se mantiene. | `scripts/04_app_api/run_app.py`, `configs/config.json` |
| 5 | Varias copias de la API, o una cola, si hay muchas personas a la vez | Hoy un proceso atiende todo; una predicción de 20,000 perfiles tarda segundos y bloquea a los demás. Cada copia carga los modelos en memoria. | Arranque de uvicorn |
| 6 | Recargar modelos sin reiniciar, o reiniciar en orden | La API carga los modelos al arrancar; activar una reserva hoy requiere reiniciarla. | `src/serving/engine.py` |
| 7 | Mensajes de error de la API siempre en español | Algunos errores de validación de FastAPI llegan en inglés. | `api/main.py` |

Los puntos 1, 2, 6 y 7 ya están en la lista de pendientes del cierre; los demás son nuevos para el despliegue.

---

## 4. Servidor recomendado

Lo medido en la computadora de desarrollo (pestaña **Desempeño › Sistema y uso** y `du`), con la base sintética:

| Pieza | Medido |
|---|---|
| API en memoria | entre 340 y 390 MB |
| Interfaz en memoria | unos 160 MB |
| Artefactos en disco (`models/`, `data/processed/`, `reports/`) | unos 560 MB |
| CSV de datos | 185 MB |

Llama 3.1 8B, en la versión que descarga Ollama, ocupa alrededor de 5 GB según su ficha en Ollama; no se midió aquí porque Ollama no está instalado en la computadora de desarrollo. En una GPU de 4 GB como la de desarrollo no cabría completo: parte correría en CPU y respondería más lento. Al instalarlo, la pestaña de desempeño dice cuánto ocupa y cuánto quedó en la GPU.

Propuesta inicial, a confirmar en el ambiente de pruebas con la misma pestaña de desempeño:

| Recurso | Propuesta | Por qué |
|---|---|---|
| GPU | NVIDIA con 8 GB o más | Para que Llama 3.1 8B quepa completo en la GPU. |
| RAM | 32 GB | El modelo de lenguaje, varias copias de la API y margen para lotes grandes. |
| CPU | 8 núcleos o más | Predicción por lotes, SHAP y varias personas a la vez. |
| Disco | 100 GB SSD | Paquetes de artefactos de varias versiones (para volver atrás), registros y el modelo de lenguaje. |
| Sistema | Windows Server (o Linux, previa prueba), con Python 3.10 | Hoy solo se ha corrido en Windows; el código es compatible con Python 3.10. |

Con datos reales el tamaño de `data/processed/` y de los lotes puede crecer; el ambiente de pruebas es donde se ajusta.

---

## 5. Cómo se lanza una versión

```mermaid
flowchart LR
    A["1. Construir<br/>pipeline Fases 1–5<br/>con los datos reales"] --> B["2. Empaquetar<br/>etiqueta de git + artefactos<br/>+ huellas SHA-256"]
    B --> C["3. Instalar en pruebas<br/>venv + lock.txt<br/>+ Ollama"]
    C --> D["4. Verificar<br/>restaurar modelos,<br/>pruebas de extremo a extremo,<br/>criterios de aceptación"]
    D -->|"todo cumple"| E["5. Pasar a producción<br/>y conservar la versión anterior"]
    D -->|"algo falla"| A
```

1. **Construir.** En el equipo de construcción, correr el pipeline completo con los datos reales. El conjunto de prueba se usa una sola vez; ahí también se miden por primera vez las reservas interpretables.
2. **Empaquetar.** Código en una etiqueta de git, más los binarios de los modelos, `data/processed/`, `reports/` y `data/chroma/`. Se anota la huella SHA-256 de cada archivo para comprobar que lo instalado es lo que se construyó.
3. **Instalar en pruebas.** `python -m venv`, `pip install -r requirements/lock.txt`, Ollama con `llama3.1:8b` y `nomic-embed-text` descargados una vez desde la red interna, y el paquete de artefactos.
4. **Verificar.** `scripts/04_app_api/01_restaurar_modelos_publicados.py` (los modelos son los publicados), `scripts/06_cierre/01_pruebas_extremo_a_extremo.py` (flujo completo) y `02_verificar_criterios.py` (criterios de aceptación). Una persona del área revisa la pestaña de desempeño.
5. **Pasar a producción.** Se cambia el paquete activo y se reinicia en orden (API y luego interfaz). La versión anterior se conserva para volver atrás.

---

## 6. Operación

| Tarea | Cómo |
|---|---|
| Vigilar el modelo | Pestaña **Monitoreo**. Al llegar las vintages nuevas, se vuelve a correr la Fase 4C en el equipo de construcción y se publica el paquete. |
| Vigilar el servidor | Pestaña **Desempeño › Sistema y uso**: CPU, RAM, GPU, modelo de lenguaje, tiempos de respuesta y errores. |
| Modelo marcado para reentrenar | Primero, activar una reserva (`scripts/02_modelos_prediccion/09_activar_modelo.py`, [modelos_reserva.md](modelos_reserva.md)) y lanzar el paquete. Después, reentrenar con los datos nuevos y lanzar una versión completa. |
| Volver atrás | Reactivar el paquete anterior (o `actual.json` anterior) y reiniciar. |
| Registros | `logs/uso_api.csv` rota solo al pasar de 20 MB (`uso.max_mb`). Se respalda junto con el registro de auditoría. |
| Respaldos | El paquete de cada versión publicada, los registros y el historial de conversaciones (`data/historial/`). Los datos crudos se quedan donde el banco los guarda. |

---

## 7. Seguridad

- **HTTPS y sesión del banco** en el proxy; nadie entra sin su cuenta.
- **Roles:** la vista ejecutiva y la avanzada se pueden asignar por grupo del directorio.
- **Nada sale del servidor:** sin llamadas a internet. Ollama y sus modelos se instalan desde un repositorio interno.
- **Registros sin contenido:** el registro de uso guarda la ruta, el tiempo y el código de cada petición, nunca los perfiles, los lotes ni las preguntas. El de auditoría agrega quién y cuándo.
- **Lo que la herramienta no hace** no cambia: no aprueba ni rechaza créditos, no predice clientes individuales y no afirma causas.
- **Rango de edad:** revisión con el área de cumplimiento antes de usarla con datos reales.

---

## 8. Riesgos

| Riesgo | Qué pasa | Cómo se controla |
|---|---|---|
| El modelo de lenguaje no cabe en la GPU | Respuestas del asistente lentas | GPU de 8 GB o más; si Ollama no responde, el asistente usa reglas y plantillas y sigue funcionando. |
| Muchas personas a la vez | Tiempos de respuesta altos | Varias copias de la API (cambio 5) y vigilar los tiempos en la pestaña de desempeño. |
| Datos reales distintos a la base sintética | Los modelos no cumplen sus criterios | El paso 4 del lanzamiento verifica los criterios antes de pasar a producción; las reservas quedan como respaldo. |
| Un paquete incompleto o alterado | Cifras que no corresponden | Huellas SHA-256 y verificación de modelos publicados antes de instalar. |
| Lotes de una persona visibles para otra | Fuga de información interna | Cambio 1: lotes por usuario. |
