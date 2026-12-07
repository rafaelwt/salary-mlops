# salary-mlops

![Estado](https://img.shields.io/badge/estado-completo-brightgreen?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white&style=flat-square)
![MLflow](https://img.shields.io/badge/MLflow-3.18-0194E2?logo=mlflow&logoColor=white&style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white&style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white&style=flat-square)
![Docker](https://img.shields.io/badge/Docker-imagen_propia-2496ED?logo=docker&logoColor=white&style=flat-square)
![Kubernetes](https://img.shields.io/badge/Kubernetes-minikube-326CE5?logo=kubernetes&logoColor=white&style=flat-square)

Clasificador que predice si un desarrollador gana más que la mediana salarial de 2024 (USD 67.666/año), entrenado con la encuesta de Stack Overflow y servido en Kubernetes con trazabilidad completa en MLflow y monitoreo de drift.

## Tabla de contenidos

- [Acerca de](#acerca-de)
- [Funcionalidades](#funcionalidades)
- [Stack](#stack)
- [Arquitectura](#arquitectura)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Primeros pasos](#primeros-pasos)
- [Configuración](#configuración)
- [Comandos útiles](#comandos-útiles)
- [Despliegue](#despliegue)
- [Solución de problemas](#solución-de-problemas)
- [Documentación adicional](#documentación-adicional)
- [Reparto de trabajo](#reparto-de-trabajo)
- [Licencia](#licencia)

## Acerca de

Proyecto final de MLOps. El foco no es la exactitud del modelo sino el ciclo de vida que lo rodea: cada predicción se puede rastrear hasta el experimento que la produjo, el servicio corre con varias réplicas que se reparan solas y el sistema detecta cuándo cambian los datos o la relación entre entradas y salario.

- **Datos:** encuesta de Stack Overflow 2024 como referencia (14.190 desarrolladores) y 2025 como lote de "producción" (16.359).
- **Modelo:** regresión logística sobre 8 variables: años programando, experiencia laboral, país, educación, modalidad, tamaño de empresa, edad y uso de IA.
- **Modelo desplegado:** `models:/salary-classifier@champion` → versión **2**, run `155599b02f1c4ebdae21c0e98f794718` (accuracy 0.8288, ROC-AUC 0.9088).

## Funcionalidades

| Funcionalidad | Descripción |
|---|---|
| Experimentos en MLflow | 8 runs con distintos hiperparámetros; cada uno registra parámetros, métricas y modelo |
| Registry con alias | Dos versiones registradas: `@champion` (en producción) y `@challenger` |
| API de predicción | Carga el modelo **por alias** al arrancar; responde probabilidad, aporte de cada variable y qué pod atendió |
| Despliegue en Kubernetes | 3 réplicas con balanceo, autorreparación, escalado y probes de salud |
| Data drift | Detecta cambios en las entradas con Kolmogorov-Smirnov y PSI; termina con error si hay drift |
| Concept drift | Simula un cambio en la relación entrada-salida y dispara una alarma de reentrenamiento |
| Interfaz web | Consume la API desplegada en Kubernetes y muestra el reparto de tráfico entre pods |

## Stack

| Capa | Tecnología |
|---|---|
| Lenguaje | Python 3.12 |
| Experimentos y registry | MLflow 3.18.0 (servidor con SQLite); la imagen usa `mlflow-skinny` 3.18.0 |
| Modelo | scikit-learn 1.9.1, pandas 3.1.2, numpy 2.5.5, skops 0.16.0 |
| API | FastAPI 0.165.2, uvicorn 0.55.0 |
| Monitoreo | scipy 1.18.1, matplotlib 3.11.2 |
| Tests | pytest 9.2.0 |
| Contenedor | Docker, imagen base `python:3.12-slim` |
| Orquestación | Kubernetes sobre minikube |
| Interfaz web | HTML, CSS y JavaScript sin frameworks |

Fuentes de verdad: [`requirements.txt`](requirements.txt), [`requirements-api.txt`](requirements-api.txt) y [`Dockerfile`](Dockerfile).

## Arquitectura

```mermaid
graph LR
    DATA[(Encuesta SO<br/>2024 / 2025)] --> TRAIN[Entrenamiento]
    TRAIN --> MLF[(MLflow<br/>tracking + registry)]
    MON[Monitoreo de drift] --> MLF
    USER([Navegador]) --> SVC[Service NodePort]
    subgraph K8s[Kubernetes · namespace salary]
        SVC --> P1[pod 1]
        SVC --> P2[pod 2]
        SVC --> P3[pod 3]
    end
    P1 & P2 & P3 -- "models:/salary-classifier@champion" --> MLF
```

Los pods no llevan el modelo dentro de la imagen: al arrancar le piden a MLflow la versión con alias `@champion`. Cambiar de modelo es mover el alias y reiniciar los pods. Las decisiones y su porqué están en [`docs/ARQUITECTURA.md`](docs/ARQUITECTURA.md).

## Estructura del proyecto

```text
src/
├── salary_model/       # Preparación de datos, entrenamiento y registro en MLflow
├── salary_api/         # API FastAPI y la interfaz web (static/)
└── salary_monitoring/  # Data drift, concept drift y reportes
k8s/                    # Namespace, ConfigMap, Deployment y Service
scripts/                # Descarga de datos, servidor MLflow y demo de Kubernetes
data/processed/         # Datos armonizados (los crudos no se versionan)
docs/                   # Arquitectura, reporte de drift y evidencias
tests/                  # Tests de datos, entrenamiento, registry, API y drift
```

## Primeros pasos

### Requisitos

- Python 3.12 y [uv](https://docs.astral.sh/uv/)
- Docker
- minikube y kubectl
- `make`

### Inicio rápido

```bash
git clone https://github.com/rafaelwt/salary-mlops.git
cd salary-mlops
make up
```

`make up` instala las dependencias, levanta MLflow en segundo plano, entrena y registra el modelo, arranca minikube, construye la imagen y despliega en Kubernetes. Al final imprime las URLs de la web, Swagger y MLflow. Desde cero tarda alrededor de un minuto; si se vuelve a ejecutar, salta lo que ya está hecho. `make down` borra el despliegue y detiene el MLflow que levantó.

En un entorno nuevo los run IDs serán distintos de los documentados; las métricas son las mismas porque el entrenamiento usa una semilla fija.

### Paso a paso

```bash
make install          # crea .venv e instala las dependencias fijadas
make test             # todos los tests deben pasar
```

Los datos procesados ya están en `data/processed/`. Para regenerarlos desde cero: `make download-data` (~290 MB) y `make prepare-data`.

#### Entrenar y registrar

```bash
make mlflow           # en otra terminal; queda corriendo en http://localhost:5000
make train            # 8 runs en el experimento salary-classifier
make register         # versión 1 → @challenger, versión 2 → @champion
```

#### Desplegar

```bash
minikube start
make docker-build
make k8s-deploy
minikube service -n salary salary-api --url
```

### Verificar

- `kubectl -n salary get pods` muestra 3 pods `Running` y `1/1`.
- `<url>/health` responde `{"status":"ok"}`.
- `<url>/api/model` devuelve `"alias": "champion"` y `"version": "2"`.
- `<url>` en el navegador abre la interfaz web.

## Configuración

No hay archivo `.env`: la API lee variables de entorno, con valores por defecto en el [`Dockerfile`](Dockerfile) y el [ConfigMap](k8s/configmap.yaml).

| Variable | Descripción | Obligatoria | Ejemplo |
|---|---|---|---|
| `MLFLOW_TRACKING_URI` | Servidor de MLflow del que se lee y al que se escribe | No (por defecto `http://localhost:5000`) | `http://host.minikube.internal:5000` |
| `MODEL_NAME` | Modelo registrado que sirve la API | No | `salary-classifier` |
| `MODEL_ALIAS` | Alias de la versión que sirve la API | No | `champion` |
| `MLFLOW_HTTP_REQUEST_TIMEOUT` | Segundos de espera por cada petición a MLflow | No | `10` |
| `MLFLOW_HTTP_REQUEST_MAX_RETRIES` | Reintentos ante fallos de MLflow | No | `3` |
| `MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR` | Factor de espera creciente entre reintentos | No | `1` |
| `POD_NAME` | Nombre del pod que se informa en cada respuesta; Kubernetes lo inyecta | No (por defecto, el hostname) | `salary-api-68969cbf98-qzbrj` |
| `MLFLOW_DISABLE_AGENT_HINT` | Silencia el aviso de MLflow sobre agentes en la consola | No | `1` |
| `MLFLOW_PORT` | Puerto del servidor que levanta `make mlflow` | No | `5000` |
| `NO_COLOR` | Si está definida, `make drift-check` imprime sin colores | No | `1` |

Variables de `make`: `IMAGE` (por defecto `salary-api:0.3.0`), `API_PORT` (`8000`) y `BATCH` (`production-2025`).

## Comandos útiles

| Comando | Qué hace |
|---|---|
| `make up` | Levanta todo desde cero: MLflow, entrenamiento, registro y despliegue en Kubernetes |
| `make down` | Borra el despliegue y detiene el MLflow levantado por `make up` |
| `make test` | Ejecuta todos los tests |
| `make api` | Levanta la API localmente en `API_PORT` |
| `make docker-build` | Construye la imagen `salary-api` |
| `make docker-run` | Ejecuta la imagen apuntando al MLflow local |
| `make k8s-deploy` | Carga la imagen en minikube, aplica `k8s/` y espera el rollout |
| `make k8s-demo` | Corre las 4 demostraciones de Kubernetes y guarda el registro |
| `make drift-check BATCH=same-origin` | Datos del mismo origen → GREEN, exit 0 |
| `make drift-check BATCH=injected` | Drift inyectado a propósito → RED, exit 1 |
| `make drift-check BATCH=production-2025` | Encuesta 2025 real → RED, exit 1 |
| `make drift-report` | Gráfica de concept drift, reporte en `docs/drift/` y métricas en MLflow |

## Despliegue

Despliegue manual en minikube con `make k8s-deploy`. Para servir otra versión del modelo no hace falta reconstruir la imagen:

```bash
# mover el alias (también desde la UI de MLflow: Models → salary-classifier → Aliases)
.venv/bin/python -c "from mlflow import MlflowClient; MlflowClient('http://localhost:5000').set_registered_model_alias('salary-classifier', 'champion', '1')"
kubectl -n salary rollout restart deployment/salary-api
```

Cada pod vuelve a pedir `@champion` al arrancar. El Deployment usa `maxUnavailable: 0`, así que nunca quedan menos de 3 réplicas listas durante el cambio.

## Solución de problemas

#### `make: *** No rule to make target 'drift-check'.  Stop.`
- **Síntoma:** cualquier `make <target>` falla con `No rule to make target`.
- **Causa:** el comando se ejecutó fuera de la carpeta del proyecto; `make` busca el `Makefile` en la carpeta actual.
- **Solución:** entrar a la carpeta del repositorio y repetir el comando.

#### Pods en `CrashLoopBackOff` o que nunca llegan a `1/1`
- **Síntoma:** `kubectl -n salary get pods` muestra reinicios; los logs indican que no se pudo conectar a MLflow.
- **Causa:** el servidor de MLflow no está corriendo, o el firewall del host bloquea el puerto 5000 desde la red de minikube.
- **Solución:** levantar `make mlflow`. Si el host usa `ufw`, permitir la subred de minikube (sale de `docker network inspect minikube`): `sudo ufw allow from <subred-de-minikube> to any port 5000 proto tcp`.

#### `[Errno 98] error while attempting to bind on address ('127.0.0.1', 8000): address already in use`
- **Síntoma:** `make api` no arranca.
- **Causa:** otro proceso ya usa el puerto 8000.
- **Solución:** usar otro puerto: `make api API_PORT=8010`.

#### Un pod nuevo no recibe tráfico justo después de escalar
- **Síntoma:** tras `kubectl scale`, el pod figura `1/1` pero no aparece en las respuestas.
- **Causa:** kube-proxy tarda unos segundos en actualizar sus reglas.
- **Solución:** esperar unos 10 segundos antes de medir el reparto.

#### Todas las peticiones de un cliente propio caen en el mismo pod
- **Síntoma:** al enviar varias peticiones seguidas, todas las atiende uno o dos pods.
- **Causa:** Kubernetes balancea **por conexión TCP** y los clientes HTTP reutilizan la conexión (keep-alive).
- **Solución:** `/api/predict` responde con `Connection: close`; un cliente propio debe abrir una conexión nueva por petición para ver el reparto.

## Documentación adicional

- [Arquitectura y decisiones](docs/ARQUITECTURA.md): el porqué de cada decisión, drift, retraso de etiquetas, limitaciones y evidencias.
- [Reporte de drift](docs/drift/drift_report.md), [gráfica de concept drift](docs/drift/concept_drift.png) y [data drift frente a concept drift](docs/drift/data_vs_concept_drift.png).
- [Evidencias](docs/evidence/): capturas de MLflow, Kubernetes, drift y la web, más el registro de las demostraciones.
- API: documentación interactiva en `<url>/docs`, generada por FastAPI.

## Reparto de trabajo

Proyecto individual. El historial de commits y los PRs por fase son la evidencia.

| Integrante | Componentes | PRs |
|---|---|---|
| Rodolfo Rafael Wayar Tateishi (`rafaelwt`) | Datos, MLflow, API, Docker, Kubernetes, drift, interfaz web y documentación | [#1](https://github.com/rafaelwt/salary-mlops/pull/1) · [#2](https://github.com/rafaelwt/salary-mlops/pull/2) · [#3](https://github.com/rafaelwt/salary-mlops/pull/3) · [#4](https://github.com/rafaelwt/salary-mlops/pull/4) · [#5](https://github.com/rafaelwt/salary-mlops/pull/5) · [#6](https://github.com/rafaelwt/salary-mlops/pull/6) |

## Licencia

Proyecto académico. Los datos provienen de la [Stack Overflow Developer Survey](https://survey.stackoverflow.co/); su uso se rige por los términos publicados en ese sitio.
