# salary-mlops: de un modelo de MLflow a Kubernetes con monitoreo de drift

Clasificador que predice si un desarrollador gana **más que la mediana salarial de 2024 (USD 67.666/año)** a partir de la encuesta de Stack Overflow. El foco no es la exactitud del modelo sino la ingeniería que lo rodea: trazabilidad con MLflow, contenedor reproducible, despliegue con 3+ réplicas en Kubernetes y pruebas de data drift y concept drift.

| Pieza | Estado | Dónde mirar |
|---|---|---|
| Fase 1 · MLflow (experimentos, registry, alias) | ✅ | [`src/salary_model/`](src/salary_model) |
| Fase 2 · Docker | ✅ | [`Dockerfile`](Dockerfile), [`src/salary_api/`](src/salary_api) |
| Fase 3 · Kubernetes (3 réplicas, balanceo, autorreparación, escalado) | ✅ | [`k8s/`](k8s), [`docs/evidence/`](docs/evidence) |
| Sección 6 · Data drift y concept drift | ✅ | [`src/salary_monitoring/`](src/salary_monitoring), [`docs/drift/`](docs/drift) |
| Sección 7 · Web que consume la API en Kubernetes (extra) | ✅ | [`src/salary_api/static/`](src/salary_api/static), `http://$(minikube ip):30080/` |
| Arquitectura y decisiones | ✅ | [`docs/ARQUITECTURA.md`](docs/ARQUITECTURA.md) |

**Modelo desplegado:** `models:/salary-classifier@champion` → **versión 2**, run `155599b02f1c4ebdae21c0e98f794718` (regresión logística L2, C=10, accuracy 0.8288, ROC-AUC 0.9088).

## Camino rápido

Requisitos: Python 3.12 + [`uv`](https://docs.astral.sh/uv/), Docker, `minikube` y `kubectl`.

```bash
make install                 # entorno virtual + dependencias fijadas
make download-data           # encuestas 2024 y 2025 (~290 MB, no se versionan)
make prepare-data            # genera data/processed/ (ya incluido en el repo)
make mlflow                  # terminal aparte: servidor + UI en http://localhost:5000
make train                   # 8 runs con distintos hiperparámetros
make register                # registra 2 versiones: @champion y @challenger
make test                    # 82 tests
```

Despliegue y demostraciones:

```bash
make docker-build            # imagen salary-api:0.2.0
minikube start
make k8s-deploy              # carga la imagen y aplica k8s/
minikube service -n salary salary-api --url   # URL de la web (sección 7)
make k8s-demo                # las 4 demostraciones → docs/evidence/k8s-demo.log
make drift-check BATCH=same-origin   # VERDE, exit 0
make drift-check BATCH=injected      # ROJO,  exit 1
make drift-report            # gráfica de concept drift + registro en MLflow
```

> **Firewall:** si el host usa `ufw`, los pods necesitan llegar a MLflow en el puerto 5000:
> `sudo ufw allow from <subred-de-minikube> to any port 5000 proto tcp`
> (la subred sale de `docker network inspect minikube`).

## Estructura

| Ruta | Contenido |
|---|---|
| `src/salary_model/` | Preparación de datos, entrenamiento y registro en MLflow |
| `src/salary_api/` | API FastAPI que carga el modelo **por alias** desde el registry y sirve la web (`static/`) |
| `src/salary_monitoring/` | Detección de data drift, simulación de concept drift y reportes |
| `k8s/` | Namespace, ConfigMap, Deployment (3 réplicas) y Service NodePort |
| `scripts/` | Descarga de datos, servidor MLflow y script de demostración de K8s |
| `data/processed/` | Datos armonizados: referencia 2024 y producción 2025 |
| `docs/` | Arquitectura, evidencia de Kubernetes y reporte de drift |
| `tests/` | Tests de datos, entrenamiento, registry, API y drift |

## Reparto de trabajo

Proyecto individual: todos los componentes los construyó un solo integrante. El historial de commits por rama y PR es la evidencia.

| Integrante | Componentes | PRs |
|---|---|---|
| Rodolfo Rafael Wayar Tateishi (`rafaelwt`) | Datos, MLflow, API, Docker, Kubernetes, drift, documentación | [#1](https://github.com/rafaelwt/salary-mlops/pull/1) · [#2](https://github.com/rafaelwt/salary-mlops/pull/2) · [#3](https://github.com/rafaelwt/salary-mlops/pull/3) · [#4](https://github.com/rafaelwt/salary-mlops/pull/4) |

## Siguiente paso

Lee [`docs/ARQUITECTURA.md`](docs/ARQUITECTURA.md) para el porqué de cada decisión y el guion de la demo en vivo de MLflow.
