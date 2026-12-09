# Arquitectura y decisiones

El servicio en Kubernetes no lleva el modelo adentro: al arrancar le pide a MLflow la versión marcada como `@champion` y la sirve. Eso hace que **cada predicción sea trazable hasta el experimento exacto que la produjo**, y que cambiar de modelo sea mover un alias, no reconstruir una imagen.

## Modelo en producción

| Dato | Valor |
|---|---|
| Referencia que consume el servicio | `models:/salary-classifier@champion` |
| Versión del registry | **2** |
| Run de MLflow | **`155599b02f1c4ebdae21c0e98f794718`** (`logreg-l2-C10.0`) |
| Experimento | `salary-classifier` |
| Métricas (test 2024) | accuracy 0.8288 · ROC-AUC 0.9088 · F1 0.8248 |
| Segunda versión | **1** → `@challenger`, run `a006b05dfa5643e59d7e13ef8acda569` (`logreg-l1-C1.0`, accuracy 0.8288, ROC-AUC 0.9083) |

Cómo verificarlo en vivo: `curl http://$(minikube ip):30080/api/model` devuelve versión, run y métricas del modelo que está respondiendo.

## Vista general

```mermaid
flowchart LR
    subgraph Host["Máquina local"]
        DATA[("Encuesta SO<br/>2024 / 2025")] --> PREP["data_preparation"]
        PREP --> TRAIN["training<br/>8 runs"]
        TRAIN --> MLF[("MLflow<br/>tracking + registry<br/>:5000")]
        REG["registry<br/>@champion / @challenger"] --> MLF
        DRIFT["drift_report<br/>drift-check"] --> MLF
    end
    subgraph K8s["minikube · namespace salary"]
        SVC["Service<br/>NodePort 30080"] --> P1["pod 1"]
        SVC --> P2["pod 2"]
        SVC --> P3["pod 3"]
    end
    P1 & P2 & P3 -- "models:/salary-classifier@champion<br/>host.minikube.internal:5000" --> MLF
    USER(["Cliente / UI"]) --> SVC
```

## Fase 1 · Modelo y MLflow

| Tema | Decisión | Por qué |
|---|---|---|
| Problema | Clasificación binaria: salario > mediana 2024 | Clases 50/50 (accuracy no engaña) y robusto a salarios absurdos de la encuesta |
| Modelo | Regresión logística (pipeline sklearn) | Pedido del curso; interpretable (coeficientes → explicación de cada predicción) |
| Datos | 14.190 filas 2024 (referencia) · 16.359 filas 2025 (producción) | Solo desarrolladores profesionales empleados con salario entre 1.000 y 1.000.000 USD |
| Variables | 2 numéricas + 6 categóricas | `years_coding`, `work_experience`, `country`, `education`, `remote_work`, `org_size`, `age`, `ai_usage` |
| Armonización | Respuestas de 2024 y 2025 unificadas | La encuesta cambió la redacción (p. ej. `AISelect` pasó de "Yes" a "Yes, daily/weekly…") |
| Umbral | USD 67.666 **fijo** (`data/processed/metadata.json`) | Si se recalculara cada año, nunca veríamos el cambio en los salarios |
| Reproducibilidad | Semilla 42, split 80/20 **estratificado** | Misma proporción de clases en train y test |
| Hiperparámetros | `C ∈ {0.01, 0.1, 1, 10}` × `l1_ratio ∈ {0 (L2), 1 (L1)}` = 8 runs | `penalty` está deprecado en scikit-learn 1.8 |
| Selección | Mayor accuracy; **desempate por ROC-AUC** | Los dos mejores runs empataron en 0.8288 |
| Versionado | Alias (`@champion`, `@challenger`), no stages | MLflow 3 reemplazó los stages por alias |

## Fase 2 · Docker

| Tema | Decisión | Por qué |
|---|---|---|
| Versiones de la imagen | `salary-api:0.1.0` (fase 3: solo la API) · `salary-api:0.2.0` (API + interfaz web, sección 7) · `salary-api:0.3.0` (interfaz con temas, selects con el tema y paquetes por petición) | Las capturas de Kubernetes se tomaron con `0.1.0`; el despliegue actual usa `0.3.0`. El modelo es el mismo en todas porque se lee del registry |
| Base | `python:3.12-slim` | Imagen oficial mínima; misma versión de Python que el entrenamiento |
| Dependencias | `requirements-api.txt` con versiones fijas, incluida `mlflow-skinny==3.18.0` | El cliente de MLflow sin servidor ni UI: misma versión que entrenó, imagen más chica |
| Modelo | **No se copia a la imagen**; se descarga del registry al arrancar | Cumple "consumir por referencia" y permite cambiar de versión sin reconstruir |
| Fallar rápido | `MLFLOW_HTTP_REQUEST_TIMEOUT=10`, `MAX_RETRIES=3` | Sin esto, si MLflow no responde el contenedor se cuelga minutos; así falla en ~50 s y Kubernetes lo reinicia |
| Seguridad | Usuario sin privilegios (`appuser`) | Un contenedor comprometido no es root |

## Fase 3 · Kubernetes

| Tema | Decisión | Por qué |
|---|---|---|
| Réplicas | 3, `maxUnavailable: 0` | Una actualización nunca baja de 3 pods listos |
| Exposición | `NodePort 30080` | `kubectl port-forward` se engancha a un solo pod y no demuestra balanceo |
| Configuración | ConfigMap (`MLFLOW_TRACKING_URI`, nombre y alias del modelo) | Misma imagen, otro entorno o modelo cambiando solo configuración |
| Identidad del pod | `POD_NAME` por *Downward API* | Cada respuesta dice qué pod atendió |
| Probes | startup (≤ 2 min) · readiness · liveness sobre `/health` | Startup: ¿cargó el modelo? · Readiness: ¿recibe tráfico? · Liveness: ¿sigue vivo? |
| Recursos | requests 100m/256Mi · limits 500m/512Mi | El scheduler sabe cuánto reservar; una fuga de memoria no tumba el nodo |

**Evidencia** ([`docs/evidence/`](evidence)): réplicas en Running, tráfico repartido, autorreparación con 60/60 respuestas 200 mientras se borra un pod, y escalado 3 → 5 → 3. Registro completo en `k8s-demo.log`.

**Hallazgo:** justo después de escalar, el pod nuevo figura "listo" pero no recibe tráfico durante unos segundos, mientras kube-proxy actualiza sus reglas.

### Cómo desplegar otra versión del modelo

```bash
# 1. Mover el alias (o desde la UI: Models → salary-classifier → versión → Aliases)
python -c "from mlflow import MlflowClient; MlflowClient('http://localhost:5000').set_registered_model_alias('salary-classifier', 'champion', '1')"
# 2. Reiniciar los pods: cada uno vuelve a pedir @champion al arrancar
kubectl -n salary rollout restart deployment/salary-api
```

## Sección 6 · Drift

Reporte completo: [`docs/drift/drift_report.md`](drift/drift_report.md).

### 6.1 Data drift

| Tipo | Prueba | Umbral de alerta | De dónde sale |
|---|---|---|---|
| Numérica | Kolmogorov-Smirnov | p < 0.00625 **y** D ≥ 0.10 | 0.05 / 8 variables (Bonferroni). D ≥ 0.10 porque con ~15.000 filas el p-valor marca diferencias insignificantes |
| Categórica | PSI | 0.10 vigilar · 0.25 alerta | Convención de la industria de scoring crediticio; categorías < 1% agrupadas para no medir ruido |

Chi² se reporta pero **no decide**: con datos del mismo origen dio p = 0.014 (falsa alarma) y en 2025 marcó como distinto un cambio con PSI 0.006.

| Lote | Resultado |
|---|---|
| Mismo origen (test 2024) | 🟢 VERDE |
| Drift inyectado | 🔴 ROJO |
| Encuesta 2025 real | 🔴 ROJO: `ai_usage` (PSI 0.32), `years_coding` (D 0.13), `work_experience` (D 0.10) |

### 6.2 Concept drift

![Accuracy por lote](drift/concept_drift.png)

- **2025 real: hay data drift pero no concept drift.** La accuracy por lote se mantiene en 0.80–0.86. Las entradas cambiaron; la relación entrada → salario, no.
- **Simulación:** inflación salarial de 8% por lote desde el lote 6, con las entradas idénticas y el umbral fijo → cambia la regla que genera la etiqueta.

![Data drift frente a concept drift](drift/data_vs_concept_drift.png)

Cada punto es un desarrollador: la posición horizontal es la probabilidad que da el modelo (depende solo del perfil) y la vertical, su salario real. Con data drift (izquierda) llegan perfiles distintos, pero los puntos siguen en las zonas donde el modelo acierta. Con concept drift (derecha) los mismos perfiles quedan en el mismo lugar horizontal, pero suben de salario. Las flechas muestran solo a quienes cruzan el umbral: en rojo, los 31 que pasan de acierto a error porque el modelo sigue prediciendo salario bajo; en azul, los 18 que pasan de error a acierto. El balance neto baja la accuracy del 80 % al 75 %.
- **Criterio de reentrenamiento:** accuracy < baseline − 0.05 durante **3 lotes consecutivos** de 500. Con 500 filas el error estándar es ≈ 0.017, así que 0.05 son unos 3 errores estándar; 3 lotes seguidos evitan reaccionar a uno ruidoso. Resultado: alarma en el **lote 11**.

### Retraso de etiquetas

La etiqueta (el salario real) llega con la encuesta siguiente: **un año después**. El panel inferior de la gráfica muestra el problema: mientras la tasa real de salarios altos sube del 50% al 77%, la tasa que predice el modelo sigue plana. Ante un concept drift puro, las señales sin etiquetas no ven nada.

Mientras tanto, el equipo:

1. Vigila lo disponible al instante: data drift de las entradas y distribución de las predicciones.
2. Consigue pocas etiquetas rápido: una mini-encuesta trimestral o salarios publicados en ofertas de empleo como etiqueta aproximada.
3. Trata un data drift en ROJO como motivo de **investigación**, no de reentrenamiento automático (2025 lo demuestra).
4. Reentrena cuando llega la encuesta anual, registra el modelo nuevo como `@challenger` y solo mueve `@champion` si lo supera.

## Sección 7 · Web (puntos extra)

La página la sirve **la misma API que corre en los pods** (`GET /` + `/static/`), así que cada clic pasa por el Service de Kubernetes: no existe un proceso local que la sirva.

| Tema | Decisión | Por qué |
|---|---|---|
| Stack | HTML + CSS + JavaScript sin frameworks ni CDN | Cero dependencias nuevas; la imagen sigue siendo una sola |
| Rutas | Solo relativas (`/api/model`, `/api/predict`) | Funciona igual por NodePort, Ingress o `minikube service` |
| Paneles | Perfil · Predicción (pod que respondió) · Por qué (aporte por variable) · Clúster (50 peticiones repartidas) | Muestra trazabilidad del modelo y balanceo entre réplicas |
| Balanceo visible | `/api/predict` responde con `Connection: close` | kube-proxy balancea **por conexión**: con keep-alive el navegador mandaría todo a 1-2 pods |
| Accesibilidad | Texto ≥ 7:1 (AAA), bordes ≥ 3:1, ▲/▼ además del color, objetivos de 44 px, animaciones pausables y `prefers-reduced-motion` | WCAG 2.1 / 2.2 |
| Seguridad | Los datos de la API se insertan con `textContent` | Sin inyección de HTML |

## Limitaciones conocidas

| Limitación | Impacto | Mitigación posible |
|---|---|---|
| MLflow corre en el host con SQLite | Si el host se apaga, pods nuevos no pueden arrancar (los que ya corren siguen sirviendo) | MLflow en el clúster con base de datos y almacenamiento persistente |
| Accuracy 0.83 | El salario depende de factores que la encuesta no mide | Fuera del alcance: el proyecto evalúa la ingeniería |
| `uses_ai` resta probabilidad | Es correlación: en 2024 los que más usaban IA eran más jóvenes | Explicarlo, no interpretarlo como causa |

## Evidencias

| Sección | Qué demuestra | Archivo |
|---|---|---|
| 3 · MLflow | 8 runs ordenados por accuracy, con versiones del registry enlazadas | [`mlflow-1-runs.png`](evidence/mlflow-1-runs.png) |
| 3 · MLflow | Comparación de los 3 mejores runs | [`mlflow-2-compare.png`](evidence/mlflow-2-compare.png) |
| 3 · MLflow | Registry: v2 `@champion`, v1 `@challenger`, cada una con su `run_id` | [`mlflow-3-registry.png`](evidence/mlflow-3-registry.png) |
| 5 · Kubernetes | 3 réplicas en Running | [`k8s-1-replicas.png`](evidence/k8s-1-replicas.png) |
| 5 · Kubernetes | Tráfico repartido entre réplicas | [`k8s-2-trafico.png`](evidence/k8s-2-trafico.png) |
| 5 · Kubernetes | Autorreparación al borrar un pod | [`k8s-3-autorreparacion.png`](evidence/k8s-3-autorreparacion.png) |
| 5 · Kubernetes | Escalado a 5 y vuelta a 3 | [`k8s-4-escalado-5.png`](evidence/k8s-4-escalado-5.png) · [`k8s-4-escalado-3.png`](evidence/k8s-4-escalado-3.png) |
| 5 · Kubernetes | Registro completo de las 4 demostraciones | [`k8s-demo.log`](evidence/k8s-demo.log) |
| 6.1 · Data drift | Mismo origen → GREEN (exit 0) | [`drift-1-verde.png`](evidence/drift-1-verde.png) |
| 6.1 · Data drift | Drift inyectado a propósito → RED (exit 1) | [`drift-3-rojo-injected.png`](evidence/drift-3-rojo-injected.png) |
| 6.1 · Data drift | Encuesta 2025 → RED (exit 1) | [`drift-2-rojo-2025.png`](evidence/drift-2-rojo-2025.png) |
| 6.2 · Concept drift | Accuracy por lote, umbral y alarma | [`concept_drift.png`](drift/concept_drift.png) |
| 6.2 · Concept drift | Data drift frente a concept drift, punto por punto | [`data_vs_concept_drift.png`](drift/data_vs_concept_drift.png) |
| 7 · Web | Predicción servida por un pod, con explicación por variable | [`web-1-prediccion.png`](evidence/web-1-prediccion.png) |
| 7 · Web | 50 peticiones repartidas entre los 3 pods, registro por respuesta | [`web-2-cluster.png`](evidence/web-2-cluster.png) |
