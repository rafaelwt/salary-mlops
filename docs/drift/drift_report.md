# Informe de monitoreo de drift

Modelo: `models:/salary-classifier@champion` (versión 2, run `155599b02f1c4ebdae21c0e98f794718`)

## Data drift

- Variables numéricas: Kolmogorov-Smirnov. RED cuando p < 0.00625 (0.05 / 8 variables, Bonferroni) **y** D >= 0.1.
- Variables categóricas: PSI (las categorías con menos del 1% en la referencia se agrupan). YELLOW >= 0.1, RED >= 0.25. El p-value de chi-cuadrado se muestra solo como información.

### same-origin

| Variable | Prueba | Estadístico | p-value | Estado |
|---|---|---|---|---|
| years_coding | kolmogorov_smirnov | 0.008 | 1 | GREEN |
| work_experience | kolmogorov_smirnov | 0.009 | 0.99 | GREEN |
| country | population_stability_index | 0.005 | 0.92 | GREEN |
| education | population_stability_index | 0.002 | 0.64 | GREEN |
| remote_work | population_stability_index | 0.001 | 0.64 | GREEN |
| org_size | population_stability_index | 0.008 | 0.014 | GREEN |
| age | population_stability_index | 0.001 | 0.67 | GREEN |
| ai_usage | population_stability_index | 0.001 | 0.38 | GREEN |
| **General** | | | | **GREEN** |

### injected

| Variable | Prueba | Estadístico | p-value | Estado |
|---|---|---|---|---|
| years_coding | kolmogorov_smirnov | 0.393 | 1.1e-315 | RED |
| work_experience | kolmogorov_smirnov | 0.339 | 3.2e-233 | RED |
| country | population_stability_index | 0.005 | 0.92 | GREEN |
| education | population_stability_index | 0.002 | 0.64 | GREEN |
| remote_work | population_stability_index | 1.488 | 0 | RED |
| org_size | population_stability_index | 0.008 | 0.014 | GREEN |
| age | population_stability_index | 0.001 | 0.67 | GREEN |
| ai_usage | population_stability_index | 0.759 | 8.1e-229 | RED |
| **General** | | | | **RED** |

### production-2025

| Variable | Prueba | Estadístico | p-value | Estado |
|---|---|---|---|---|
| years_coding | kolmogorov_smirnov | 0.133 | 4.9e-104 | RED |
| work_experience | kolmogorov_smirnov | 0.104 | 6.2e-64 | RED |
| country | population_stability_index | 0.026 | 2.8e-27 | GREEN |
| education | population_stability_index | 0.005 | 3.2e-05 | GREEN |
| remote_work | population_stability_index | 0.046 | 4.3e-55 | GREEN |
| org_size | population_stability_index | 0.011 | 5.7e-13 | GREEN |
| age | population_stability_index | 0.074 | 6.8e-104 | GREEN |
| ai_usage | population_stability_index | 0.319 | 0 | RED |
| **General** | | | | **RED** |

## Concept drift

- Accuracy de referencia (conjunto de prueba del champion): 0.8288
- Regla de alarma: accuracy menor a 0.7788 (referencia - 0.05) durante 3 lotes seguidos de 500.
- Alarma de reentrenamiento (inflación simulada): **lote 11**
- Lotes reales de 2025: alarma **no se disparó**

![Concept drift](concept_drift.png)

![Data drift frente a concept drift](data_vs_concept_drift.png)

| Lote | Inflación | Accuracy simulada | Bajo el piso | Accuracy real 2025 |
|---|---|---|---|---|
| 1 | 0.0% | 0.844 |  | 0.812 |
| 2 | 0.0% | 0.802 |  | 0.822 |
| 3 | 0.0% | 0.820 |  | 0.844 |
| 4 | 0.0% | 0.824 |  | 0.836 |
| 5 | 0.0% | 0.830 |  | 0.814 |
| 6 | 8.0% | 0.820 |  | 0.816 |
| 7 | 16.6% | 0.806 |  | 0.798 |
| 8 | 26.0% | 0.790 |  | 0.864 |
| 9 | 36.0% | 0.778 | sí | 0.840 |
| 10 | 46.9% | 0.746 | sí | 0.818 |
| 11 | 58.7% | 0.754 | sí | 0.814 |
| 12 | 71.4% | 0.742 | sí | 0.798 |
| 13 | 85.1% | 0.698 | sí | 0.844 |
| 14 | 99.9% | 0.700 | sí | 0.812 |
| 15 | 115.9% | 0.666 | sí | 0.812 |
| 16 | 133.2% | 0.650 | sí | 0.826 |
