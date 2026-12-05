# Drift monitoring report

Model: `models:/salary-classifier@champion` (version 2, run `155599b02f1c4ebdae21c0e98f794718`)

## Data drift

- Numeric features: Kolmogorov-Smirnov. RED when p < 0.00625 (0.05 / 8 features, Bonferroni) **and** D >= 0.1.
- Categorical features: PSI (categories under 1% in reference grouped). YELLOW >= 0.1, RED >= 0.25. Chi-square p-value shown for information only.

### same-origin

| Feature | Test | Statistic | p-value | Status |
|---|---|---|---|---|
| years_coding | kolmogorov_smirnov | 0.008 | 1 | GREEN |
| work_experience | kolmogorov_smirnov | 0.009 | 0.99 | GREEN |
| country | population_stability_index | 0.005 | 0.92 | GREEN |
| education | population_stability_index | 0.002 | 0.64 | GREEN |
| remote_work | population_stability_index | 0.001 | 0.64 | GREEN |
| org_size | population_stability_index | 0.008 | 0.014 | GREEN |
| age | population_stability_index | 0.001 | 0.67 | GREEN |
| ai_usage | population_stability_index | 0.001 | 0.38 | GREEN |
| **Overall** | | | | **GREEN** |

### injected

| Feature | Test | Statistic | p-value | Status |
|---|---|---|---|---|
| years_coding | kolmogorov_smirnov | 0.393 | 1.1e-315 | RED |
| work_experience | kolmogorov_smirnov | 0.339 | 3.2e-233 | RED |
| country | population_stability_index | 0.005 | 0.92 | GREEN |
| education | population_stability_index | 0.002 | 0.64 | GREEN |
| remote_work | population_stability_index | 1.488 | 0 | RED |
| org_size | population_stability_index | 0.008 | 0.014 | GREEN |
| age | population_stability_index | 0.001 | 0.67 | GREEN |
| ai_usage | population_stability_index | 0.759 | 8.1e-229 | RED |
| **Overall** | | | | **RED** |

### production-2025

| Feature | Test | Statistic | p-value | Status |
|---|---|---|---|---|
| years_coding | kolmogorov_smirnov | 0.133 | 4.9e-104 | RED |
| work_experience | kolmogorov_smirnov | 0.104 | 6.2e-64 | RED |
| country | population_stability_index | 0.026 | 2.8e-27 | GREEN |
| education | population_stability_index | 0.005 | 3.2e-05 | GREEN |
| remote_work | population_stability_index | 0.046 | 4.3e-55 | GREEN |
| org_size | population_stability_index | 0.011 | 5.7e-13 | GREEN |
| age | population_stability_index | 0.074 | 6.8e-104 | GREEN |
| ai_usage | population_stability_index | 0.319 | 0 | RED |
| **Overall** | | | | **RED** |

## Concept drift

- Baseline accuracy (champion test set): 0.8288
- Alarm rule: accuracy below 0.7788 (baseline - 0.05) for 3 consecutive batches of 500.
- Retraining alarm (simulated inflation): **batch 11**
- Real 2025 batches: alarm **not triggered**

![Concept drift](concept_drift.png)

| Batch | Inflation | Simulated accuracy | Below floor | Real 2025 accuracy |
|---|---|---|---|---|
| 1 | 0.0% | 0.844 |  | 0.812 |
| 2 | 0.0% | 0.802 |  | 0.822 |
| 3 | 0.0% | 0.820 |  | 0.844 |
| 4 | 0.0% | 0.824 |  | 0.836 |
| 5 | 0.0% | 0.830 |  | 0.814 |
| 6 | 8.0% | 0.820 |  | 0.816 |
| 7 | 16.6% | 0.806 |  | 0.798 |
| 8 | 26.0% | 0.790 |  | 0.864 |
| 9 | 36.0% | 0.778 | yes | 0.840 |
| 10 | 46.9% | 0.746 | yes | 0.818 |
| 11 | 58.7% | 0.754 | yes | 0.814 |
| 12 | 71.4% | 0.742 | yes | 0.798 |
| 13 | 85.1% | 0.698 | yes | 0.844 |
| 14 | 99.9% | 0.700 | yes | 0.812 |
| 15 | 115.9% | 0.666 | yes | 0.812 |
| 16 | 133.2% | 0.650 | yes | 0.826 |
