import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from matplotlib.ticker import FuncFormatter

from salary_api.serving_model import ServingModel, load_serving_model_from_registry
from salary_model import config
from salary_model.training import DEFAULT_TRACKING_URI
from salary_monitoring.check_data_drift import format_report_table
from salary_monitoring.concept_drift import (
    ACCURACY_TOLERANCE,
    DEGRADED_BATCHES_BEFORE_ALARM,
    detect_retraining_alarm,
    draw_batches,
    evaluate_batch,
    prediction_is_correct,
    score_profiles,
    scored_accuracy,
)
from salary_monitoring.data_drift import (
    KS_ALERT_DISTANCE,
    PER_FEATURE_SIGNIFICANCE,
    PSI_ALERT,
    PSI_WARNING,
    detect_data_drift,
)
from salary_monitoring.datasets import load_named_batch, load_production, load_reference_and_holdout
from salary_monitoring.scenarios import apply_salary_inflation

DRIFT_EXPERIMENT_NAME = "drift-monitoring"
OUTPUT_DIR = config.PROJECT_ROOT / "docs" / "drift"
BATCH_COUNT = 16
BATCH_SIZE = 500
STABLE_BATCHES = 5
INFLATION_PER_BATCH = 0.08
SCATTER_SAMPLE_SIZE = 250
SCATTER_SALARY_RANGE = (5_000, 500_000)
GRAY_COLOR = "#c8c8c8"

SIMULATED_COLOR = "#257de0"
REAL_COLOR = "#f47230"
CRITICAL_COLOR = "#dc3c3d"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e6e6e6"
DATA_DRIFT_BATCHES = ("same-origin", "injected", "production-2025")


def cumulative_inflation(batch_number: int) -> float:
    inflated_batches = max(0, batch_number - STABLE_BATCHES + 1)
    return (1 + INFLATION_PER_BATCH) ** inflated_batches - 1


def simulate_inflation_timeline(serving_model: ServingModel, holdout: pd.DataFrame) -> pd.DataFrame:
    batches = draw_batches(holdout, BATCH_COUNT, BATCH_SIZE, seed=config.RANDOM_SEED)
    rows = []
    for batch_number, batch in enumerate(batches):
        growth = cumulative_inflation(batch_number)
        inflated = apply_salary_inflation(batch, growth, serving_model.salary_threshold_usd)
        rows.append({"batch": batch_number + 1, "inflation": growth, **evaluate_batch(serving_model.pipeline, inflated)})
    return pd.DataFrame(rows)


def real_production_timeline(serving_model: ServingModel, production: pd.DataFrame) -> pd.DataFrame:
    batches = draw_batches(production, BATCH_COUNT, BATCH_SIZE, seed=config.RANDOM_SEED)
    return pd.DataFrame(
        [{"batch": number + 1, **evaluate_batch(serving_model.pipeline, batch)} for number, batch in enumerate(batches)]
    )


def style_axis(axis) -> None:
    axis.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID_COLOR)
    axis.tick_params(colors=TEXT_SECONDARY, labelsize=9)


def label_line_end(axis, timeline: pd.DataFrame, column: str, text: str, color: str) -> None:
    last = timeline.iloc[-1]
    axis.plot(last["batch"], last[column], "o", color=color, markersize=6, markeredgecolor="white", markeredgewidth=1.5)
    axis.annotate(text, (last["batch"], last[column]), xytext=(8, 0), textcoords="offset points",
                  va="center", fontsize=9, color=TEXT_PRIMARY)


def plot_concept_drift(simulated: pd.DataFrame, real: pd.DataFrame, baseline: float, alarm_batch: int | None,
                       output_path: Path) -> None:
    figure, (accuracy_axis, rate_axis) = plt.subplots(2, 1, figsize=(10, 8), sharex=True,
                                                      gridspec_kw={"height_ratios": [3, 2], "hspace": 0.35})
    alarm_floor = baseline - ACCURACY_TOLERANCE

    accuracy_axis.plot(simulated["batch"], simulated["accuracy"], color=SIMULATED_COLOR, linewidth=2,
                       label="Inflación salarial simulada (+8% por lote desde el lote 6)")
    accuracy_axis.plot(real["batch"], real["accuracy"], color=REAL_COLOR, linewidth=2,
                       label="Lotes reales de la encuesta 2025")
    accuracy_axis.axhline(baseline, color=TEXT_SECONDARY, linewidth=1, linestyle="--",
                          label=f"Accuracy de referencia {baseline:.3f}")
    accuracy_axis.axhline(alarm_floor, color=CRITICAL_COLOR, linewidth=1, linestyle=":",
                          label=f"Piso de alarma {alarm_floor:.3f} (referencia - {ACCURACY_TOLERANCE:.2f})")
    if alarm_batch is not None:
        alarm_batch_number = simulated["batch"].iloc[alarm_batch]
        accuracy_axis.axvline(alarm_batch_number, color=CRITICAL_COLOR, linewidth=1)
        accuracy_axis.annotate(f"⚠ Alarma de reentrenamiento: lote {alarm_batch_number}\n"
                               f"{DEGRADED_BATCHES_BEFORE_ALARM} lotes seguidos bajo el piso",
                               (alarm_batch_number, alarm_floor - 0.07), xytext=(-8, 0), textcoords="offset points",
                               ha="right", fontsize=8, color=TEXT_PRIMARY)
    label_line_end(accuracy_axis, simulated, "accuracy", "Simulado", SIMULATED_COLOR)
    label_line_end(accuracy_axis, real, "accuracy", "Real 2025", REAL_COLOR)
    accuracy_axis.set_ylabel("Accuracy (aciertos)", color=TEXT_SECONDARY, fontsize=9)
    accuracy_axis.set_title("Accuracy del modelo por lote de producción", loc="left", fontsize=12, color=TEXT_PRIMARY)
    accuracy_axis.legend(loc="lower left", fontsize=8, frameon=False, labelcolor=TEXT_PRIMARY)
    style_axis(accuracy_axis)

    rate_axis.plot(simulated["batch"], simulated["actual_high_salary_rate"], color=SIMULATED_COLOR, linewidth=2,
                   label="Tasa real de salario alto (necesita etiquetas, llega tarde)")
    rate_axis.plot(simulated["batch"], simulated["predicted_high_salary_rate"], color=TEXT_SECONDARY, linewidth=2,
                   linestyle="--", label="Tasa predicha de salario alto (disponible al instante)")
    label_line_end(rate_axis, simulated, "actual_high_salary_rate", "Real", SIMULATED_COLOR)
    label_line_end(rate_axis, simulated, "predicted_high_salary_rate", "Predicha", TEXT_SECONDARY)
    rate_axis.set_ylabel("Proporción de desarrolladores", color=TEXT_SECONDARY, fontsize=9)
    rate_axis.set_xlabel("Lote de producción (500 desarrolladores cada uno)", color=TEXT_SECONDARY, fontsize=9)
    rate_axis.set_title("Escenario simulado: lo que se ve sin etiquetas", loc="left", fontsize=12,
                        color=TEXT_PRIMARY)
    rate_axis.legend(loc="upper left", fontsize=8, frameon=False, labelcolor=TEXT_PRIMARY)
    rate_axis.set_xticks(range(1, BATCH_COUNT + 1))
    style_axis(rate_axis)

    figure.text(0.01, 0.005, "Las series azules son SIMULADAS (inflación salarial aplicada al conjunto de prueba de 2024); "
                "la naranja son datos reales de la encuesta 2025.", fontsize=8, color=TEXT_SECONDARY)
    figure.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def format_usd(value: float) -> str:
    return f"{value:,.0f}".replace(",", ".")


def draw_decision_zones(axis, salary_threshold: float) -> None:
    lower, upper = SCATTER_SALARY_RANGE
    axis.fill_between([0, 0.5], salary_threshold, upper, color=CRITICAL_COLOR, alpha=0.07, linewidth=0)
    axis.fill_between([0.5, 1], lower, salary_threshold, color=CRITICAL_COLOR, alpha=0.07, linewidth=0)
    axis.axhline(salary_threshold, color=TEXT_PRIMARY, linewidth=1)
    axis.axvline(0.5, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    axis.text(0.02, upper * 0.8, "zona de error:\npredice BAJO y gana más", fontsize=8, color=CRITICAL_COLOR, va="top")
    axis.text(0.98, lower * 1.25, "zona de error:\npredice ALTO y gana menos", fontsize=8, color=CRITICAL_COLOR,
              ha="right", va="bottom")
    axis.text(0.98, salary_threshold * 1.08, f"umbral USD {format_usd(salary_threshold)}", fontsize=8,
              color=TEXT_PRIMARY, ha="right", va="bottom",
              bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5}, zorder=5)
    axis.set_xlim(0, 1)
    axis.set_ylim(lower, upper)
    axis.set_yscale("log")
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:.0f}k"))
    axis.set_xlabel("Probabilidad de salario alto según el modelo", color=TEXT_SECONDARY, fontsize=9)


def scatter_scored(axis, scored: pd.DataFrame, color: str, label: str) -> None:
    axis.scatter(scored["high_salary_probability"], scored["annual_salary_usd"].clip(*SCATTER_SALARY_RANGE),
                 s=12, color=color, alpha=0.7, linewidths=0, label=label)


def draw_salary_shift(axis, before: pd.DataFrame, after: pd.DataFrame, moved: pd.Series, color: str,
                      label: str) -> None:
    for profile in before.index[moved]:
        axis.annotate("", xy=(after.at[profile, "high_salary_probability"],
                              min(after.at[profile, "annual_salary_usd"], SCATTER_SALARY_RANGE[1])),
                      xytext=(before.at[profile, "high_salary_probability"],
                              max(before.at[profile, "annual_salary_usd"], SCATTER_SALARY_RANGE[0])),
                      arrowprops={"arrowstyle": "-|>", "color": color, "linewidth": 1.1, "shrinkA": 0, "shrinkB": 2,
                                  "mutation_scale": 8})
    scatter_scored(axis, after[moved], color, label)


def plot_drift_scatter(serving_model: ServingModel, holdout: pd.DataFrame, production: pd.DataFrame,
                       salary_growth: float, alarm_batch_number: int, output_path: Path) -> None:
    threshold = serving_model.salary_threshold_usd
    reference_sample = holdout.sample(n=SCATTER_SAMPLE_SIZE, random_state=config.RANDOM_SEED)
    production_sample = production.sample(n=SCATTER_SAMPLE_SIZE, random_state=config.RANDOM_SEED)
    reference_points = score_profiles(serving_model.pipeline, reference_sample)
    production_points = score_profiles(serving_model.pipeline, production_sample)
    inflated_points = score_profiles(serving_model.pipeline, reference_sample, salary_growth)

    figure, (data_axis, concept_axis) = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    for axis in (data_axis, concept_axis):
        draw_decision_zones(axis, threshold)
        style_axis(axis)

    scatter_scored(data_axis, reference_points, SIMULATED_COLOR,
                   f"2024 (aciertos {scored_accuracy(reference_points, threshold):.0%})")
    scatter_scored(data_axis, production_points, REAL_COLOR,
                   f"2025 real (aciertos {scored_accuracy(production_points, threshold):.0%})")
    data_axis.set_title("Data drift: cambian los perfiles,\nel modelo sigue acertando", loc="left", fontsize=12,
                        color=TEXT_PRIMARY)
    data_axis.set_ylabel("Salario anual real (USD, escala logarítmica)", color=TEXT_SECONDARY, fontsize=9)

    correct_before = prediction_is_correct(reference_points, threshold)
    correct_after = prediction_is_correct(inflated_points, threshold)
    became_wrong = correct_before & ~correct_after
    became_right = ~correct_before & correct_after
    scatter_scored(concept_axis, reference_points, GRAY_COLOR,
                   f"2024, salario original (aciertos {scored_accuracy(reference_points, threshold):.0%})")
    draw_salary_shift(concept_axis, reference_points, inflated_points, became_right, SIMULATED_COLOR,
                      f"con +{salary_growth:.0%}: pasan de error a acierto ({int(became_right.sum())})")
    draw_salary_shift(concept_axis, reference_points, inflated_points, became_wrong, CRITICAL_COLOR,
                      f"con +{salary_growth:.0%}: pasan de acierto a error ({int(became_wrong.sum())}) "
                      f"→ aciertos {scored_accuracy(inflated_points, threshold):.0%} (lote {alarm_batch_number})")
    concept_axis.set_title("Concept drift: mismo perfil, más salario,\nel modelo falla", loc="left", fontsize=12,
                           color=TEXT_PRIMARY)

    for axis in (data_axis, concept_axis):
        axis.legend(loc="upper left", bbox_to_anchor=(0, -0.13), fontsize=8, frameon=False, labelcolor=TEXT_PRIMARY)
    figure.text(0.01, -0.17, f"Cada punto es un desarrollador ({SCATTER_SAMPLE_SIZE} por grupo). La posición horizontal "
                "depende solo del perfil; la vertical, del salario real. Las flechas unen a la misma persona antes y después "
                "del aumento: solo sube.", fontsize=8, color=TEXT_SECONDARY)
    figure.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def format_timeline_table(simulated: pd.DataFrame, real: pd.DataFrame, alarm_floor: float) -> str:
    rows = [
        "| Lote | Inflación | Accuracy simulada | Bajo el piso | Accuracy real 2025 |",
        "|---|---|---|---|---|",
    ]
    for batch, inflation, accuracy, real_accuracy in zip(
        simulated["batch"], simulated["inflation"], simulated["accuracy"], real["accuracy"]
    ):
        below = "sí" if accuracy < alarm_floor else ""
        rows.append(f"| {batch} | {inflation:.1%} | {accuracy:.3f} | {below} | {real_accuracy:.3f} |")
    return "\n".join(rows)


def write_markdown_report(data_drift_tables: dict[str, str], simulated: pd.DataFrame, real: pd.DataFrame,
                          serving_model: ServingModel, baseline: float, alarm_batch: int | None) -> Path:
    alarm_floor = baseline - ACCURACY_TOLERANCE
    alarm_text = (f"lote {simulated['batch'].iloc[alarm_batch]}" if alarm_batch is not None else "no se disparó")
    sections = [
        "# Informe de monitoreo de drift",
        "",
        f"Modelo: `{serving_model.registry_uri}` (versión {serving_model.version}, run `{serving_model.run_id}`)",
        "",
        "## Data drift",
        "",
        (
            f"- Variables numéricas: Kolmogorov-Smirnov. RED cuando p < {PER_FEATURE_SIGNIFICANCE:.5f} "
            f"(0.05 / 8 variables, Bonferroni) **y** D >= {KS_ALERT_DISTANCE}."
        ),
        (
            f"- Variables categóricas: PSI (las categorías con menos del 1% en la referencia se agrupan). "
            f"YELLOW >= {PSI_WARNING}, RED >= {PSI_ALERT}. El p-value de chi-cuadrado se muestra solo como información."
        ),
        "",
    ]
    for batch_name, table in data_drift_tables.items():
        sections += [f"### {batch_name}", "", table, ""]
    sections += [
        "## Concept drift",
        "",
        f"- Accuracy de referencia (conjunto de prueba del champion): {baseline:.4f}",
        (
            f"- Regla de alarma: accuracy menor a {alarm_floor:.4f} (referencia - {ACCURACY_TOLERANCE}) durante "
            f"{DEGRADED_BATCHES_BEFORE_ALARM} lotes seguidos de {BATCH_SIZE}."
        ),
        f"- Alarma de reentrenamiento (inflación simulada): **{alarm_text}**",
        (
            f"- Lotes reales de 2025: alarma "
            f"**{'no se disparó' if detect_retraining_alarm(real['accuracy'].tolist(), baseline) is None else 'se disparó'}**"
        ),
        "",
        "![Concept drift](concept_drift.png)",
        "",
        "![Data drift frente a concept drift](data_vs_concept_drift.png)",
        "",
        format_timeline_table(simulated, real, alarm_floor),
        "",
    ]
    report_path = OUTPUT_DIR / "drift_report.md"
    report_path.write_text("\n".join(sections))
    return report_path


def log_to_mlflow(serving_model: ServingModel, production_report, simulated: pd.DataFrame, real: pd.DataFrame,
                  alarm_batch: int | None) -> None:
    mlflow.set_experiment(DRIFT_EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"drift-check-model-v{serving_model.version}"):
        mlflow.set_tags({"model_version": serving_model.version, "model_run_id": serving_model.run_id})
        mlflow.log_params({"batch_size": BATCH_SIZE, "accuracy_tolerance": ACCURACY_TOLERANCE,
                           "patience": DEGRADED_BATCHES_BEFORE_ALARM, "psi_alert": PSI_ALERT,
                           "ks_alert_distance": KS_ALERT_DISTANCE})
        for result in production_report.results:
            mlflow.log_metric(f"production_2025_drift_{result.feature}", result.statistic)
        for batch, accuracy in zip(simulated["batch"], simulated["accuracy"]):
            mlflow.log_metric("simulated_accuracy", accuracy, step=batch)
        for batch, accuracy in zip(real["batch"], real["accuracy"]):
            mlflow.log_metric("real_2025_accuracy", accuracy, step=batch)
        mlflow.log_metric("retraining_alarm_batch", -1 if alarm_batch is None else alarm_batch + 1)
        mlflow.log_artifacts(str(OUTPUT_DIR))


def main() -> None:
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    serving_model = load_serving_model_from_registry()
    baseline = serving_model.metrics["accuracy"]
    reference, holdout = load_reference_and_holdout()

    data_drift_reports = {name: detect_data_drift(reference, load_named_batch(name)) for name in DATA_DRIFT_BATCHES}
    simulated = simulate_inflation_timeline(serving_model, holdout)
    real = real_production_timeline(serving_model, load_production())
    alarm_batch = detect_retraining_alarm(simulated["accuracy"].tolist(), baseline)

    plot_concept_drift(simulated, real, baseline, alarm_batch, OUTPUT_DIR / "concept_drift.png")
    scatter_row = simulated.iloc[alarm_batch if alarm_batch is not None else -1]
    plot_drift_scatter(serving_model, holdout, load_production(), scatter_row["inflation"], int(scatter_row["batch"]),
                       OUTPUT_DIR / "data_vs_concept_drift.png")
    report_path = write_markdown_report(
        {name: format_report_table(report) for name, report in data_drift_reports.items()},
        simulated, real, serving_model, baseline, alarm_batch,
    )
    summary = {
        "data_drift": {name: report.status.name for name, report in data_drift_reports.items()},
        "baseline_accuracy": baseline,
        "retraining_alarm_batch": None if alarm_batch is None else int(simulated["batch"].iloc[alarm_batch]),
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    log_to_mlflow(serving_model, data_drift_reports["production-2025"], simulated, real, alarm_batch)
    print(json.dumps(summary, indent=2))
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
