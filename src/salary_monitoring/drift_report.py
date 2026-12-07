import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd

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
