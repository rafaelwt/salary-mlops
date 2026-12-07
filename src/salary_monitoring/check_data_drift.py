import os
import sys

from salary_monitoring.data_drift import DataDriftReport, DriftStatus, detect_data_drift
from salary_monitoring.datasets import load_named_batch, load_reference_and_holdout

STATUS_LABELS = {DriftStatus.GREEN: "GREEN", DriftStatus.YELLOW: "YELLOW", DriftStatus.RED: "RED"}
STATUS_COLORS = {DriftStatus.GREEN: "\x1b[1;32m", DriftStatus.YELLOW: "\x1b[1;33m", DriftStatus.RED: "\x1b[1;31m"}
RESET_COLOR = "\x1b[0m"
METHOD_ABBREVIATIONS = {"kolmogorov_smirnov": "KS", "population_stability_index": "PSI"}
TERMINAL_HEADERS = ("FEATURE", "TEST", "STATISTIC", "P-VALUE", "STATUS")
RIGHT_ALIGNED_COLUMNS = {2, 3}
COLUMN_GAP = "  "


def format_report_table(report: DataDriftReport) -> str:
    rows = [
        "| Variable | Prueba | Estadístico | p-value | Estado |",
        "|---|---|---|---|---|",
    ]
    for result in report.results:
        rows.append(
            f"| {result.feature} | {result.method} | {result.statistic:.3f} | "
            f"{result.p_value:.2g} | {STATUS_LABELS[result.status]} |"
        )
    rows.append(f"| **General** | | | | **{STATUS_LABELS[report.status]}** |")
    return "\n".join(rows)


def format_terminal_table(report: DataDriftReport, use_color: bool) -> str:
    rows = [
        (
            result.feature,
            METHOD_ABBREVIATIONS.get(result.method, result.method),
            f"{result.statistic:.3f}",
            f"{result.p_value:.2g}",
            result.status,
        )
        for result in report.results
    ]
    overall = ("OVERALL", "", "", "", report.status)
    status_width = max(len(label) for label in STATUS_LABELS.values())
    widths = [
        max(len(TERMINAL_HEADERS[column]), *(len(row[column]) for row in [*rows, overall]))
        for column in range(4)
    ] + [max(len(TERMINAL_HEADERS[4]), status_width)]

    def pad(column: int, text: str) -> str:
        return text.rjust(widths[column]) if column in RIGHT_ALIGNED_COLUMNS else text.ljust(widths[column])

    def render_status(status: DriftStatus) -> str:
        label = STATUS_LABELS[status]
        padding = " " * (widths[4] - len(label))
        if use_color:
            return f"{STATUS_COLORS[status]}{label}{RESET_COLOR}{padding}"
        return f"{label}{padding}"

    def render_row(row: tuple) -> str:
        cells = [pad(column, row[column]) for column in range(4)]
        return COLUMN_GAP.join([*cells, render_status(row[4])])

    header = COLUMN_GAP.join(pad(column, TERMINAL_HEADERS[column]) for column in range(5))
    separator = "─" * len(header)
    return "\n".join([header, separator, *(render_row(row) for row in rows), separator, render_row(overall)])


def supports_color() -> bool:
    return sys.stdout.isatty() and "NO_COLOR" not in os.environ


def main(batch_name: str) -> int:
    reference, _ = load_reference_and_holdout()
    report = detect_data_drift(reference, load_named_batch(batch_name))
    print(f"Data drift check: {batch_name}\n")
    print(format_terminal_table(report, use_color=supports_color()))
    return 1 if report.status is DriftStatus.RED else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "production-2025"))
