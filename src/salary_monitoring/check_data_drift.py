import sys

from salary_monitoring.data_drift import DataDriftReport, DriftStatus, detect_data_drift
from salary_monitoring.datasets import load_named_batch, load_reference_and_holdout

STATUS_LABELS = {DriftStatus.GREEN: "GREEN", DriftStatus.YELLOW: "YELLOW", DriftStatus.RED: "RED"}


def format_report_table(report: DataDriftReport) -> str:
    rows = [
        "| Feature | Test | Statistic | p-value | Status |",
        "|---|---|---|---|---|",
    ]
    for result in report.results:
        rows.append(
            f"| {result.feature} | {result.method} | {result.statistic:.3f} | "
            f"{result.p_value:.2g} | {STATUS_LABELS[result.status]} |"
        )
    rows.append(f"| **Overall** | | | | **{STATUS_LABELS[report.status]}** |")
    return "\n".join(rows)


def main(batch_name: str) -> int:
    reference, _ = load_reference_and_holdout()
    report = detect_data_drift(reference, load_named_batch(batch_name))
    print(f"Data drift check: {batch_name}\n")
    print(format_report_table(report))
    return 1 if report.status is DriftStatus.RED else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "production-2025"))
