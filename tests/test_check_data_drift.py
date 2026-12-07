import re

from salary_monitoring.check_data_drift import format_report_table, format_terminal_table
from salary_monitoring.data_drift import DataDriftReport, DriftStatus, FeatureDrift

ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")

REPORT = DataDriftReport(
    results=[
        FeatureDrift("years_coding", "kolmogorov_smirnov", 0.133, 4.9e-104, DriftStatus.RED),
        FeatureDrift("country", "population_stability_index", 0.026, 2.8e-27, DriftStatus.GREEN),
        FeatureDrift("age", "population_stability_index", 0.12, 0.01, DriftStatus.YELLOW),
    ]
)


def visible(text: str) -> str:
    return ANSI_ESCAPE.sub("", text)


def test_terminal_table_aligns_every_row_to_the_same_width():
    lines = format_terminal_table(REPORT, use_color=False).splitlines()

    assert len({len(line) for line in lines}) == 1


def test_terminal_table_has_no_markdown_markup():
    table = format_terminal_table(REPORT, use_color=False)

    assert "**" not in table
    assert "|---" not in table


def test_terminal_table_shows_every_feature_status_and_overall_verdict():
    table = format_terminal_table(REPORT, use_color=False)

    for feature, status in (("years_coding", "RED"), ("country", "GREEN"), ("age", "YELLOW")):
        row = next(line for line in table.splitlines() if feature in line)
        assert status in row
    overall = next(line for line in table.splitlines() if "OVERALL" in line)
    assert "RED" in overall


def test_terminal_table_colors_status_only_when_requested():
    plain = format_terminal_table(REPORT, use_color=False)
    colored = format_terminal_table(REPORT, use_color=True)

    assert not ANSI_ESCAPE.search(plain)
    assert ANSI_ESCAPE.search(colored)
    assert visible(colored) == plain


def test_markdown_table_is_unchanged_for_the_written_report():
    table = format_report_table(REPORT)

    assert table.splitlines()[0] == "| Variable | Prueba | Estadístico | p-value | Estado |"
    assert table.splitlines()[-1] == "| **General** | | | | **RED** |"
