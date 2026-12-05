import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SECTION_HEADER = re.compile(r"^========== (?P<title>.+) ==========$")
BACKGROUND = "#1e1e2e"
HEADER_COLOR = "#89b4fa"
TEXT_COLOR = "#cdd6f4"
HIGHLIGHT_COLOR = "#a6e3a1"
FONT_SIZE = 10
LINE_HEIGHT_INCHES = 0.19
CHARACTER_WIDTH_INCHES = 0.084


def split_sections(log_text: str) -> list[tuple[str, list[str]]]:
    sections = []
    for line in log_text.splitlines():
        header = SECTION_HEADER.match(line)
        if header:
            sections.append((header["title"], []))
        elif sections:
            sections[-1][1].append(line)
    return sections


def merge_related_sections(sections):
    merged = []
    for title, lines in sections:
        if merged and title.startswith(merged[-1][0].split(".")[0] + "b."):
            previous_title, previous_lines = merged[-1]
            merged[-1] = (previous_title, [*previous_lines, "", f"$ {title}", *lines])
        else:
            merged.append((title, lines))
    return merged


def is_highlighted(line: str) -> bool:
    return bool(re.match(r"^\s+\d+ ", line)) or "Running" in line


def render_section(title: str, lines: list[str], output_path: Path) -> None:
    content_lines = [f"$ {title}", *lines]
    widest_line = max(len(line) for line in content_lines)
    figure_width = max(8.0, widest_line * CHARACTER_WIDTH_INCHES + 0.6)
    figure_height = len(content_lines) * LINE_HEIGHT_INCHES + 0.6

    figure = plt.figure(figsize=(figure_width, figure_height), facecolor=BACKGROUND)
    for index, line in enumerate(content_lines):
        color = HEADER_COLOR if index == 0 or line.startswith("$ ") else (
            HIGHLIGHT_COLOR if is_highlighted(line) else TEXT_COLOR
        )
        figure.text(
            0.3 / figure_width,
            1 - (0.3 + index * LINE_HEIGHT_INCHES) / figure_height,
            line,
            family="monospace",
            fontsize=FONT_SIZE,
            color=color,
            va="top",
            weight="bold" if color == HEADER_COLOR else "normal",
        )
    figure.savefig(output_path, dpi=130, facecolor=BACKGROUND)
    plt.close(figure)


def slug_of(title: str) -> str:
    number = title.split(".")[0]
    words = re.sub(r"[^a-z0-9]+", "-", title.lower().split(".", 1)[1]).strip("-")
    return f"{number}-{'-'.join(words.split('-')[:4])}"


def main(log_path: str, output_dir: str, prefix: str) -> None:
    sections = merge_related_sections(split_sections(Path(log_path).read_text()))
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for title, lines in sections:
        output_path = destination / f"{prefix}-{slug_of(title)}.png"
        render_section(title, lines, output_path)
        print(output_path)


if __name__ == "__main__":
    main(*sys.argv[1:4])
