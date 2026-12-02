"""Render the paper's end-to-end comparison against full FoundIR (Figure 4)."""

import argparse
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
import re
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


REPORT = "reports/foundir_official_sow600_released_full_pipeline_terminal_result_2026-09-25.md"
CATEGORIES = {"Blur": "Blur", "Noise": "Noise", "Haze": "Haze", "Rain": "Rain",
              "Low-light": "Low light", "600-image overall": "Overall"}
INK = "#263136"
MUTED = "#525F64"


@dataclass(frozen=True)
class Row:
    label: str
    pairs: int
    psnr: Decimal
    lpips: Decimal


def read_rows(repo):
    file = repo / REPORT
    if file.is_file():
        source = file.read_text(encoding="utf-8")
    else:
        source = subprocess.check_output(["git", "-C", str(repo), "show", "HEAD:" + REPORT]).decode("utf-8")
    rows = {}
    for line in source.splitlines():
        cols = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cols) != 7 or cols[0] not in CATEGORIES:
            continue
        match = re.fullmatch(r"\+([\d.]+) dB / -([\d.]+)", cols[5])
        if match is None or cols[0] in rows:
            raise ValueError(f"Invalid comparison row for {cols[0]}")
        psnr, lpips = map(Decimal, match.groups())
        ours = list(map(Decimal, cols[2].split("/")))
        foundir = list(map(Decimal, cols[4].split("/")))
        tolerance = Decimal("0.000002")  # Endpoints and gains are rounded separately.
        if abs(ours[0] - foundir[0] - psnr) > tolerance or abs(foundir[1] - ours[1] - lpips) > tolerance:
            raise ValueError(f"Gain does not match reported endpoints for {cols[0]}")
        rows[cols[0]] = Row(CATEGORIES[cols[0]], int(cols[1]), psnr, lpips)
    result = [rows[key] for key in CATEGORIES]
    if [row.pairs for row in result] != [150, 100, 200, 100, 50, 600]:
        raise ValueError("Unexpected official test-set counts")
    return result


def draw(rows):
    fig = plt.figure(figsize=(6.76, 6.76 * 343 / 700), facecolor="white")
    bottom, height = .135, .735
    y = [5.35, 4.43, 3.51, 2.59, 1.67, .35]
    y_max = 5.95
    header_y = .929
    left_x, count_x = .014, .205

    def page_y(value):
        return bottom + height * value / y_max

    def rule(y_pos, color, width):
        fig.add_artist(Line2D([left_x, .987], [y_pos, y_pos], transform=fig.transFigure,
                              color=color, linewidth=width))

    for x, title, alignment in [(left_x, "Degradation", "left"), (count_x, "Pairs", "right")]:
        fig.text(x, header_y, title, ha=alignment, va="center", size=8.8, weight="bold", color=INK)
    for pos, row in zip(y, rows):
        weight = "bold" if row.label == "Overall" else "normal"
        fig.text(left_x, page_y(pos), row.label, va="center", fontsize=8.8, color=INK, weight=weight)
        fig.text(count_x, page_y(pos), str(row.pairs), va="center", ha="right", fontsize=8.4, color=MUTED, weight=weight)
    rule(.873, "#7A8587", .65)
    rule(page_y(1.01), "#A6AFB0", .55)

    panels = [
        (0.232, 0.338, "(a)  PSNR gain (dB)", "psnr", ".2f", [0, 1, 2, 3, 4], 4.71, "#405B6C"),
        (0.649, 0.335, "(b)  LPIPS reduction", "lpips", ".4f", [0, .04, .08, .12], .152, "#396457"),
    ]
    for left, width, title, metric, fmt, ticks, xmax, hue in panels:
        fig.text(left, header_y, title, va="center", size=9.6, weight="bold", color=INK)
        ax = fig.add_axes([left, bottom, width, height])
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, y_max)
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.set_yticks([])
        ax.tick_params(axis="x", colors=MUTED, labelsize=7.7, length=2.8, width=.55, pad=3)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_bounds(0, ticks[-1])
        ax.spines["bottom"].set_linewidth(.55)
        ax.spines["bottom"].set_color("#7A8587")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E4E8E8", linewidth=.42)
        for pos, row in zip(y, rows):
            value = getattr(row, metric)
            total = row.label == "Overall"
            ax.hlines(pos, 0, float(value), color=hue, linewidth=1.25 if total else .72, zorder=2)
            ax.plot(float(value), pos, marker="D" if total else "o",
                    markersize=4.6 if total else 4.0, color=hue, zorder=3)
            ax.annotate(format(value, fmt), (float(value), pos), xytext=(5.1, 0),
                        textcoords="offset points", va="center", ha="left", fontsize=8.0,
                        color=INK, weight="bold" if total else "normal", zorder=4)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = draw(read_rows(args.repo))
    fig.savefig(args.output_dir / "figure4.pdf",
                metadata={"Title": "Restoration gains over full FoundIR", "CreationDate": None, "ModDate": None})
    fig.savefig(args.output_dir / "figure4.png", dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    main()
