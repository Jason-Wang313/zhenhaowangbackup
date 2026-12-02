"""Reproduce Figures 5 and 6 of the fixed-expert analysis from paired official records."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.patches import Rectangle
import numpy as np


REPORT_STEM = "foundir_official_vlm_router_v4_{}_4x2_2026-11-05.json"
LABELS = ("blur", "noise", "haze", "rain", "lowlight")
DISPLAY = ("Blur", "Noise", "Haze", "Rain", "Low light")
TRUTH = dict(zip(("01Blur", "05Noise", "08Haze", "10Rain", "14Lowlight"), LABELS))
ARMS = ("image_only", "conditional_v4", "known_class_reference")
INK = "#252F32"
GREEN = "#356257"
RUST = "#A3533A"
GRAY = "#63706F"
PALE = "#E0E5E1"


@dataclass(frozen=True)
class Pair:
    truth: str
    image: str
    conditional: str
    delta_psnr: float
    delta_lpips: float


def load_report(repo, kind):
    relative = Path("reports", REPORT_STEM.format(kind))
    if (repo / relative).is_file():
        return json.loads((repo / relative).read_bytes())
    # Sparse Git checkouts may have the original tracked report only in HEAD.
    data = subprocess.check_output(
        ["git", "-C", str(repo), "show", f"HEAD:{relative.as_posix()}"]
    )
    return json.loads(data)


def load_pairs(repo):
    plan = load_report(repo, "route_plan")["decisions"]
    terminal = load_report(repo, "terminal")["arms"]
    rows = {}
    for arm in ARMS:
        values = terminal[arm]["rows"]
        rows[arm] = {row["record_id"]: row for row in values}
        if (
            len(values) != 600
            or len(rows[arm]) != 600
            or rows[arm].keys() != plan.keys()
        ):
            raise ValueError(f"{arm} must contain one scored record per planned image")
    pairs = []
    for key, decision in plan.items():
        image, conditional, known = (rows[arm][key] for arm in ARMS)
        for arm in ARMS:
            row = rows[arm][key]
            if (
                row["anchor"] != decision["arms"][arm]
                or row["category"] != known["category"]
            ):
                raise ValueError(f"Scored record disagrees with route plan for {key}")
        if known["anchor"] != TRUTH[known["category"]]:
            raise ValueError(f"Known-category reference disagrees with label for {key}")
        pair = Pair(
            known["anchor"],
            image["anchor"],
            conditional["anchor"],
            conditional["psnr"] - image["psnr"],
            image["lpips"] - conditional["lpips"],
        )
        if pair.image == pair.conditional and (
            pair.delta_psnr != 0 or pair.delta_lpips != 0
        ):
            raise ValueError(f"An unchanged expert produced different scores for {key}")
        pairs.append(pair)
    return pairs


def blend(start, end, fraction):
    return (1 - fraction) * np.array(colors.to_rgb(start)) + fraction * np.array(
        colors.to_rgb(end)
    )


def matrix(pairs, field):
    counts = Counter((p.truth, getattr(p, field)) for p in pairs)
    return np.array([[counts[truth, pred] for pred in LABELS] for truth in LABELS])


def route_figure(pairs):
    matrices = [matrix(pairs, arm) for arm in ("image", "conditional")]
    np.testing.assert_array_equal(matrices[0].sum(axis=1), [150, 100, 200, 100, 50])
    if [np.trace(m) for m in matrices] != [546, 590]:
        raise ValueError("Official correct-selection totals changed")
    fig = plt.figure(figsize=(6.76, 2.67))
    fig.text(0.024, 0.965, "a", fontsize=11, fontweight="bold", va="top", color=GREEN)
    fig.text(
        0.064, 0.965, "Image features only", fontsize=10.6, fontweight="bold", va="top"
    )
    fig.text(0.525, 0.965, "b", fontsize=11, fontweight="bold", va="top", color=GREEN)
    fig.text(
        0.565, 0.965, "Image + VLM features", fontsize=10.6, fontweight="bold", va="top"
    )
    for i, table in enumerate(matrices):
        ax = fig.add_axes((0.090 + i * 0.5, 0.185, 0.385, 0.58))
        for row in range(5):
            for col in range(5):
                n = table[row, col]
                x, y = col, row
                if not n:
                    continue
                frac = n / table[row].sum()
                tone = (
                    blend("#E3EFEA", "#5A8376", frac)
                    if row == col
                    else blend("#F7E1D3", "#D18A6A", min(frac * 2, 1))
                )
                ax.add_patch(
                    Rectangle(
                        (x - 0.475, y - 0.46),
                        0.95,
                        0.92,
                        facecolor=tone,
                        edgecolor="none",
                    )
                )
                ax.text(
                    x,
                    y,
                    f"{n}",
                    ha="center",
                    va="center",
                    fontsize=8.8,
                    fontweight="bold" if row == col else "normal",
                    color="white" if row == col and frac > 0.75 else INK,
                )
        ax.set(xlim=(-0.5, 4.5), ylim=(4.5, -0.5))
        ax.set_xticks(range(5), DISPLAY, fontsize=7.35)
        ax.set_yticks(range(5), DISPLAY, fontsize=7.65)
        ax.tick_params(axis="both", which="both", length=0, pad=3)
        ax.xaxis.tick_top()
        for edge in ax.spines.values():
            edge.set_visible(False)
        for stop in np.arange(-0.5, 5, 1):
            ax.axhline(stop, lw=0.40, c=PALE, zorder=0)
            ax.axvline(stop, lw=0.40, c=PALE, zorder=0)
        fig.text(
            0.283 + i * 0.5,
            0.859,
            "Selected expert",
            ha="center",
            fontsize=7.3,
            color=GRAY,
        )
        fig.text(
            0.283 + i * 0.5,
            0.118,
            f"{np.trace(table)} / {table.sum()} correct",
            ha="center",
            fontsize=9.1,
            fontweight="bold",
            color=GREEN,
        )
    fig.text(
        0.025,
        0.029,
        "Rows give the true category. Blank cells contain no images.",
        fontsize=7.4,
        color=GRAY,
    )
    return fig


def callout(ax, label, xy, xytext, color):
    ax.annotate(
        label,
        xy=xy,
        xytext=xytext,
        fontsize=8.1,
        ha="left",
        va="center",
        color=color,
        arrowprops=dict(
            arrowstyle="-",
            color=color,
            lw=0.68,
            shrinkA=3,
            shrinkB=3,
            connectionstyle="angle3,angleA=0,angleB=80",
        ),
        bbox=dict(facecolor="white", alpha=0.94, edgecolor="none", pad=1.2),
    )


def paired_figure(pairs):
    changed = [p for p in pairs if p.image != p.conditional]
    corrected = [p for p in changed if p.conditional == p.truth]
    wrong = [p for p in changed if p.conditional != p.truth]
    same = len(pairs) - len(changed)
    if (same, len(corrected), len(wrong)) != (554, 44, 2):
        raise ValueError("Native routing transition counts changed")
    if any(p.delta_psnr <= 0 or p.delta_lpips <= 0 for p in corrected):
        raise ValueError("At least one corrected choice failed to improve both metrics")
    if any(
        p.image == p.truth or p.delta_psnr >= 0 or p.delta_lpips >= 0 for p in wrong
    ):
        raise ValueError("Wrong-to-wrong transitions differ from the official record")
    fig = plt.figure(figsize=(6.76, 2.76))
    ax = fig.add_axes((0.111, 0.188, 0.856, 0.766))
    ax.set(
        xlim=(-26.5, 22.5),
        ylim=(-0.335, 0.55),
        xticks=(-20, -10, 0, 10, 20),
        yticks=(-0.2, 0, 0.2, 0.4),
    )
    ax.grid(True, color="#E6E8E5", linewidth=0.45, zorder=0)
    ax.axhline(0, color="#87918F", lw=0.78, zorder=1)
    ax.axvline(0, color="#87918F", lw=0.78, zorder=1)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)
    for edge in ("left", "bottom"):
        ax.spines[edge].set_color("#84908F")
        ax.spines[edge].set_linewidth(0.65)
    ax.tick_params(axis="both", labelsize=7.9, length=3, width=0.6, color="#84908F")
    ax.scatter(
        [p.delta_psnr for p in corrected],
        [p.delta_lpips for p in corrected],
        s=21,
        marker="o",
        facecolor="#69A190",
        edgecolor="#275D51",
        linewidth=0.52,
        alpha=0.84,
        zorder=3,
    )
    ax.scatter(
        [p.delta_psnr for p in wrong],
        [p.delta_lpips for p in wrong],
        s=36,
        marker="D",
        facecolor="none",
        edgecolor=RUST,
        linewidth=1.1,
        zorder=4,
    )
    ax.scatter(
        [0],
        [0],
        s=44,
        marker="s",
        facecolor="white",
        edgecolor=INK,
        linewidth=1.0,
        zorder=4,
    )
    callout(
        ax,
        f"{same} kept the same expert\nNo change on either metric",
        (0, 0),
        (-20, 0.18),
        INK,
    )
    callout(
        ax,
        f"{len(corrected)} switched to the correct expert\nBoth scores improved",
        (11.87, 0.16),
        (2, 0.382),
        GREEN,
    )
    ax.annotate(
        f"{len(wrong)} switched between wrong experts",
        xy=(-23.2, -0.285),
        xytext=(-19.7, -0.238),
        ha="left",
        va="center",
        fontsize=8.0,
        color=RUST,
        arrowprops=dict(arrowstyle="-", color=RUST, lw=0.70),
    )
    ax.set_xlabel("PSNR gain (dB)", fontsize=8.9, labelpad=3)
    ax.set_ylabel("LPIPS reduction", fontsize=8.9, labelpad=4)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        type=Path,
        required=True,
        help="Root of the repository containing the official reports",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs(args.repo)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    for filename, draw in (("figure5", route_figure), ("figure6", paired_figure)):
        fig = draw(pairs)
        fig.savefig(
            args.output_dir / f"{filename}.pdf",
            format="pdf",
            metadata={
                "Title": filename,
                "Author": "Anonymous Authors",
                "CreationDate": None,
                "ModDate": None,
            },
        )
        fig.savefig(args.output_dir / f"{filename}.png", dpi=210, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
