"""Reproduce Figures 5 and 6 of the fixed-expert analysis from paired official records."""

import argparse
from dataclasses import dataclass
import json
from math import isclose
from pathlib import Path
from statistics import mean
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPORT_STEM = "foundir_official_vlm_router_v4_{}_4x2_2026-11-05.json"
INPUT_REPORT = "foundir_fullstack_official_input_baseline_3x2_terminal_2026-11-06.json"
LABELS = ("blur", "noise", "haze", "rain", "lowlight")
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


def load_report(repo, name):
    relative = Path("reports", name)
    if (repo / relative).is_file():
        return json.loads((repo / relative).read_bytes())
    # Sparse Git checkouts may have the original tracked report only in HEAD.
    data = subprocess.check_output(
        ["git", "-C", str(repo), "show", f"HEAD:{relative.as_posix()}"]
    )
    return json.loads(data)


def load_pairs(repo, terminal):
    plan = load_report(repo, REPORT_STEM.format("route_plan"))["decisions"]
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


def quality_axes():
    fig = plt.figure(figsize=(6.76, 2.76))
    ax = fig.add_axes((0.111, 0.188, 0.856, 0.766))
    ax.grid(True, color="#E6E8E5", linewidth=0.45, zorder=0)
    ax.axvline(0, color="#87918F", lw=0.78, zorder=1)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)
    for edge in ("left", "bottom"):
        ax.spines[edge].set_color("#84908F")
        ax.spines[edge].set_linewidth(0.65)
    ax.tick_params(axis="both", labelsize=7.9, length=3, width=0.6, color="#84908F")
    return fig, ax


def expert_gain_figure(comparison, known_rows):
    fig, ax = quality_axes()
    ax.set(xlim=(-3.5, 15.3), ylim=(25, 85), xticks=(-3, 0, 3, 6, 9, 12, 15),
           yticks=(30, 40, 50, 60, 70, 80))
    categories = [
        ("01Blur", "Blur", (1.4, 53)),
        ("05Noise", "Noise", (.60, 33.5)),
        ("08Haze", "Haze", (7.32, 64.0)),
        ("10Rain", "Rain", (7.55, 78.0)),
        ("14Lowlight", "Low light", (10.0, 51.8)),
    ]
    if set(comparison) != {key for key, _, _ in categories}:
        raise ValueError("Unexpected categories in the untreated-input evaluation")
    for key, name, label_position in categories:
        entry = comparison[key]
        raw = entry["input"]
        expert = entry["known_class_reference"]
        rows = [row for row in known_rows if row["category"] == key]
        if len(rows) != raw["count"] or not rows:
            raise ValueError(f"Count mismatch for {name}")
        for metric in ("psnr", "lpips"):
            if not isclose(mean(r[metric] for r in rows), expert[metric], abs_tol=1e-5):
                raise ValueError(f"Expert {metric} disagrees with the terminal report for {name}")
        gain = expert["psnr"] - raw["psnr"]
        reduction = 100 * (raw["lpips"] - expert["lpips"]) / raw["lpips"]
        if not (isclose(gain, entry["expert_psnr_gain_db"], abs_tol=1e-5)
                and isclose(reduction, entry["expert_lpips_reduction_percent"], abs_tol=1e-5)):
            raise ValueError(f"Recomputed gain disagrees with the input report for {name}")
        if gain >= 0 and reduction >= 0:
            ax.scatter(gain, reduction, s=21, marker="o", facecolor="#69A190",
                       edgecolor="#275D51", linewidth=.52, alpha=.84, zorder=3)
            tone = GREEN
        else:
            ax.scatter(gain, reduction, s=36, marker="D", facecolor="none",
                       edgecolor=RUST, linewidth=1.1, zorder=4)
            tone = RUST
        if name == "Blur":
            callout(ax, f"Blur\nPSNR falls by {abs(gain):.2f} dB", (gain, reduction), label_position, tone)
        elif name == "Low light":
            callout(ax, f"Low light\nPSNR rises by {gain:.2f} dB", (gain, reduction), label_position, tone)
        else:
            ax.annotate(name, (gain, reduction), xytext=label_position, textcoords="data",
                        fontsize=8.1, ha="left", va="center", color=tone)
    ax.set_xlabel("PSNR gain over input (dB)", fontsize=8.9, labelpad=3)
    ax.set_ylabel("LPIPS reduction from input (%)", fontsize=8.9, labelpad=4)
    return fig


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
    fig, ax = quality_axes()
    ax.set(
        xlim=(-26.5, 22.5),
        ylim=(-0.335, 0.55),
        xticks=(-20, -10, 0, 10, 20),
        yticks=(-0.2, 0, 0.2, 0.4),
    )
    ax.axhline(0, color="#87918F", lw=0.78, zorder=1)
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
    terminal = load_report(args.repo, REPORT_STEM.format("terminal"))["arms"]
    pairs = load_pairs(args.repo, terminal)
    comparison = load_report(args.repo, INPUT_REPORT)["comparison"]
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
    figures = (("figure5", expert_gain_figure(comparison, terminal["known_class_reference"]["rows"])),
               ("figure6", paired_figure(pairs)))
    for filename, fig in figures:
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
