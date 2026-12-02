"""Draw the two hundred-image plates from the paired selector decisions."""

from collections import Counter

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Rectangle


INK = "#28282D"
QUIET = "#56565B"
TITLE_FONT = "Comic Sans MS"
MARKS = {
    "retained": dict(marker="o", s=18, facecolors="#CED3D3", edgecolors="#6F7B7F", linewidths=.55),
    "corrected": dict(marker="D", s=21, facecolors="#ECAB42", edgecolors="#89591F", linewidths=.65),
    "wrong": dict(marker="x", s=21, color="#765371", linewidths=1.25),
}


def rounded(ax, x, y, w, h, radius, fill, stroke, lw=.65):
    patch = FancyBboxPatch((x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=fill, edgecolor=stroke, linewidth=lw)
    ax.add_patch(patch)
    return patch


def cue(ax, x, y, category):
    """Small text-free cues for noise and streaks, recognizable in print."""
    rounded(ax, x - 10, y - 8, 20, 16, 2.3, "#FFFCF6", "#4E4A45", .82)
    if category == "rain":
        for dx, dy in [(-6, -4), (0, -4), (6, -4), (-3, 2), (3, 2), (8, 2)]:
            ax.plot([x + dx, x + dx - 2.0], [y + dy, y + dy + 4],
                    linewidth=.9, solid_capstyle="round", color="#565E75")
    else:
        for row, pattern in enumerate(["110010", "001101", "100010", "011101"]):
            for col, digit in enumerate(pattern):
                if digit == "1":
                    ax.add_patch(Rectangle((x - 7.6 + 2.65 * col, y - 5.25 + row * 2.85),
                                           1.6, 1.65, linewidth=0, facecolor="#5B5550"))


def draw_panel(ax, x, title, rows, body, band, outline, font):
    card = rounded(ax, x, 2, 234, 139, 5.0, body, outline)
    header = Rectangle((x, 2), 234, 25, color=band, linewidth=0)
    header.set_clip_path(card)
    ax.add_patch(header)
    # Redraw the outline over the clipped band.
    rounded(ax, x, 2, 234, 139, 5.0, "none", outline)
    cue(ax, x + 18, 14.5, title.lower())
    ax.text(x + 35, 14.5, title, va="center", fontsize=13.5, weight="bold", family=font, color=INK)
    ax.text(x + 223, 14.5, f"Correct out of {len(rows)}", va="center", ha="right", fontsize=8.0, color=QUIET)

    before = sum(p.image == p.truth for p in rows)
    after = sum(p.conditional == p.truth for p in rows)
    corrected = [p for p in rows if p.image != p.truth and p.conditional == p.truth]
    losses = [p for p in rows if p.image == p.truth and p.conditional != p.truth]
    if len(rows) != 100 or losses:
        raise ValueError("The published comparison uses 100 images per plate and no lost correct choices")
    ax.text(x + 13, 43.5, "Image only", va="center", fontsize=8.65, color=QUIET)
    ax.text(x + 65, 43.5, str(before), va="center", fontsize=14.0, weight="bold", color=INK)
    ax.annotate("", xy=(x + 120, 43.5), xytext=(x + 97, 43.5),
                arrowprops=dict(arrowstyle="-|>", color="#6C6864", linewidth=.95, mutation_scale=8))
    ax.text(x + 131, 43.5, "With VLM", va="center", fontsize=8.65, color=QUIET)
    ax.text(x + 221, 43.5, str(after), va="center", ha="right", fontsize=14.0, weight="bold", color=INK)

    outcomes = ["retained"] * before + ["corrected"] * len(corrected) + ["wrong"] * (len(rows) - after)
    for state, style in MARKS.items():
        indices = [i for i, v in enumerate(outcomes) if v == state]
        ax.scatter([x + 15 + (i // 5) * 10.7 for i in indices],
                   [64 + (i % 5) * 9.2 for i in indices], **style)
    ax.plot([x + 12, x + 222], [112, 112], linewidth=.45, color=outline)
    sources = Counter(p.image for p in corrected)
    if set(sources) != {"blur", "haze"}:
        raise ValueError("Review the annotation for new source experts")
    label = f"Previously sent to blur ({sources['blur']}) or haze ({sources['haze']})"
    ax.scatter([x + 15], [126], **MARKS["corrected"])
    ax.text(x + 24, 126, label, fontsize=8.35, va="center", color=INK)


def route_figure(pairs):
    by_category = {k: [p for p in pairs if p.truth == k] for k in ("blur", "noise", "haze", "rain", "lowlight")}
    if sum(map(len, by_category.values())) != len(pairs):
        raise ValueError("Unexpected benchmark category")
    other_labels = ("blur", "haze", "lowlight")
    for label in other_labels:
        if any(p.image != label or p.conditional != label for p in by_category[label]):
            raise ValueError(f"The unchanged-category description no longer applies to {label}")
    font = TITLE_FONT if TITLE_FONT in font_manager.get_font_names() else "DejaVu Sans"
    fig = plt.figure(figsize=(480 / 72, 187 / 72), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 480), ylim=(187, 0))
    ax.axis("off")
    draw_panel(ax, 2, "Noise", by_category["noise"], "#FBF5E5", "#FBE39F", "#A79A79", font)
    draw_panel(ax, 244, "Rain", by_category["rain"], "#F5F3FA", "#DBD7ED", "#9E99AD", font)
    legend = [(8, "retained", "Correct with both"),
              (141, "corrected", "Correct only with VLM features"),
              (351, "wrong", "Wrong with both")]
    for x, state, label in legend:
        ax.scatter([x], [154], **MARKS[state])
        ax.text(x + 9, 154, label, va="center", fontsize=8.0, color=INK)
    ax.plot([2, 478], [165, 165], linewidth=.55, color="#CDCBC4")
    ax.text(3, 177.5, "Correct on every image", fontsize=9.0, family=font,
            weight="bold", color=INK, va="center")
    for x, label, title in zip([157, 265, 367], other_labels, ["Blur", "Haze", "Low light"]):
        n = len(by_category[label])
        ax.text(x, 177.5, f"{title}  {n}/{n}", va="center", fontsize=8.4, color=INK)
    return fig
