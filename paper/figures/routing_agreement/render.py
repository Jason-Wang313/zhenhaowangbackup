"""Render the rain-and-haze routing example from local assets."""

import argparse
from hashlib import sha256
from io import BytesIO
from math import atan2, cos, sin
from pathlib import Path
import tarfile

from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from icons import draw_icon, draw_defect_tags

# Coordinates are measured from the top left of the original 1500 x 1620 sheets.
SHEETS = {
    "rain": (
        (58, 1014, 497, 1183),
        "b4df51cb3b52c68f998742511affcd2e5d458fa9e57b01e7d33bd0c57c11ca77",
    ),
    "haze": (
        (74, 97, 484, 255),
        "1145dd376a1a8c7978d4c3a3095b09d67c567619f2f5157812d35153e7e82ae2",
    ),
}
SOURCE_DIR = "reports/qwen_multidegradation_real_sanity_inputs_v2"


def from_archive(archive_path):
    """Read and validate only the two named members. Never extract to disk."""
    expected = {f"{SOURCE_DIR}/{name}.jpg": name for name in SHEETS}
    crops = {}
    with tarfile.open(archive_path, "r|gz") as archive:
        for entry in archive:
            name = expected.get(entry.name.removeprefix("./"))
            if name is None or not entry.isfile():
                continue
            box, digest = SHEETS[name]
            with archive.extractfile(entry) as member:
                raw = member.read()
            if sha256(raw).hexdigest() != digest:
                raise ValueError(f"Unexpected contact sheet content in {entry.name}")
            with Image.open(BytesIO(raw)) as image:
                crops[name] = image.crop(box).convert("RGB")
            if len(crops) == len(expected):
                break
    missing = SHEETS.keys() - crops.keys()
    if missing:
        raise ValueError(
            f"Missing archived contact sheet(s): {', '.join(sorted(missing))}"
        )
    return crops


def from_directory(crop_dir):
    crops = {}
    for name in SHEETS:
        with Image.open(crop_dir / f"{name}_crop.png") as image:
            crops[name] = image.convert("RGB")
    return crops


def render(crops, font_dir, output):
    W, H = 704, 310
    c = Canvas(str(output), pagesize=(W, H), pageCompression=1, invariant=1)
    c.setTitle("When two predictions agree on a restoration plan")
    c.setAuthor("Anonymous Authors")
    c.setLineCap(1)
    c.setLineJoin(1)
    for n, f in (("Hand", "comic.ttf"), ("HandBold", "comicbd.ttf")):
        pdfmetrics.registerFont(TTFont(n, str(font_dir / f)))
    ink = "#1E2023"
    gray = "#545862"
    outline = "#929398"
    cream = "#FCF4DF"
    yellow = "#FFE79A"
    lavender = "#F0F0FA"
    lilac = "#CDCEEB"
    neutral = "#F9F8FB"
    cool = "#E1DEEA"
    plum = "#514563"

    def label(x, y, s, size=12, face="Hand", color=ink, align="left"):
        c.setFillColor(HexColor(color))
        c.setFont(face, size)
        {
            "left": c.drawString,
            "center": c.drawCentredString,
            "right": c.drawRightString,
        }[align](x, H - y, s)

    def rect(x, y, w, h, fill, border=None, lw=0.8):
        c.setFillColor(HexColor(fill))
        if border:
            c.setStrokeColor(HexColor(border))
            c.setLineWidth(lw)
        c.rect(x, H - y - h, w, h, fill=1, stroke=int(border is not None))

    def path(points, color=ink, lw=1.3):
        p = c.beginPath()
        p.moveTo(points[0][0], H - points[0][1])
        for x, y in points[1:]:
            p.lineTo(x, H - y)
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(lw)
        c.drawPath(p)

    def arrow(points, color=ink, lw=1.4, tip=5):
        path(points, color, lw)
        (x, y), (ex, ey) = points[-2:]
        a = atan2(ey - y, ex - x)
        p = c.beginPath()
        p.moveTo(ex, H - ey)
        for sign in (-1, 1):
            p.lineTo(
                ex - tip * cos(a + sign * 0.48), H - (ey - tip * sin(a + sign * 0.48))
            )
        p.close()
        c.setFillColor(HexColor(color))
        c.drawPath(p, stroke=0, fill=1)

    def panel(x, y, w, h, body, band, title):
        r = 9.5
        c.saveState()
        p = c.beginPath()
        p.roundRect(x, H - y - h, w, h, r)
        c.clipPath(p, fill=0, stroke=0)
        rect(x, y, w, h, body)
        rect(x, y, w, 26, band)
        c.restoreState()
        c.setStrokeColor(HexColor(outline))
        c.setLineWidth(0.85)
        c.roundRect(x, H - y - h, w, h, r, fill=0, stroke=1)
        label(x + w / 2, y + 18, title, 14.2, "HandBold", align="center")

    def icon(name, x, y, size):
        draw_icon(c, name, x, H - y, size)

    def photo(name, x, y, w, h):
        source = crops[name]
        iw, ih = source.size
        factor = max(w / iw, h / ih)
        rw, rh = iw * factor, ih * factor
        c.saveState()
        p = c.beginPath()
        p.rect(x, H - y - h, w, h)
        c.clipPath(p, fill=0, stroke=0)
        c.drawImage(
            ImageReader(source), x + (w - rw) / 2, H - y - h + (h - rh) / 2, rw, rh
        )
        c.restoreState()
        c.setLineWidth(0.8)
        c.setStrokeColor(HexColor("#626A72"))
        c.rect(x, H - y - h, w, h, fill=0, stroke=1)

    # The top spread pairs actual visual cues with the held-fixed test input.
    panel(73, 6, 558, 97, cream, yellow, "The same defect prediction in both cases")
    photo("rain", 88, 42, 107, 42)
    photo("haze", 202, 42, 107, 42)
    label(141.5, 97, "Rain", 10.7, align="center")
    label(255.5, 97, "Haze", 10.7, align="center")
    path([(325, 43), (325, 90)], "#CBBE9B", 0.7)
    draw_defect_tags(c, 371, H - 64, 62)
    label(411, 57, "Per-defect prediction", 12.8, "HandBold")
    label(411, 80, "Rain and haze", 16.2, "HandBold", plum)

    # One shared stem forks into the two counterfactual whole-image labels.
    path([(352, 103), (352, 113)], "#47494C", 1.5)
    label(352, 132, "Whole-image prediction", 13.8, "HandBold", align="center")
    left, right = 173.5, 530.5
    c.setStrokeColor(HexColor("#484A50"))
    c.setLineWidth(1.35)
    for a, b, side in [(left, 266, -1), (right, 438, 1)]:
        p = c.beginPath()
        p.moveTo(b, H - 127)
        p.lineTo(a - side * 7, H - 127)
        p.curveTo(a - side * 3, H - 127, a, H - 128, a, H - 134)
        p.lineTo(a, H - 149)
        c.drawPath(p)
        arrow([(a, 145), (a, 151)], color="#484A50", lw=1.3, tip=5.1)

    # Bottom two spreads use the same illustrative language but different actions.
    panel(9, 153, 329, 148, lavender, lilac, "Rain and haze")
    panel(352, 153, 343, 148, neutral, cool, "Rain only")
    label(173.5, 199, "Both predictions agree.", 12.8, "HandBold", align="center")
    icon("remove_rain", 87, 237, 52)
    icon("remove_haze", 255, 237, 52)
    arrow([(126, 237), (214, 237)], "#515665", 1.45, 6)
    label(170, 230, "then", 10.5, color=gray, align="center")
    label(87, 282, "Remove rain", 13.2, "HandBold", align="center")
    label(255, 282, "Remove haze", 13.2, "HandBold", align="center")

    label(523.5, 199, "No full plan is accepted.", 12.8, "HandBold", align="center")
    icon("brighten", 389, 231, 37)
    icon("keep_original", 389, 276, 39)
    label(419, 227, "Brighten only", 12.6, "HandBold")
    label(419, 243, "if low light ranks first or exposure ≤ 0.15.", 10.15)
    path([(418, 253), (680, 253)], "#D6D5DD", 0.65)
    label(419, 280, "Otherwise, keep the input", 12.6, "HandBold")

    c.showPage()
    c.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    photos = parser.add_mutually_exclusive_group(required=True)
    photos.add_argument(
        "--archive",
        type=Path,
        help="Gzipped source archive with the original project contact sheets",
    )
    photos.add_argument(
        "--crop-dir",
        type=Path,
        help="Directory containing rain_crop.png and haze_crop.png",
    )
    parser.add_argument(
        "--font-dir",
        type=Path,
        required=True,
        help="Directory with licensed comic.ttf and comicbd.ttf",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output vector PDF")
    parser.add_argument(
        "--preview",
        type=Path,
        help="Optional RGB preview PNG at 1.9 pixels per PDF point",
    )
    args = parser.parse_args()
    crops = (
        from_archive(args.archive) if args.archive else from_directory(args.crop_dir)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    render(crops, args.font_dir, args.output)
    if args.preview:
        import pymupdf

        args.preview.parent.mkdir(parents=True, exist_ok=True)
        with pymupdf.open(args.output) as pdf:
            pdf[0].get_pixmap(matrix=pymupdf.Matrix(1.9, 1.9), alpha=False).save(
                args.preview
            )


if __name__ == "__main__":
    main()
