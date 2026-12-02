"""Small, transparent vector drawings for the restoration-plan diagram."""

from math import cos, radians, sin
from reportlab.lib.colors import HexColor

INK = "#283431"
SLATE = "#688595"
LIGHT_BLUE = "#C5DCE7"
SAGE = "#A9C9BA"
SAND = "#F8DF9A"
CREAM = "#FFF0CC"
PEACH = "#E9A799"
LILAC = "#C6BFD8"


def _path(c, points, *, fill=None, stroke=INK, width=1.65):
    path = c.beginPath()
    path.moveTo(*points[0])
    for point in points[1:]:
        if len(point) == 2:
            path.lineTo(*point)
        else:
            path.curveTo(*point)
    if fill is not None:
        path.close()
        c.setFillColor(HexColor(fill))
    if stroke is not None:
        c.setLineWidth(width)
        c.setStrokeColor(HexColor(stroke))
    c.drawPath(path, stroke=int(stroke is not None), fill=int(fill is not None))


def _circle(c, x, y, radius, fill, *, stroke=INK, width=1.65):
    c.setFillColor(HexColor(fill))
    if stroke is not None:
        c.setLineWidth(width)
        c.setStrokeColor(HexColor(stroke))
    c.circle(x, y, radius, stroke=int(stroke is not None), fill=1)


def _rain(c):
    # Two planes on a pitched roof anchor the diagonal streaks in a real scene.
    _path(
        c, [(2, 9), (16, 22), (25, 16), (40, 6), (25, 5), (15, 16), (6, 6)], fill=SLATE
    )
    _path(c, [(16, 22), (34, 22), (46, 10), (39, 9), (24, 16)], fill=LIGHT_BLUE)
    _path(c, [(6, 6), (15, 15), (24, 6), (24, 3.7), (6, 3.7)], fill="#B9CBC7")
    _path(c, [(10, 8), (14, 12)], stroke="#667C78", width=1)
    for x, y, length in [(8, 34, 7), (15, 41, 9), (22, 34, 7), (4.5, 24, 5)]:
        _path(c, [(x, y), (x - 2.8, y - length)], stroke="#47636E", width=1.9)
    # Tilted eraser; its diagonal band reads even when reproduced at 22 pt.
    _path(
        c,
        [
            (24.5, 28),
            (34.3, 41),
            (36, 43.5, 37.7, 43.6, 39.5, 42.2),
            (44, 38.6),
            (45.6, 37.3, 45.7, 35.7, 44.4, 34),
            (35.4, 22.4),
            (31.1, 22.4),
        ],
        fill=PEACH,
    )
    _path(
        c,
        [(24.5, 28), (29.4, 34.6), (39.2, 27.2), (35.4, 22.4), (31.1, 22.4)],
        fill=CREAM,
    )
    _path(c, [(29.3, 20), (25.3, 20)], stroke=SLATE, width=1.2)


def _haze(c):
    # Far ridge is lighter, nearer ridge is darker; lifting fog uncovers both.
    _circle(c, 16, 30.6, 6.2, SAND, width=1.25)
    _path(
        c,
        [
            (3, 15),
            (10, 23),
            (14, 22),
            (22.5, 33),
            (37, 17),
            (43, 14.8),
            (44, 10.1),
            (3, 10.1),
        ],
        fill="#CDC7DD",
    )
    _path(
        c,
        [(5, 11.8), (17.5, 24.5), (22, 19.5), (26, 21.5), (37.5, 10.8), (5, 9.1)],
        fill=SAGE,
    )
    _path(c, [(17.5, 24.5), (16.5, 18), (20.4, 19.3)], stroke="#647E75", width=1.05)
    # Flat warm contours stand out from the blue-green rock.
    _path(
        c,
        [(3.5, 14), (9, 15.7, 15, 13.4, 20, 14.7), (26, 16.2, 31, 16.2, 34, 15.1)],
        stroke=INK,
        width=3.8,
    )
    _path(
        c,
        [(3.5, 14), (9, 15.7, 15, 13.4, 20, 14.7), (26, 16.2, 31, 16.2, 34, 15.1)],
        stroke="#F5E9CE",
        width=2.15,
    )
    _path(
        c,
        [(10, 6), (16, 7.7, 19, 5.3, 24.5, 6.5), (29, 7.5, 34, 7.7, 39.5, 6.7)],
        stroke=INK,
        width=3.45,
    )
    _path(
        c,
        [(10, 6), (16, 7.7, 19, 5.3, 24.5, 6.5), (29, 7.5, 34, 7.7, 39.5, 6.7)],
        stroke="#F5E9CE",
        width=1.85,
    )
    _path(c, [(36, 21), (41, 24, 41.5, 30.5, 40.7, 36)], stroke=INK, width=1.8)
    _path(c, [(36.7, 32.2), (40.6, 37), (44.5, 32.5)], stroke=INK, width=1.75)


def _sun(c):
    # Draw only the visible arc so the low horizon stays open.
    _path(
        c,
        [
            (10.5, 16),
            (10.7, 23, 15.6, 29.1, 23.5, 29.1),
            (31.2, 29.1, 36.5, 22, 36.5, 16),
        ],
        fill=SAND,
    )
    _path(
        c,
        [(14.5, 19.8), (15.4, 23.2, 17.2, 25, 19.4, 25.9)],
        stroke="#FFFAE9",
        width=1.8,
    )
    for angle in (12, 46, 82, 116, 151, 173):
        a = radians(angle)
        x, y = 23.5, 16
        _path(
            c,
            [
                (x + 16.5 * cos(a), y + 16.5 * sin(a)),
                (x + 20.8 * cos(a), y + 20.8 * sin(a)),
            ],
            stroke="#946843",
            width=1.8,
        )
    _path(
        c,
        [(3, 15.8), (14, 17.1, 16, 14.9, 24.2, 15.4), (32, 16, 39, 15.2, 45, 16.1)],
        stroke=INK,
        width=1.9,
    )
    _path(
        c,
        [
            (8.3, 10.3),
            (14, 11.2, 20, 9.2, 27, 10.4),
            (31, 11.3, 35.6, 11.1, 39.1, 10.2),
        ],
        stroke="#69847C",
        width=1.6,
    )
    _path(
        c, [(17, 5.8), (21.5, 5.2, 24.5, 5.2, 28.5, 6.1)], stroke="#69847C", width=1.25
    )


def _keep(c):
    c.saveState()
    c.translate(21, 24)
    c.rotate(6)
    c.setLineWidth(1.6)
    c.setStrokeColor(HexColor(INK))
    c.setFillColor(HexColor(LILAC))
    c.roundRect(-17, -11, 34, 25, 1.8, fill=1, stroke=1)
    c.restoreState()
    _path(c, [(6, 32), (40, 32), (40, 7.8), (6, 7.8)], fill="#F3F1E8")
    _path(c, [(9, 29), (37, 29), (37, 12.8), (9, 12.8)], fill=LIGHT_BLUE, stroke=None)
    _circle(c, 14.4, 24.5, 2.4, SAND, stroke=None)
    _path(
        c,
        [
            (9, 13),
            (17.1, 20.8),
            (20.6, 17.3),
            (25.3, 23.4),
            (37, 13),
            (37, 12.3),
            (9, 12.3),
        ],
        fill=SAGE,
        width=1.05,
    )
    _circle(c, 37.2, 9.4, 7.8, CREAM, width=1.65)
    for y in (7.5, 11.4):
        _path(c, [(33.9, y), (40.6, y)], stroke=INK, width=1.6)


_DRAW = {
    "remove rain": _rain,
    "remove haze": _haze,
    "brighten": _sun,
    "keep original": _keep,
}
_ALIAS = {
    "derain": "remove rain",
    "rain": "remove rain",
    "dehaze": "remove haze",
    "haze": "remove haze",
    "brighten only": "brighten",
    "sun": "brighten",
    "keep": "keep original",
    "identity": "keep original",
    "original": "keep original",
}


def draw_icon(canvas, name, cx, cy, size):
    """Draw a scalable icon centered at (cx, cy), using normal PDF y-up coordinates."""
    key = name.lower().replace("_", " ").replace("-", " ").strip()
    draw = _DRAW[_ALIAS.get(key, key)]
    canvas.saveState()
    canvas.translate(cx - size / 2, cy - size / 2)
    canvas.scale(size / 48, size / 48)
    canvas.setLineJoin(1)
    canvas.setLineCap(1)
    draw(canvas)
    canvas.restoreState()


def draw_defect_tags(canvas, cx, cy, size):
    """Two individually checked weather tags, rain above and haze below."""
    c = canvas
    c.saveState()
    c.translate(cx, cy)
    c.scale(size / 64, size / 64)
    c.setLineJoin(1)
    c.setLineCap(1)
    stroke = "#39484C"

    def tag(x, y, tilt, fill, kind):
        c.saveState()
        c.translate(x, y)
        c.rotate(tilt)
        shape = c.beginPath()
        shape.moveTo(-17, 10)
        shape.lineTo(13, 10)
        shape.lineTo(21, 2)
        shape.curveTo(22, 1, 22, -1, 21, -2)
        shape.lineTo(13, -10)
        shape.lineTo(-17, -10)
        shape.curveTo(-20, -10, -20, -9, -20, -7)
        shape.lineTo(-20, 7)
        shape.curveTo(-20, 9, -20, 10, -17, 10)
        shape.close()
        c.setLineWidth(1.25)
        c.setStrokeColor(HexColor(stroke))
        c.setFillColor(HexColor(fill))
        c.drawPath(shape, fill=1, stroke=1)
        if kind == "rain":
            drop = c.beginPath()
            drop.moveTo(-9.6, 6.6)
            drop.curveTo(-11.1, 3.5, -15, 0.0, -14.2, -2.6)
            drop.curveTo(-13.2, -7.8, -5.7, -6.8, -5.3, -2.7)
            drop.curveTo(-4.9, 0.1, -8.3, 4.0, -9.6, 6.6)
            drop.close()
            c.setFillColor(HexColor("#79A7BC"))
            c.setLineWidth(0.93)
            c.drawPath(drop, fill=1, stroke=1)
            c.setStrokeColor(HexColor("#F6FAF9"))
            c.setLineWidth(0.8)
            c.line(-12.3, -0.7, -11.4, 1.2)
        else:
            c.setStrokeColor(HexColor("#69677F"))
            c.setLineWidth(1.22)
            for left, right, yy in [(-15, -5, 4), (-16, -3, 0), (-13, -4, -4)]:
                band = c.beginPath()
                band.moveTo(left, yy)
                band.curveTo(left + 3, yy + 2, right - 2, yy - 1.4, right, yy + 0.3)
                c.drawPath(band)
        c.setStrokeColor(HexColor("#36574D"))
        c.setLineWidth(1.85)
        tick = c.beginPath()
        tick.moveTo(-0.5, -0.8)
        tick.lineTo(2.6, -3.6)
        tick.lineTo(8.7, 3.3)
        c.drawPath(tick)
        c.setFillColor(HexColor("#FAF5E7"))
        c.setStrokeColor(HexColor(stroke))
        c.setLineWidth(0.8)
        c.circle(15, 0.2, 1.35, stroke=1, fill=1)
        c.restoreState()

    tag(-8, 8.4, 7.5, "#D6E6EC", "rain")
    tag(7, -8.6, -5.0, "#E4DBEE", "haze")
    c.restoreState()
