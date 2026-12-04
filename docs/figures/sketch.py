"""Hand-drawn SVG figures with solid pastel fills.

Shapes get a slightly rough outline drawn twice, like a quick pen sketch, over a solid
fill. The jitter comes from a seeded generator, so the same script always writes the same
file. Only NumPy is needed.

    from sketch import Sketch

    s = Sketch(640, 360, seed=1)
    s.rect(40, 40, 160, 80, color="blue", label="start")
    s.arrow(200, 80, 320, 80)
    s.circle(380, 80, 40, color="green", label="G1")
    s.text(320, 330, "A title", size=26)
    s.save("figure.svg")

Colors are names from PALETTE (a pastel fill with a darker stroke) or any CSS color. Text
uses a handwritten font stack. To embed a font file, pass its path as font_path.
"""

import base64
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

PALETTE = {
    "blue": ("#a5d8ff", "#1971c2"),
    "green": ("#b2f2bb", "#2f9e44"),
    "yellow": ("#ffec99", "#e8a400"),
    "red": ("#ffc9c9", "#e03131"),
    "violet": ("#d0bfff", "#6741d9"),
    "teal": ("#96f2d7", "#0c8599"),
    "gray": ("#e9ecef", "#495057"),
}
INK = "#1e1e1e"
FONT_STACK = 'Excalifont, Virgil, "Segoe Print", "Comic Sans MS", cursive'


def _colors(color, fill, stroke):
    """Return (fill, stroke) from a palette name, with explicit values taking priority."""
    base_fill, base_stroke = PALETTE.get(color, (color, INK)) if color else ("none", INK)
    return fill or base_fill, stroke or base_stroke


def _smooth_path(points, closed=False):
    """SVG path through the points as a Catmull-Rom spline (cubic Bezier segments)."""
    p = np.asarray(points, dtype=float)
    if closed:
        p = np.vstack([p[-1], p, p[0], p[1]])
    else:
        p = np.vstack([p[0], p, p[-1]])
    d = [f"M{p[1, 0]:.1f},{p[1, 1]:.1f}"]
    for i in range(1, len(p) - 2):
        c1 = p[i] + (p[i + 1] - p[i - 1]) / 6
        c2 = p[i + 1] - (p[i + 2] - p[i]) / 6
        d.append(f"C{c1[0]:.1f},{c1[1]:.1f} {c2[0]:.1f},{c2[1]:.1f} {p[i + 1, 0]:.1f},{p[i + 1, 1]:.1f}")
    return " ".join(d)


EXCALIFONT = Path(__file__).resolve().parent.parent / "assets" / "fonts" / "Excalifont-Regular.woff2"


class Sketch:
    """A canvas that collects rough shapes and writes them as one SVG file.

    width, height: size in pixels.
    seed: seed of the jitter, so output is reproducible.
    roughness: scale of the jitter (0 gives clean shapes).
    background: a CSS color, or None for a transparent background.
    font_path: a .woff2, .woff, .ttf or .otf file embedded in the SVG, used before the
        fallback font stack. The default is Excalifont (docs/assets/fonts, OFL license).
        None embeds nothing.
    """

    def __init__(self, width, height, seed=0, roughness=1.0, background="white", font_path=EXCALIFONT):
        self.width, self.height = width, height
        self.rng = np.random.default_rng(seed)
        self.roughness = roughness
        self.background = background
        self.font_path = font_path
        self.items = []

    def _jitter(self, scale, size=None):
        return self.rng.uniform(-scale, scale, size) * self.roughness

    def _stroke(self, d, stroke, width):
        self.items.append(
            f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{width}" '
            'stroke-linecap="round" stroke-linejoin="round"/>'
        )

    def _fill(self, d, fill):
        if fill and fill != "none":
            self.items.append(f'<path d="{d}" fill="{fill}" stroke="none"/>')

    def _rough_segment(self, a, b):
        """One slightly curved stroke from a to b, as an SVG path string."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        length = np.hypot(*(b - a))
        off = min(3.0, 0.02 * length + 0.8)
        normal = np.array([a[1] - b[1], b[0] - a[0]]) / max(length, 1e-9)
        bow = self._jitter(min(7.0, 0.025 * length + 0.8))
        a2 = a + self._jitter(off, 2)
        b2 = b + self._jitter(off, 2)
        c1 = a + (b - a) * self.rng.uniform(0.3, 0.45) + normal * bow + self._jitter(off * 0.5, 2)
        c2 = a + (b - a) * self.rng.uniform(0.55, 0.7) + normal * bow + self._jitter(off * 0.5, 2)
        return (f"M{a2[0]:.1f},{a2[1]:.1f} C{c1[0]:.1f},{c1[1]:.1f} "
                f"{c2[0]:.1f},{c2[1]:.1f} {b2[0]:.1f},{b2[1]:.1f}")

    def line(self, x1, y1, x2, y2, stroke=INK, width=2.0, color=None, strokes=2):
        """A rough straight line, drawn as two strokes (strokes=1 for a single clean one)."""
        stroke = _colors(color, None, None)[1] if color else stroke
        for _ in range(strokes):
            self._stroke(self._rough_segment((x1, y1), (x2, y2)), stroke, width)

    def polyline(self, points, color=None, fill=None, stroke=None, width=2.0, closed=False):
        """Straight rough segments through the points, filled when closed and a fill is set."""
        fill, stroke = _colors(color, fill, stroke)
        pts = [tuple(p) for p in points]
        if closed:
            jittered = np.asarray(pts, float) + self._jitter(1.5, (len(pts), 2))
            self._fill("M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in jittered) + " Z", fill)
            pts = pts + [pts[0]]
        for a, b in zip(pts[:-1], pts[1:], strict=True):
            for _ in range(2):
                self._stroke(self._rough_segment(a, b), stroke, width)

    def curve(self, points, color=None, fill=None, stroke=None, width=2.0, closed=False):
        """A smooth rough curve through the points, drawn twice with small offsets."""
        fill, stroke = _colors(color, fill, stroke)
        pts = np.asarray(points, float)
        if closed:
            self._fill(_smooth_path(pts + self._jitter(1.0, pts.shape), closed=True), fill)
        for _ in range(2):
            self._stroke(_smooth_path(pts + self._jitter(1.5, pts.shape), closed), stroke, width)

    def rect(self, x, y, w, h, color="blue", fill=None, stroke=None, width=2.0, label=None, size=18):
        """A rough rectangle with a solid fill and an optional centered label."""
        self.polyline([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], color, fill, stroke, width, closed=True)
        if label:
            self.text(x + w / 2, y + h / 2, label, size=size)

    def ellipse(self, cx, cy, rx, ry, color="blue", fill=None, stroke=None, width=2.0, label=None, size=18):
        """A rough ellipse with a solid fill and an optional centered label."""
        fill, stroke = _colors(color, fill, stroke)
        n = 12
        for k in range(3):
            # The first pass is the fill, the next two are strokes that overshoot their start.
            start = self.rng.uniform(0, 2 * np.pi)
            span = 2 * np.pi if k == 0 else 2 * np.pi + self.rng.uniform(0.2, 0.5)
            t = start + np.linspace(0, span, n + (0 if k == 0 else 2), endpoint=k != 0)
            scale = 1 + self._jitter(0.04, len(t))
            pts = np.column_stack([cx + rx * scale * np.cos(t), cy + ry * scale * np.sin(t)])
            if k == 0:
                self._fill(_smooth_path(pts, closed=True), fill)
            else:
                self._stroke(_smooth_path(pts), stroke, width)
        if label:
            self.text(cx, cy, label, size=size)

    def circle(self, cx, cy, r, color="blue", fill=None, stroke=None, width=2.0, label=None, size=18):
        """A rough circle with a solid fill and an optional centered label."""
        self.ellipse(cx, cy, r, r, color, fill, stroke, width, label, size)

    def arrow(self, x1, y1, x2, y2, color=None, stroke=INK, width=2.0, head=14, bend=0.0):
        """A rough arrow from (x1, y1) to (x2, y2). bend curves the shaft sideways (a share of its length)."""
        stroke = _colors(color, None, None)[1] if color else stroke
        a, b = np.array([x1, y1], float), np.array([x2, y2], float)
        if bend:
            normal = np.array([a[1] - b[1], b[0] - a[0]])
            mid = (a + b) / 2 + normal * bend
            self.curve([a, mid, b], stroke=stroke, width=width)
            direction = b - (mid + b) / 2
        else:
            self.line(x1, y1, x2, y2, stroke, width)
            direction = b - a
        angle = np.arctan2(direction[1], direction[0])
        for side in (-1, 1):
            t = angle + np.pi + side * np.radians(28)
            tip = b + head * np.array([np.cos(t), np.sin(t)])
            self._stroke(self._rough_segment(b, tip), stroke, width)

    def text(self, x, y, s, size=18, color=INK, anchor="middle", weight="normal"):
        """A label centered vertically on y. anchor is start, middle or end."""
        self.items.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
            f'dominant-baseline="central" font-weight="{weight}">{escape(str(s))}</text>'
        )

    def _style(self):
        family = FONT_STACK
        face = ""
        if self.font_path:
            path = Path(self.font_path)
            kind = {".woff2": "woff2", ".woff": "woff", ".ttf": "truetype", ".otf": "opentype"}[path.suffix.lower()]
            data = base64.b64encode(path.read_bytes()).decode("ascii")
            face = (f'@font-face {{ font-family: "SketchFont"; '
                    f'src: url(data:font/{path.suffix[1:].lower()};base64,{data}) format("{kind}"); }}\n')
            family = '"SketchFont", ' + family
        return f"<style>\n{face}text {{ font-family: {family}; }}\n</style>"

    def svg(self):
        """The drawing as an SVG string."""
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
                f'viewBox="0 0 {self.width} {self.height}">')
        body = [head, self._style()]
        if self.background:
            body.append(f'<rect width="100%" height="100%" fill="{self.background}"/>')
        return "\n".join(body + self.items + ["</svg>\n"])

    def save(self, path):
        """Write the SVG file."""
        Path(path).write_text(self.svg(), encoding="utf-8")
