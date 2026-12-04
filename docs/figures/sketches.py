"""Make the hand-drawn problem sketches of the application pages.

Run from the project root:

    python docs/figures/sketches.py            # every sketch
    python docs/figures/sketches.py job_shop   # only these

The sketches go to docs/assets/figures/ as sketch-<name>.svg. They are committed, so building the
docs does not need this script.
"""

import sys
from pathlib import Path

import numpy as np
from sketch import Sketch

OUT = Path(__file__).resolve().parent.parent / "assets" / "figures"


def job_shop():
    """A small schedule: 3 jobs on 3 machines, as a Gantt chart with its makespan."""
    s = Sketch(720, 280, seed=5)
    colors = {"J1": "blue", "J2": "green", "J3": "yellow"}
    # (job, machine, start, duration) of a feasible schedule with makespan 9
    operations = [
        ("J1", 0, 0, 3),
        ("J1", 1, 3, 2),
        ("J1", 2, 5, 2),
        ("J2", 1, 0, 3),
        ("J2", 2, 3, 2),
        ("J2", 0, 5, 3),
        ("J3", 2, 0, 3),
        ("J3", 0, 3, 2),
        ("J3", 1, 5, 4),
    ]
    left, unit, row, top = 110, 58, 62, 40

    for machine in range(3):
        s.text(left - 18, top + machine * row + row / 2, f"M{machine + 1}", size=19, anchor="end")
    for job, machine, start, duration in operations:
        x = left + start * unit + 2
        y = top + machine * row + 8
        s.rect(x, y, duration * unit - 4, row - 16, color=colors[job], label=job)

    axis_y = top + 3 * row + 10
    s.arrow(left, axis_y, left + 9.6 * unit, axis_y, width=1.8, head=11)
    for t in range(10):
        s.line(left + t * unit, axis_y - 5, left + t * unit, axis_y + 5, width=1.4)
        s.text(left + t * unit, axis_y + 18, t, size=14)
    s.text(left + 9.6 * unit + 8, axis_y, "time", size=15, anchor="start")

    makespan_x = left + 9 * unit
    for y in range(top - 6, axis_y - 8, 16):
        s.line(makespan_x, y, makespan_x, y + 8, color="red", width=2)
    s.text(makespan_x, top - 18, "makespan = 9", size=16, color="#e03131")
    return s


def economic_dispatch():
    """Generators with different cost curves feed a bus. The load gets the power, the rest is lost."""
    s = Sketch(720, 400, seed=3)
    colors = ["blue", "green", "yellow", "violet"]
    rows = [50, 135, 220, 305]
    bus_x = 430
    # schematic units: (lowest output, highest output, cost a + b P + c P^2), all on shared scales
    units = [
        (0.10, 1.00, 0.05, 0.15, 0.55),
        (0.35, 0.80, 0.30, 0.30, 0.90),
        (0.05, 0.55, 0.10, 0.20, 3.00),
        (0.45, 0.90, 0.40, 0.60, 0.30),
    ]

    for i in range(4):
        y = rows[i]
        color = colors[i]
        s.circle(70, y, 32, color=color, label=f"G{i + 1}", size=20)

        # a small cost curve over the unit's own output range
        x0, y0 = 120, y + 26
        s.line(x0, y0, x0 + 70, y0, width=1.4)
        s.line(x0, y0, x0, y0 - 50, width=1.4)
        low, high, a, b, c = units[i]
        power = np.linspace(low, high, 6)
        cost = a + b * power + c * power**2
        curve = np.column_stack([x0 + 4 + 62 * power, y0 - 46 * cost / 1.25])
        s.curve(curve, color=color, width=2.2)

        s.arrow(220, y - 8, bus_x - 6, y - 8)
        s.text(320, y - 26, f"P{i + 1}", size=16)
    s.text(120, 14, "fuel cost ($/h)", size=13, anchor="start", color="#495057")
    s.text(155, rows[0] + 40, "output (MW)", size=13, color="#495057")

    s.line(bus_x, 20, bus_x, 330, width=4)
    s.text(bus_x, 350, "bus", size=15)
    s.arrow(bus_x + 6, 178, 530, 178)
    s.text(485, 160, "delivered", size=13, color="#495057")
    s.rect(540, 130, 150, 96, color="red", label="load")
    s.text(615, 250, "demand", size=17)
    s.arrow(bus_x + 6, 290, 500, 290, color="gray", width=1.6, head=10)
    s.text(508, 290, "losses", size=15, anchor="start", color="#495057")
    s.text(580, 340, "generation = demand + losses", size=15)
    s.text(360, 385, "meet the demand at the lowest total cost", size=15, color="#495057")
    return s


def pid_tuning():
    """A feedback loop: set point, error, PID controller, plant and the measured output."""
    s = Sketch(720, 260, seed=4)
    y_mid = 100
    junction = 90

    s.text(44, y_mid - 36, "set point", size=15)
    s.arrow(10, y_mid, junction - 17, y_mid)
    s.circle(junction, y_mid, 16, color="gray")
    s.text(junction - 24, y_mid - 14, "+", size=18)
    s.text(junction + 14, y_mid + 30, "-", size=22)

    s.arrow(junction + 17, y_mid, 218, y_mid)
    s.text(160, y_mid - 18, "e", size=16)
    s.text(162, y_mid + 18, "set point - y", size=13, color="#495057")
    s.rect(220, y_mid - 40, 150, 80, color="blue", label="PID")
    s.text(295, y_mid - 56, "Kp, Ki, Kd", size=15, color="#1971c2")

    s.arrow(372, y_mid, 448, y_mid)
    s.text(410, y_mid - 18, "u", size=18)
    s.rect(450, y_mid - 40, 150, 80, color="green", label="plant")

    s.arrow(602, y_mid, 700, y_mid)
    s.text(660, y_mid - 18, "y", size=18)

    # the measured output goes back to the comparison, and to the D term of the controller
    s.line(650, y_mid, 650, 210, width=1.8)
    s.line(650, 210, junction, 210, width=1.8)
    s.arrow(junction, 210, junction, y_mid + 18)
    s.circle(295, 210, 4, color=None, fill="#1e1e1e", width=1)
    s.arrow(295, 206, 295, y_mid + 42, width=1.6, head=10)
    s.text(305, 175, "y for the D term", size=13, anchor="start", color="#495057")
    s.text(470, 232, "measured output", size=15)
    return s


def portfolio():
    """Return against risk: single portfolios below a curved front of best trade-offs."""
    s = Sketch(640, 380, seed=6)
    left, bottom = 80, 320

    s.arrow(left, bottom, 600, bottom, width=1.8)
    s.arrow(left, bottom, left, 30, width=1.8)
    s.text(560, bottom + 24, "risk", size=17)
    s.text(left - 10, 22, "return", size=17, anchor="start")

    # the front: the most return for each level of risk
    t = np.linspace(0, 1, 9)
    front = np.column_stack([120 + 430 * t**1.6, 280 - 220 * np.sqrt(t)])
    s.curve(front, color="gray", width=3)
    s.text(600, 40, "unconstrained efficient frontier", size=16, anchor="end", color="#495057")

    # ordinary portfolios: more risk than needed for their return
    for _ in range(14):
        x = s.rng.uniform(200, 560)
        top = 280 - 220 * np.sqrt(((x - 120) / 430) ** (1 / 1.6))
        y = s.rng.uniform(top + 25, 300)
        if 300 < x < 560 and 115 < y < 192:
            continue  # keep the labels of the blue point clear
        s.circle(x, y, 7, color="gray", width=1.4)

    # one portfolio of 10 assets, and the frontier straight above it
    x, y = 330, 152
    frontier_y = 280 - 220 * np.sqrt(((x - 120) / 430) ** (1 / 1.6))
    for dash_y in range(int(frontier_y) + 6, y - 12, 10):
        s.line(x, dash_y, x, dash_y + 5, color="blue", width=1.6)
    s.circle(x, y, 9, color="blue", width=1.6)
    s.text(x - 14, y + 22, "one portfolio of 10 assets", size=14, anchor="start", color="#1971c2")
    s.text(x + 12, (frontier_y + y) / 2, "higher return at the same risk", size=14, anchor="start",
           color="#495057")
    return s


def supply_chain():
    """Candidate warehouse sites, some open (small or large, green or not), serving customers."""
    s = Sketch(660, 360, seed=9)
    # (x, y, size, green): size 0 closed, 1 small, 2 large
    sites = [
        (140, 110, 2, False),
        (330, 80, 0, True),
        (520, 120, 1, True),
        (230, 250, 0, False),
        (440, 260, 2, True),
    ]
    customers = [
        (60, 60), (90, 170), (200, 40), (190, 160), (280, 140), (380, 170), (470, 50), (590, 60),
        (600, 190), (560, 300), (380, 320), (300, 310), (150, 290), (60, 260),
    ]

    open_sites = []
    for x, y, size, _ in sites:
        if size > 0:
            open_sites.append((x, y))
    for cx, cy in customers:  # each customer to its nearest open site
        distances = []
        for x, y in open_sites:
            distances.append((cx - x) ** 2 + (cy - y) ** 2)
        x, y = open_sites[int(np.argmin(distances))]
        s.line(cx, cy, x, y, color="gray", width=1.2, strokes=1)
    for cx, cy in customers:
        s.circle(cx, cy, 8, color="blue", width=1.4)

    for x, y, size, green in sites:
        color = "green" if green else "violet"
        if size == 0:
            s.rect(x - 14, y - 14, 28, 28, color="gray", width=1.4)
            s.text(x, y + 30, "closed", size=13, color="#495057")
        else:
            half = 20 if size == 1 else 30
            s.rect(x - half, y - half, 2 * half, 2 * half, color=color, width=2,
                   label="small" if size == 1 else "large", size=13)

    s.rect(20, 330, 18, 18, color="green", width=1.4)
    s.text(46, 339, "green energy", size=13, anchor="start")
    s.rect(170, 330, 18, 18, color="violet", width=1.4)
    s.text(196, 339, "grid energy", size=13, anchor="start")
    s.circle(329, 339, 8, color="blue", width=1.4)
    s.text(346, 339, "customer", size=13, anchor="start")
    return s


def system_identification():
    """Input and output of an unknown system, and a menu of candidate terms with a few chosen."""
    s = Sketch(720, 400, seed=11)

    # a slow input wave, the unknown system, and its output wave
    t = np.linspace(0, 1, 12)
    s.curve(np.column_stack([30 + 150 * t, 90 - 28 * np.sin(5 * t) - 10 * t]), color=None, stroke="#495057",
            width=2.2)
    s.text(105, 140, "measured input u", size=16)
    s.arrow(195, 85, 270, 85)
    s.rect(280, 40, 170, 90, color="gray", label="system ?", size=20)
    s.arrow(460, 85, 535, 85)
    s.curve(np.column_stack([545 + 150 * t, 85 - 30 * np.sin(9 * t) * np.cos(3 * t)]), stroke="#1971c2",
            width=2.2)
    s.text(620, 140, "measured output y", size=16, color="#1971c2")

    # the candidate terms: the search picks some, least squares gives their coefficients
    terms = [
        ("1", False), ("y(t-1)", True), ("y(t-2)", False), ("u(t-1)", True), ("u(t-2)", True),
        ("y(t-1)²", False), ("y(t-1) u(t-1)", True), ("y(t-2)²", True), ("u(t-1) u(t-2)", False), ("...", False),
    ]
    left, top, w, h, gap_x, gap_y = 30, 200, 124, 44, 12, 20
    for i, (name, chosen) in enumerate(terms):
        x = left + (i % 5) * (w + gap_x)
        y = top + (i // 5) * (h + gap_y)
        if name == "...":
            s.text(x + w / 2, y + h / 2, name, size=20)
            continue
        s.rect(x, y, w, h, color="green" if chosen else "gray", width=2.2 if chosen else 1.4,
               label=name, size=15)
        if chosen:  # a check mark in the corner
            s.polyline([(x + w - 20, y - 10), (x + w - 14, y - 4), (x + w - 3, y - 17)], stroke="#2f9e44",
                       width=2.6)
    s.text(360, 172, "build candidate terms from earlier samples of u and y", size=16, color="#495057")
    s.text(360, 345, "Five terms selected. Least squares fits their coefficients.", size=16)
    return s


def vrptw():
    """Three routes from a depot, each customer with its time window, and the giant tour they come from."""
    s = Sketch(720, 440, seed=4)
    depot = (360, 175)
    # each route: its color and its customers as (number, x, y, time window)
    routes = [
        ("blue", [(1, 170, 70, "[8, 9]"), (2, 90, 160, "[10, 11]"), (3, 200, 230, "[12, 14]")]),
        ("green", [(4, 480, 60, "[8, 10]"), (5, 620, 120, "[11, 12]"), (6, 560, 250, "[13, 15]")]),
        ("yellow", [(7, 300, 320, "[9, 10]"), (8, 430, 320, "[12, 13]")]),
    ]

    for color, customers in routes:
        stops = [depot]
        for _, x, y, _ in customers:
            stops.append((x, y))
        stops.append(depot)
        for k in range(len(stops) - 1):
            (x1, y1), (x2, y2) = stops[k], stops[k + 1]
            v = np.array([x2 - x1, y2 - y1], dtype=float)
            v /= np.linalg.norm(v)
            gap1 = 32 if k == 0 else 20
            gap2 = 32 if k == len(stops) - 2 else 20
            s.arrow(x1 + gap1 * v[0], y1 + gap1 * v[1], x2 - gap2 * v[0], y2 - gap2 * v[1], width=1.6, head=10)
        for number, x, y, window in customers:
            s.circle(x, y, 17, color=color, label=number, size=16)
            away = np.array([x - depot[0], y - depot[1]], dtype=float)
            away /= np.linalg.norm(away)  # the window goes on the side away from the depot
            if number == 1:  # the first window is spelled out
                s.text(x, y - 36, f"{window}: service may start from 8 to 9", size=13, color="#495057")
            else:
                s.text(x + 54 * away[0], y + 36 * away[1], window, size=13, color="#495057")

    s.rect(depot[0] - 28, depot[1] - 22, 56, 44, color="red", label="depot", size=14)

    # the giant tour, cut into the three routes
    top, left, box = 385, 175, 44
    s.text(left - 14, top + box / 2, "giant tour", size=15, anchor="end")
    position = 0
    for color, customers in routes:
        for number, _, _, _ in customers:
            s.rect(left + position * box, top, box - 4, box - 4, color=color, label=number, size=16)
            position += 1
        if position < 8:
            x = left + position * box - 2
            s.line(x, top - 8, x, top + box + 4, color="red", width=2.2)
    s.text(left + 8 * box + 12, top + box / 2 - 10, "split where capacity", size=14, anchor="start")
    s.text(left + 8 * box + 12, top + box / 2 + 10, "and time windows allow", size=14, anchor="start")
    return s


def antenna_array():
    """A thinned array of elements, some on and some off, and its pattern with the peak side lobe level."""
    s = Sketch(720, 420, seed=3)
    left, right, base, top = 70, 650, 250, 30
    center = (left + right) / 2

    # the pattern: a tall main beam in the middle and smaller side lobes that fall off
    s.arrow(left, base, right + 20, base, width=1.8, head=11)
    s.text(right + 18, base + 20, "angle", size=15, anchor="end")
    s.arrow(left, base, left, top - 4, width=1.8, head=11)
    s.text(left - 8, top - 16, "relative amplitude", size=15, anchor="start")
    s.text(right + 18, top - 16, "illustrative radiation pattern", size=15, anchor="end", color="#495057")
    s.text(center, base + 16, "broadside", size=15)
    lobe_width = 46
    s.curve([(center - lobe_width, base), (center - 26, 110), (center, top + 10), (center + 26, 110),
             (center + lobe_width, base)], color="blue", width=2.4)
    heights = [70, 52, 66, 40, 48, 30]  # uneven side lobes, as a thinned array has
    for side in (-1, 1):
        x = center + side * lobe_width
        for h in heights:
            w = 40
            pts = [(x, base), (x + side * w / 2, base - h), (x + side * w, base)]
            s.curve(pts, color="green", width=1.8)
            x += side * w
    peak_y = base - max(heights)
    for x in range(left, right, 18):
        if abs(x - center) > lobe_width - 4:
            s.line(x, peak_y, x + 9, peak_y, color="red", width=2)
    s.text(center + 60, top + 14, "main beam", size=16, anchor="start", color="#1971c2")
    s.text(left + 4, peak_y - 22, "peak side lobe level", size=16, anchor="start", color="#e03131")
    s.text(right - 4, base - 92, "side lobes", size=16, anchor="end", color="#2f9e44")

    # the array: 20 places in a row, half a wavelength apart, symmetric about the center
    half = [1, 1, 1, 0, 1, 1, 0, 1, 0, 1]  # center first, the edge stays on
    row = half[::-1] + half
    y = 330
    step = 29
    x0 = center - step * (len(row) - 1) / 2
    for i, on in enumerate(row):
        if on:
            s.rect(x0 + i * step - 10, y - 10, 20, 20, color="blue", width=1.6)
        else:
            s.rect(x0 + i * step - 10, y - 10, 20, 20, color="gray", width=1.2)
    s.line(center, y - 22, center, y + 22, color="gray", width=1.2)
    s.text(center, y - 33, "example symmetric layout", size=15, color="#495057")
    s.rect(200, 380, 18, 18, color="blue", width=1.4)
    s.text(226, 389, "on", size=15, anchor="start")
    s.rect(290, 380, 18, 18, color="gray", width=1.2)
    s.text(316, 389, "off", size=15, anchor="start")
    s.text(380, 389, "spacing: half a wavelength", size=15, anchor="start")
    return s


def water_network():
    """A reservoir feeds two loops of pipes, each pipe with its diameter, each node with its pressure head."""
    s = Sketch(720, 400, seed=5)
    # nodes: (x, y, pressure head in m of the design printed on the page)
    nodes = {
        2: (300, 90, 53.25),
        3: (130, 90, 30.46),
        4: (300, 210, 43.45),
        5: (130, 210, 33.80),
        6: (300, 330, 30.44),
        7: (130, 330, 30.55),
    }
    # pipes: (from, to, line width for its diameter)
    pipes = [(2, 3, 3), (2, 4, 7), (4, 5, 1.5), (4, 6, 7), (6, 7, 3), (3, 5, 3), (5, 7, 1)]
    reservoir = (430, 90)
    lowest = 100.0
    for _, _, head in nodes.values():
        lowest = min(lowest, head)

    s.line(reservoir[0] - 28, reservoir[1], nodes[2][0], nodes[2][1], width=9, color="blue")
    for a, b, width in pipes:
        (x1, y1, _), (x2, y2, _) = nodes[a], nodes[b]
        s.line(x1, y1, x2, y2, width=width, color="blue")
    for x, y, head in nodes.values():
        s.circle(x, y, 15, color="yellow" if head < 31 else "green", width=1.6)
        label = f"{head:.2f} m"
        if head == lowest:
            s.circle(x, y, 23, color=None, stroke="#e03131", width=1.8)
            label = f"{head:.2f} m (lowest)"
        s.text(x + 22, y - 24, label, size=14, anchor="start", color="#495057")
    s.rect(reservoir[0] - 28, reservoir[1] - 40, 56, 60, color="teal")
    s.text(reservoir[0], reservoir[1] + 40, "reservoir", size=15)
    s.text(215, 385, "at least 30 m of pressure at every node", size=15)

    # the pipe sizes of this design: wider pipes cost more
    left, top = 470, 175
    s.text(left + 115, top - 62, "pipe sizes used in this design", size=14)
    s.text(left + 105, top - 30, "diameter (in)", size=12, color="#495057")
    s.text(left + 190, top - 30, "cost ($/m)", size=12, color="#495057")
    sizes = [(1, 2, 1), (4, 11, 1.5), (10, 32, 3), (16, 90, 7), (18, 130, 9)]
    for i, (inches, cost, width) in enumerate(sizes):
        y = top + 34 * i
        s.line(left, y, left + 60, y, width=width, color="blue")
        s.text(left + 105, y, inches, size=14)
        s.text(left + 190, y, cost, size=14, color="#495057")

    s.circle(left + 8, 360, 8, color="yellow", width=1.4)
    s.text(left + 24, 360, "less than 1 m above the limit", size=13, anchor="start")
    return s


def graph_coloring():
    """One small graph twice: a conflict-free coloring with 3 colors, and 2 colors with conflicts."""
    s = Sketch(720, 360, seed=6)
    # vertex positions inside one panel, and the edges
    points = [(90, 70), (230, 70), (290, 180), (230, 290), (90, 290), (30, 180), (160, 180)]
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (6, 0), (6, 2), (6, 4), (6, 1)]
    names = ["blue", "green", "yellow"]
    panels = [
        (40, [0, 1, 0, 1, 0, 1, 2], "3 colors: no conflict"),
        (400, [0, 1, 0, 1, 0, 1, 0], "this 2-coloring: 3 conflicts"),
    ]
    for left, colors, title in panels:
        for a, b in edges:
            (x1, y1), (x2, y2) = points[a], points[b]
            conflict = colors[a] == colors[b]
            s.line(left + x1, y1, left + x2, y2, color="red" if conflict else None, width=3.2 if conflict else 2.0,
                   strokes=1)
            if conflict:  # a cross, so the conflicts can be counted without color
                mx, my = left + (x1 + x2) / 2, (y1 + y2) / 2
                s.line(mx - 7, my - 7, mx + 7, my + 7, width=2.2, strokes=1)
                s.line(mx - 7, my + 7, mx + 7, my - 7, width=2.2, strokes=1)
        for v, (x, y) in enumerate(points):
            s.circle(left + x, y, 22, color=names[colors[v]], label=v + 1, size=16)
        s.text(left + 160, 340, title, size=18)
    return s


def inventory():
    """A supplier, a warehouse and four shops, and the (s, S) rule of the warehouse."""
    s = Sketch(840, 360, seed=5)
    s.rect(10, 125, 100, 60, color="gray", label="supplier", size=16)
    s.rect(190, 115, 112, 80, color="violet", label="warehouse", size=16)
    s.arrow(114, 155, 184, 155, width=1.6, head=10)
    s.text(149, 140, "5 days", size=13, color="#495057")

    shops = [40, 120, 200, 280]
    for k, y in enumerate(shops):
        s.rect(372, y - 25, 80, 50, color="blue", label=f"shop {k + 1}", size=15)
        s.arrow(306, 155 + 0.1 * (y - 155), 366, y, width=1.6, head=10)
        s.arrow(456, y, 494, y, width=1.2, head=8, color="gray")
        s.circle(510, y, 9, color="yellow", width=1.4)
    s.text(280, 22, "2 days to every shop", size=13, color="#495057")
    s.text(510, 322, "random demand", size=13)
    s.text(510, 340, "(lost when empty)", size=13, color="#495057")

    # the (s, S) rule of the warehouse: its inventory position over the days
    left, right, base = 612, 826, 250
    big_s, small_s = 80, 190
    s.arrow(left, base, left, 46, width=1.4, head=9)
    s.arrow(left, base, right + 6, base, width=1.4, head=9)
    s.text(left - 6, 32, "inventory position", size=13, anchor="start")
    s.text(right + 6, base + 16, "day", size=13, anchor="end")
    s.line(left, big_s, right, big_s, color="green", width=1.4)
    s.line(left, small_s, right, small_s, color="red", width=1.4)
    s.text(right, big_s - 12, "S, order-up-to level", size=13, anchor="end", color="#2b8a3e")
    s.text(right, small_s + 14, "s, reorder point", size=13, anchor="end", color="#c92a2a")

    review_x, review_y = 700, 205  # the first daily review at or below s
    s.polyline([(left, big_s), (review_x, review_y)], color="blue", width=1.8)
    s.line(review_x, review_y, review_x, big_s, color="blue", width=1.8)
    s.polyline([(review_x, big_s), (right, 165)], color="blue", width=1.8)
    s.circle(review_x, review_y, 4, color=None, fill="#1971c2", stroke="#1971c2", width=1)
    s.text(review_x + 6, 168, "order placed", size=13, anchor="start", color="#1971c2")
    s.text(719, 290, "warehouse: order up to S", size=13)
    s.text(719, 308, "when the position is at or below s", size=13)
    return s


def tsp():
    """A tour with two crossing edges, and the 2-opt move that removes the crossing."""
    s = Sketch(720, 420, seed=7)
    angles = np.linspace(0, 2 * np.pi, 8, endpoint=False) - np.pi / 2
    radius = 95
    before = [0, 1, 2, 5, 4, 3, 6, 7]
    after = [0, 1, 2, 3, 4, 5, 6, 7]
    removed = [{2, 5}, {3, 6}]  # the two crossing edges
    added = [{2, 3}, {5, 6}]  # the two edges that replace them
    panels = [(180, before, "a tour with a crossing"), (540, after, "after one 2-opt move")]

    for center_x, tour, title in panels:
        cities = []
        for a in angles:
            cities.append((center_x + radius * np.cos(a), 160 + radius * np.sin(a)))
        for k in range(8):
            i, j = tour[k], tour[(k + 1) % 8]
            if {i, j} in removed:
                s.line(*cities[i], *cities[j], color="red", width=2.6)
            elif {i, j} in added:
                s.line(*cities[i], *cities[j], color="green", width=2.6)
            else:
                s.line(*cities[i], *cities[j], width=1.6)
        for i, (x, y) in enumerate(cities):
            s.circle(x, y, 15, color="blue", label=str(i), size=15)
        s.text(center_x, 290, title, size=17)

    # the tour as a permutation, before and after: the middle part is reversed
    box, top = 36, 335
    for row, (left, tour) in enumerate([(30, before), (420, after)]):
        for k, city in enumerate(tour):
            color = ("red" if row == 0 else "green") if 3 <= k <= 5 else "gray"
            s.rect(left + k * box, top, box - 4, box - 4, color=color, label=str(city), size=15)
        # a bracket under the reversed part
        x1, x2, y = left + 3 * box, left + 6 * box - 4, top + box + 4
        s.polyline([(x1, y), (x1, y + 8), (x2, y + 8), (x2, y)], stroke="#495057", width=1.4)
    s.arrow(330, top + 16, 405, top + 16, width=1.6, head=10)
    s.text(368, top - 14, "reverse 5, 4, 3", size=14, color="#495057")
    return s


def project_scheduling():
    """Five activities with precedence arrows, and their schedule as a resource profile under the capacity."""
    s = Sketch(840, 370, seed=6)
    colors = {"A": "blue", "B": "green", "C": "yellow", "D": "violet", "E": "teal"}

    # the network: each activity with its duration and the workers it needs
    nodes = {"A": (70, 90), "B": (70, 230), "C": (210, 90), "D": (210, 230), "E": (330, 160)}
    labels = {"A": "3 days, 2", "B": "2 days, 2", "C": "2 days, 4", "D": "3 days, 1", "E": "2 days, 2"}
    arrows = [("A", "C"), ("B", "D"), ("C", "E"), ("D", "E")]
    for a, b in arrows:
        (x1, y1), (x2, y2) = nodes[a], nodes[b]
        dx, dy = x2 - x1, y2 - y1
        length = (dx * dx + dy * dy) ** 0.5
        s.arrow(x1 + 30 * dx / length, y1 + 30 * dy / length, x2 - 32 * dx / length, y2 - 32 * dy / length,
                width=1.8, head=11)
    for name, (x, y) in nodes.items():
        s.circle(x, y, 26, color=colors[name], label=name, size=18)
        s.text(x, y + 44, labels[name], size=13, color="#495057")
    s.text(200, 305, "duration, workers needed", size=14, color="#495057")

    # the schedule: (activity, start, duration, workers, level) stacked under the capacity of 4 workers.
    # D moves down when A ends, so the top of the stack always shows the workers in use.
    blocks = [
        ("A", 0, 3, 2, 0),
        ("B", 0, 2, 2, 2),
        ("D", 2, 1, 1, 2),
        ("D", 3, 2, 1, 0),
        ("C", 5, 2, 4, 0),
        ("E", 7, 2, 2, 0),
    ]
    left, bottom, unit, height = 420, 262, 34, 42
    for name, start, duration, workers, level in blocks:
        s.rect(left + start * unit + 1, bottom - (level + workers) * height + 1, duration * unit - 2,
               workers * height - 2, color=colors[name], label=name, size=16)
    s.arrow(left, bottom, left + 9.7 * unit, bottom, width=1.6, head=10)
    s.arrow(left, bottom, left, bottom - 4.8 * height, width=1.6, head=10)
    for t in [0, 2, 3, 5, 7, 9]:
        s.line(left + t * unit, bottom - 4, left + t * unit, bottom + 4, width=1.4)
        s.text(left + t * unit, bottom + 18, t, size=13)
    s.text(left + 4 * unit, bottom - 2.6 * height, "C ready,", size=13, color="#495057")
    s.text(left + 4 * unit, bottom - 2.2 * height, "waits", size=13, color="#495057")
    s.text(left + 4.5 * unit, bottom + 42, "days", size=15)
    s.text(left, bottom - 4.8 * height - 14, "workers", size=15)

    cap_y = bottom - 4 * height
    for x in range(left, int(left + 9.4 * unit), 16):
        s.line(x, cap_y, x + 8, cap_y, color="red", width=2)
    s.text(left + 9.5 * unit, cap_y + 2, "capacity 4", size=14, color="#e03131", anchor="start")
    s.text(left + 4.5 * unit, bottom + 66, "C waits until D ends: makespan 9, not 7", size=14, color="#e03131")
    return s


SKETCHES = {
    "job_shop": job_shop,
    "economic_dispatch": economic_dispatch,
    "pid_tuning": pid_tuning,
    "portfolio": portfolio,
    "supply_chain": supply_chain,
    "system_identification": system_identification,
    "vrptw": vrptw,
    "antenna_array": antenna_array,
    "water_network": water_network,
    "graph_coloring": graph_coloring,
    "inventory": inventory,
    "tsp": tsp,
    "project_scheduling": project_scheduling,
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(SKETCHES)
    for name in names:
        path = OUT / f"sketch-{name.replace('_', '-')}.svg"
        SKETCHES[name]().save(path)
        print(path)
