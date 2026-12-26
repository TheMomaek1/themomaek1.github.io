"""Paint every picture on the site.

    pip install numpy scipy opencv-python-headless pillow
    python art/paint.py            # all of them
    python art/paint.py plum fish  # just these

Pictures land in assets/ink/. Change a seed to get a different painting in the
same hand. Points that the page draws on in red are written to art/marks.json.
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ink import (Hatch, blur, curve, dab, export, fbm, finish, glaze, lift, noise1, preview,
                 smoothstep, stroke, wash)
from scenery import bank, boat, column, far_range, geese, mourner, pine, ripples, willow

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'assets' / 'ink'
MARKS = HERE / 'marks.json'


def sheet(w, h):
    return np.zeros((h, w), np.float32)


def mark(name, value):
    data = json.loads(MARKS.read_text()) if MARKS.exists() else {}
    data[name] = value
    MARKS.write_text(json.dumps(data, indent=1))


# ---------------------------------------------------------------- landscape

def landscape_layers(seed=1):
    W, H = 2400, 1400
    rng = np.random.default_rng(seed)
    far, mid, near = sheet(W, H), sheet(W, H), sheet(W, H)
    far_range(far, 330, 820, .17, rng, period=520, x0=.32, x1=1.12)
    far_range(far, 520, 930, .26, rng, period=380, x0=.12, x1=1.1)
    far_range(far, 760, 1010, .20, rng, period=300, x0=-.2, x1=.72)
    j = lambda v, s: v + rng.normal(0, s)
    # Three tiers of rock. Ink deepens as the mountain comes forward.
    for cx, top, base, half in [(1340, 400, 860, 110), (1890, 300, 900, 130), (2040, 420, 960, 120),
                                (1450, 300, 880, 110), (1770, 330, 900, 110)]:
        column(mid, j(cx, 20), j(top, 20), base, half, rng, tone=.32, cun=.45, contour=.42, moss=.5,
               sharp=rng.uniform(2, 3.2), behind=[far], mist=.45)
    for cx, top, base, half in [(1610, 125, 1010, 190), (1800, 440, 980, 130), (1440, 470, 980, 130),
                                (1930, 560, 1010, 140), (1300, 600, 1000, 95)]:
        column(mid, j(cx, 16), j(top, 16), base, half, rng, tone=.62, cun=1.15, contour=.86,
               sharp=rng.uniform(2, 3), behind=[far], mist=.42)
    for cx, top, base, half in [(1560, 560, 1040, 120), (1720, 650, 1060, 150), (1390, 700, 1070, 140),
                                (1880, 760, 1080, 130), (1520, 800, 1090, 120), (2060, 740, 1090, 130),
                                (1240, 850, 1080, 80)]:
        column(mid, j(cx, 16), j(top, 16), base, half, rng, tone=.78, cun=1.3, contour=.94, moss=1.4,
               sharp=rng.uniform(2, 3), behind=[far], mist=.3)
    ridges = []
    for cx, top, base, half in [(2330, 600, 1480, 250), (2110, 900, 1500, 200), (2390, 930, 1520, 230),
                                (1950, 1120, 1500, 170), (2210, 1140, 1520, 200)]:
        y = column(near, j(cx, 10), j(top, 16), base, half, rng, tone=.95, cun=1.3, contour=.98, moss=1.3,
                   sharp=2.2, mist=.1, behind=[far, mid])
        ridges.append(y)
    trees = sheet(W, H)
    pine(trees, 2118, ridges[1][2118] + 14, 310, rng, lean=-.75, tiers=6)
    pine(trees, 1972, ridges[3][1972] + 8, 170, rng, lean=-.6, tiers=4)
    # Mist behind the pines, so that they read against the mountain.
    halo = np.clip(blur(trees, 34) * 2.6, 0, .8)
    lift(mid, halo)
    lift(far, halo)
    glaze(near, trees)
    ripples(mid, 250, 1700, 1120, 1330, 26, rng, tone=.32)
    boat(mid, 860, 1190, 78, rng)
    geese(mid, 1165, 270, 32, 5, rng, tone=.55)
    # The cliff stands in mist, so the picture has no bottom edge.
    near *= 1 - smoothstep(.80, .985, np.linspace(0, 1, H))[:, None]
    for layer in (far, mid, near):
        finish(layer, rng)
    return far, mid, near


def landscape():
    layers = landscape_layers()
    for name, layer in zip(('far', 'mid', 'near'), layers):
        export(layer, OUT / f'mountain-{name}.webp')
        # A tighter crop for tall, narrow screens.
        export(layer[60:, 1130:2230], OUT / f'mountain-{name}-tall.webp', quality=68)
    preview(list(layers), HERE / '.preview-mountain.jpg', size=(1500, 875))


# ------------------------------------------------------------------- bamboo

def leaf(ink, x, y, angle, length, width, rng, tone):
    bend = rng.uniform(-.16, .16)
    pts = [(x + np.cos(angle + bend * f) * length * f, y + np.sin(angle + bend * f) * length * f)
           for f in np.linspace(0, 1, 6)]
    stroke(ink, pts, np.array([.10, .55, .95, 1, .82, .55, .28, .05]) * width, rng, tone=tone,
           dry=rng.uniform(.05, .34), rough=.10, pool=.18, load=.25)


def culm(ink, x0, y0, x1, y1, width, joints, rng, tone):
    """A bamboo stem, one stroke per joint. Returns the nodes."""
    f = np.linspace(0, 1, joints + 1) ** .93
    bow = rng.uniform(-.03, .03) * (y0 - y1)
    pts = [np.array([x0 + (x1 - x0) * k + bow * np.sin(np.pi * k), y0 + (y1 - y0) * k]) for k in f]
    for a, b in zip(pts, pts[1:]):
        d = (b - a) / np.linalg.norm(b - a)
        gap = width * .30
        p, q = a + d * gap, b - d * gap
        m = (p + q) / 2 + rng.normal(0, width * .06, 2)
        stroke(ink, [p, m, q], np.array([.98, 1.06, .92, .90, .93, 1.08, 1.0]) * width, rng, tone=tone,
               dry=.62, rough=.07, pool=.35, load=.1)
    for p in pts[1:-1]:
        w = width * 1.25
        stroke(ink, [p + (-w, -w * .28), p + (-w * .4, w * .12), p + (w * .4, w * .12), p + (w, -w * .28)],
               [width * .05, width * .16, width * .16, width * .05], rng, tone=min(1, tone * 1.5), dry=.1, rough=.2)
    return pts


def spray(ink, x, y, side, reach, rng, tone, n=3, rise=1.0):
    """A thin branch and its hanging leaves. Returns the centre of each cluster."""
    out, pts = [], [(x, y)]
    a = -np.pi / 2 + side * (np.pi / 2 - (np.pi / 2 - rng.uniform(.55, 1.05)) * rise)
    for k in range(n):
        ln = reach / n * rng.uniform(.75, 1.3)
        px, py = pts[-1]
        pts.append((px + np.cos(a) * ln, py + np.sin(a) * ln))
        a += side * rng.uniform(.05, .42)
    stroke(ink, pts, [2.8, 2.2, 1.6, .8], rng, tone=tone, dry=.25, rough=.3)
    wind = side * rng.uniform(.10, .55)
    for k in range(1, n + 1):
        px, py = pts[k]
        full = rng.uniform(.75, 1.35) * (1.15 if k == n else .95)
        angs = []
        for i in range(rng.integers(4, 8)):
            # Most leaves hang; a few cross or lift, which keeps the cluster alive.
            spread = rng.normal(0, .42) if rng.random() < .8 else rng.choice([-1, 1]) * rng.uniform(.9, 1.35)
            ang = np.pi / 2 - wind + spread
            if any(abs(ang - o) < .13 for o in angs):
                ang += .2 * rng.choice([-1, 1])
            angs.append(ang)
            ln = rng.uniform(80, 200) * full * (1 - .22 * min(1.4, abs(spread)))
            leaf(ink, px + rng.normal(0, 5), py + rng.normal(0, 5), ang, ln, rng.uniform(7, 14) * full ** .5, rng,
                 tone * rng.choice([1.05, .95, .80, .58], p=[.35, .3, .2, .15]))
        out.append((px + np.cos(np.pi / 2 - wind) * 70, py + np.sin(np.pi / 2 - wind) * 70))
    return out


def bamboo(seed=5):
    W, H = 1200, 1600
    rng = np.random.default_rng(seed)
    back, front = sheet(W, H), sheet(W, H)
    # Pale stems first, as if seen through mist.
    n1 = culm(back, 880, 1640, 800, -40, 15, 7, rng, .24)
    n2 = culm(back, 300, 1640, 395, -40, 12, 8, rng, .18)
    for p, s in [(n1[3], 1), (n1[4], -1), (n1[5], 1), (n2[4], -1), (n2[6], -1)]:
        spray(back, *p, s, 230, rng, .30)
    n3 = culm(front, 560, 1640, 640, -40, 27, 6, rng, .60)
    hubs = []
    for p, s, r in [(n3[5], -1, 330), (n3[4], 1, 350), (n3[3], -1, 300), (n3[2], 1, 200)]:
        hubs += spray(front, *p, s, r, rng, .93, rise=.35 if p is n3[5] else 1)
    lift(back, np.clip(blur(front, 5) * 1.2, 0, .85))
    ink = back.copy()
    glaze(ink, front)
    yy = np.linspace(0, 1, H)[:, None]
    ink *= 1 - .95 * smoothstep(.80, 1.0, yy)
    ink *= smoothstep(0, .13, yy)
    finish(ink, rng)
    export(ink, OUT / 'bamboo.webp', (960, 1280))
    preview(ink, HERE / '.preview-bamboo.jpg', size=(750, 1000))
    mark('bamboo', {'size': [W, H], 'clusters': [[round(a), round(b)] for a, b in hubs],
                    'nodes': [[round(a), round(b)] for a, b in n3]})


# --------------------------------------------------------------------- pond

def lotus(ink, cx, cy, r, rng, tone=.7, squash=.86, notch=None):
    """A lotus leaf from above: one flooded wash, then veins."""
    H, W = ink.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx, dy = xx - cx, (yy - cy) / squash
    th = np.arctan2(dy, dx)
    ring = noise1(720, 90, rng, 4)
    ring = ring * smoothstep(0, 60, np.minimum(np.arange(720), 719 - np.arange(720)))
    k = ((th + np.pi) / (2 * np.pi) * 719).astype(int)
    rr = r * (1 + .09 * ring[k])
    d = np.hypot(dx, dy)
    m = 1 - smoothstep(-3, 3, d - rr)
    notch = rng.uniform(-np.pi, np.pi) if notch is None else notch
    off = np.abs(np.angle(np.exp(1j * (th - notch))))
    m *= smoothstep(.02, .06, off - .05 * d / r)
    pool = fbm((H, W), r * .8, rng, 5)
    glaze(ink, m * tone * (.30 + .85 * smoothstep(.25, .8, pool)) * (.65 + .35 * smoothstep(0, r, d)))
    rim = m * np.exp(-np.abs(d - rr + 5) / 4)
    glaze(ink, rim * tone * .55)
    n = 13
    for i in range(n):
        a = notch + .24 + (2 * np.pi - .48) * i / (n - 1)
        ln = r * rng.uniform(.80, .95)
        p = [(cx + np.cos(a) * ln * f, cy + np.sin(a + .05 * np.sin(3 * f)) * ln * f * squash) for f in (.05, .4, .7, 1)]
        stroke(ink, p, [r * .015, r * .011, r * .007, .5], rng, tone=.75 * tone + .2, dry=.35, rough=.3, pool=0)
        for s in (-1, 1):
            b = a + s * .16
            q = [(cx + np.cos(a) * ln * .62, cy + np.sin(a) * ln * .62 * squash),
                 (cx + np.cos(b) * ln * .97, cy + np.sin(b) * ln * .97 * squash)]
            stroke(ink, q, [r * .007, r * .005, .4], rng, tone=.6 * tone + .15, dry=.4, rough=.3, pool=0)


def pond(seed=4):
    W, H = 1800, 1160
    rng = np.random.default_rng(seed)
    ink = sheet(W, H)
    lotus(ink, 282, 262, 258, rng, tone=.80, notch=.9)
    lotus(ink, 640, 140, 138, rng, tone=.48, notch=1.9)
    lotus(ink, 1512, 890, 246, rng, tone=.86, notch=-2.3)
    lotus(ink, 1180, 1030, 122, rng, tone=.42, notch=-1.2)
    lotus(ink, 1690, 545, 86, rng, tone=.36, notch=2.9)
    for cx, cy, n in [(560, 400, 22), (1290, 800, 24), (1560, 560, 12)]:
        for _ in range(n):
            x, y = cx + rng.normal(0, 80), cy + rng.normal(0, 46)
            r = rng.uniform(3, 9)
            dab(ink, x, y, r * 1.35, r, rng, tone=rng.uniform(.25, .75))
    finish(ink, rng)
    export(ink, OUT / 'pond.webp', (1500, 967))
    preview(ink, HERE / '.preview-pond.jpg', size=(1200, 773))


def fish(seed=8):
    """An ink carp from above, facing right. The page bends it as it swims."""
    W, H = 1200, 560
    rng = np.random.default_rng(seed)
    ink = sheet(W, H)
    cy, x0, L = H / 2, 90, 800
    t = np.linspace(0, 1, 60)
    half = np.interp(t, [0, .03, .08, .16, .28, .42, .58, .74, .88, 1],
                     [.018, .044, .066, .084, .096, .094, .076, .050, .028, .020]) * L
    # Head is at the right: x falls as t grows.
    X = lambda f: x0 + 270 + (1 - f) * L
    # Fins sit under the body: transparent wash and rays.
    def fin(bx, by, ang, ln, spread, rays, tone, k=1.0):
        pts = []
        ends = []
        for i in range(rays):
            f = i / (rays - 1)
            a = ang + (f - .5) * spread
            l = ln * (1 - .42 * f ** 1.6 * k) * rng.uniform(.95, 1.04)
            ends.append((bx + np.cos(a) * l, by + np.sin(a) * l))
            pts.append([(bx, by), (bx + np.cos(a - .05) * l * .5, by + np.sin(a - .05) * l * .5), ends[-1]])
        m = sheet(W, H)
        cv2.fillPoly(m, [np.array([(bx, by)] + ends, np.int32)], 1.0, cv2.LINE_8)
        wash(ink, blur(m, 2.2), tone * .34, rng, edge=.9, edge_w=7, scale=60)
        for p in pts:
            stroke(ink, p, [2.2, 1.7, 1.0, .4], rng, tone=tone, dry=.35, rough=.3, pool=0)
    for s in (-1, 1):
        fin(X(.235), cy + s * half[14] * .82, np.pi - s * .92, 172, .80 * s, 10, .50)
        fin(X(.56), cy + s * half[33] * .80, np.pi - s * .60, 96, .60 * s, 7, .42)
    # Tail: two lobes streaming back.
    for s in (-1, 1):
        for i in range(11):
            f = i / 10
            a = np.pi - s * (.04 + .46 * f)
            ln = 235 * (.62 + .38 * f) * rng.uniform(.95, 1.05)
            bx, by = X(.955), cy + s * (2 + 11 * f)
            p = [(bx, by), (bx + np.cos(a) * ln * .5, by + np.sin(a) * ln * .42),
                 (bx + np.cos(a - s * .06) * ln, by + np.sin(a - s * .06) * ln)]
            stroke(ink, p, [1.5, 6, 10, 7, 1], rng, tone=.13 + .12 * f, dry=.30, rough=.3, pool=.2, load=0)
            stroke(ink, p, [.6, 1.2, 1.0, .4], rng, tone=.50, dry=.36, rough=.3, pool=0, load=.1)
    # Body: lift whatever is beneath, then flood a pale wash with a wet rim.
    outline = np.r_[np.c_[X(t), cy - half], np.c_[X(t[::-1]), cy + half[::-1]]]
    m = sheet(W, H)
    cv2.fillPoly(m, [np.round(outline * 16).astype(np.int32)], 1.0, cv2.LINE_8, 4)
    m = blur(m, 1.4)
    lift(ink, m)
    wash(ink, m, .26, rng, edge=1.3, edge_w=8, scale=110)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    f = 1 - (xx - x0 - 270) / L
    # Sumi patches, bled into the wet body.
    patch = sheet(W, H)
    for pf, pv, rx, ry, tn in [(.10, .15, 40, 30, .9), (.27, -.38, 70, 46, .97), (.41, .42, 66, 38, .92),
                               (.57, -.2, 74, 40, .97), (.74, .15, 60, 30, .9), (.89, 0, 40, 15, .85)]:
        cxp, cyp = X(pf), cy + pv * np.interp(pf, t, half)
        e = np.hypot((xx - cxp) / rx, (yy - cyp) / ry) + (fbm((H, W), 60, rng, 4) - .5) * 1.1
        patch = np.maximum(patch, tn * (1 - smoothstep(.72, 1.05, e)))
    glaze(ink, patch * m * (.72 + .4 * fbm((H, W), 30, rng, 3)))
    # Scales, dorsal line, gill, eyes, barbels.
    ht = Hatch((H, W))
    for i in range(17):
        ff = .27 + i * .036
        hh = np.interp(ff, t, half)
        for q in np.linspace(-.78, .78, 8 if i % 2 else 7):
            if rng.random() < .18:
                continue
            sx, sy = X(ff), cy + q * hh
            r = 11 * (1 - .4 * ff)
            ht.line([(sx + r * .35, sy - r * .62), (sx - r * .45, sy), (sx + r * .35, sy + r * .62)], 1.3, 1.0,
                    rng.uniform(.18, .42))
    glaze(ink, ht.ink(.8) * m)
    stroke(ink, [(X(.24), cy), (X(.45), cy - 2), (X(.70), cy + 1)], [1, 4, 6, 5, 1], rng, tone=.60, dry=.25, rough=.4)
    for s in (-1, 1):
        stroke(ink, [(X(.175), cy + s * 14), (X(.205), cy + s * 40), (X(.185), cy + s * np.interp(.185, t, half) * .94)],
               [.8, 2.4, 1.0], rng, tone=.62, dry=.15, rough=.2)
        ex, ey = X(.085), cy + s * np.interp(.085, t, half) * .86
        stroke(ink, [(ex - 5, ey), (ex + 5, ey - s * 1.5)], 8.5, rng, tone=.98, dry=0, rough=.08)
        stroke(ink, [(X(.012), cy + s * 9), (X(-.022), cy + s * 24), (X(-.012), cy + s * 42)], [2, 1.4, .4], rng, tone=.7,
               dry=.1, rough=.2)
    finish(ink, rng, bloom=.10)
    export(ink, OUT / 'fish.webp', (840, 392), quality=80)
    preview(ink, HERE / '.preview-fish.jpg')
    # Along-body landmarks as fractions of the sprite, for the page to bend it.
    mark('fish', {'size': [W, H], 'nose': [X(0) / W, .5], 'tail': [(X(1) - 235) / W, .5], 'halfwidth': float(half.max() / H)})


# ------------------------------------------------------------------- mirror

def mirror(seed=21):
    """A mountain and its reflection, on a round fan."""
    S, line = 1400, 730
    rng = np.random.default_rng(seed)
    top = sheet(S, S)
    far_range(top, 400, line - 8, .22, rng, period=330, x0=-.25, x1=1.25)
    peaks = []
    for cx, tp, half, tone, con in [(520, 330, 130, .34, .45), (940, 300, 130, .34, .45),
                                    (700, 170, 170, .66, .9), (880, 380, 120, .66, .9), (560, 430, 120, .66, .9),
                                    (780, 500, 130, .84, .96), (1010, 500, 120, .84, .96), (430, 560, 110, .84, .96),
                                    (640, 570, 100, .9, .96)]:
        y = column(top, cx, tp, line, half, rng, tone=tone, cun=1.1, contour=con, moss=1.2, sharp=2.4, mist=.10)
        for off in (-.45, 0, .5):
            px = int(cx + off * half)
            peaks.append((px, float(y[px])))
    top[line:] = 0
    # Low shore.
    for x, y, ln, w in [(300, line - 2, 520, 7), (760, line, 420, 6), (980, line - 3, 260, 5)]:
        stroke(top, [(x, y), (x + ln * .3, y - 4), (x + ln * .7, y + 1), (x + ln, y - 1)], [1, w, w * .7, w, 1], rng, tone=.9,
               dry=.45, rough=.5)
    under = np.zeros_like(top)
    n = min(line, S - line)
    under[line:line + n] = top[line - n:line][::-1]
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    dep = np.clip((yy - line) / n, 0, 1)
    sway = (fbm((S, S), 46, rng, 3, stretch=(.22, 2.6)) - .5) * (6 + 46 * dep)
    under = cv2.remap(under, xx + sway, yy, cv2.INTER_LINEAR)
    under = under * (1 - dep) + blur(under, 5) * dep
    bands = smoothstep(.36, .62, fbm((S, S), 60, rng, 3, stretch=(.16, 3.2)))
    under *= (.66 - .30 * dep) * (.50 + .50 * bands)
    ink = top.copy()
    glaze(ink, under)
    ripples(ink, 180, 1080, line + 40, 1290, 24, rng, tone=.26)
    boat(ink, 1010, 860, 46, rng, tone=.85, flip=-1)
    finish(ink, rng)
    # The fan's silk: a faint tone with a dried rim.
    a = np.arctan2(yy - S / 2, xx - S / 2)
    ring = noise1(1440, 300, rng, 4)
    ring *= smoothstep(0, 90, np.minimum(np.arange(1440), 1439 - np.arange(1440)))
    rr = 672 * (1 + .006 * ring[((a + np.pi) / (2 * np.pi) * 1439).astype(int)])
    d = np.hypot(xx - S / 2, yy - S / 2) - rr
    disc = 1 - smoothstep(-2.5, 2.5, d)
    ink *= disc
    weave = .5 + .25 * np.sin(xx * 1.7) + .25 * np.sin(yy * 1.7)
    silk = disc * (.050 + .030 * fbm((S, S), 300, rng, 4) + .012 * weave) + disc * np.exp(-np.abs(d + 5) / 6) * .20
    glaze(ink, silk)
    export(ink, OUT / 'mirror.webp', (1200, 1200))
    preview(ink, HERE / '.preview-mirror.jpg', size=(1000, 1000))
    mark('mirror', {'size': [S, S], 'line': line, 'ridge': [[a, round(b)] for a, b in peaks]})


# --------------------------------------------------------------------- ring
def ring(seed=11):
    """One circle in one breath: set down wet at the lower left, lifted off dry."""
    S, c, r = 1400, 700, 520
    rng = np.random.default_rng(seed)
    ink = sheet(S, S)
    a = np.radians(np.linspace(128, 128 + 338, 60))
    rr = r + 9 * noise1(60, 22, rng, 2) - np.linspace(0, 26, 60)
    path = np.c_[c + rr * np.cos(a), c + rr * np.sin(a) * .975]
    # The loaded brush all the way round, then the wet ink it left where it was set down.
    stroke(ink, path, [54, 78, 70, 58, 64, 54, 24], rng, tone=.86, dry=.52, pool=.04, rough=.16, load=.25, cut=True)
    stroke(ink, path[:34], [50, 76, 70, 60, 40], rng, tone=.80, dry=.46, pool=.04, rough=.16, load=.55, cut=True)
    stroke(ink, path[:13], [48, 74, 70, 44], rng, tone=.62, dry=.36, pool=.06, rough=.18, load=.7, soft=3, cut=True)
    for _ in range(16):
        t = rng.uniform(math.radians(128), math.radians(300))
        d = r + rng.choice([-1, 1]) * rng.uniform(92, 150)
        s = rng.uniform(1.5, 6)
        dab(ink, c + d * math.cos(t), c + d * math.sin(t), s, s * rng.uniform(.7, 1), rng, tone=.6)
    finish(ink, rng)
    export(ink, OUT / 'ring.webp', (1200, 1200))
    preview(ink, HERE / '.preview-ring.jpg', size=(1000, 1000))
    mark('ring', {'size': [S, S], 'centre': [c, c], 'radius': r})


# --------------------------------------------------------------------- plum

def blossom(ink, x, y, r, rng, tone=.75, side=None):
    """Five petals, each circled in a turn or two of a drying brush.

    `side` turns the flower away: None is face on, an angle is seen from the edge.
    """
    turn = rng.uniform(0, 6.28)
    tilt = rng.uniform(.80, 1.0) if side is None else rng.uniform(.42, .58)
    ta = rng.uniform(0, 3.14) if side is None else side
    ct, st = np.cos(ta), np.sin(ta)

    def put(p):
        u, v = p[..., 0] * ct + p[..., 1] * st, (-p[..., 0] * st + p[..., 1] * ct) * tilt
        return np.stack([x + u * ct - v * st, y + u * st + v * ct], -1)

    H, W = ink.shape
    x0, y0 = max(0, int(x - 2 * r)), max(0, int(y - 2 * r))
    sub = ink[y0:min(H, int(y + 2 * r)), x0:min(W, int(x + 2 * r))]
    for k in rng.permutation(5):
        a = turn + k * 2 * np.pi / 5 + rng.normal(0, .07)
        pr = r * rng.uniform(.42, .56)
        c = np.array([np.cos(a), np.sin(a)]) * r * rng.uniform(.54, .66)
        th = np.linspace(a + np.pi * 1.05, a + np.pi * 2.95, 14)
        wob = 1 + .07 * noise1(14, 5, rng, 2)
        # Petals are broad, with a slight notch at the tip.
        rad = pr * wob * (1 - .10 * np.exp(-((th - a - 2 * np.pi) / .32) ** 2))
        loop = put(np.stack([c[0] + np.cos(th) * rad * 1.02, c[1] + np.sin(th) * rad * 1.08], -1))
        m = np.zeros_like(sub)
        cv2.fillPoly(m, [np.round((loop - (x0, y0)) * 16).astype(np.int32)], 1.0, cv2.LINE_8, 4)
        lift(sub, blur(m, .9))
        glaze(sub, m * rng.uniform(.03, .13) + np.clip(m - blur(m, r * .12), 0, 1) * .12)
        w = np.array([.3, 1.0, 1.7, .9, 1.4, .8, .2]) * rng.uniform(.8, 1.25)
        stroke(ink, loop, w * r * .032, rng, tone=tone * rng.uniform(.75, 1.15), dry=.36, rough=.35, pool=0, load=.2)
    n = 15
    for i in range(n):
        q = 2 * np.pi * i / n + rng.normal(0, .12)
        ln = r * rng.uniform(.34, .68)
        d = np.array([np.cos(q), np.sin(q)])
        a, b = put(d * r * .07), put(d * ln)
        stroke(ink, [a, b], [r * .010, r * .014], rng, tone=tone, dry=0, rough=.2, pool=0)
        dab(ink, *b, r * .050, r * .042, rng, tone=.95)


def bud(ink, x, y, r, a, rng):
    px, py = x + np.cos(a) * r * 1.1, y + np.sin(a) * r * 1.1
    dab(ink, px, py, r * 1.05, r * .95, rng, tone=rng.uniform(.20, .42), rim=.9)
    for s in (-.75, 0, .75):
        stroke(ink, [(x, y), (x + np.cos(a + s) * r * .85, y + np.sin(a + s) * r * .85)], [r * .20, r * .26, r * .08], rng,
               tone=.95, dry=0, rough=.2)


def plum(seed=9):
    """A plum branch drawn as a network: joints are junctions, blossoms are stations."""
    W, H = 2400, 1000
    rng = np.random.default_rng(seed)
    ink = sheet(W, H)
    # Each limb: points, half-widths, tone, dryness.
    limbs = {
        'trunk': ([(-40, 905), (180, 800), (330, 812), (520, 668), (700, 640), (860, 520), (1080, 560)], [44, 38, 34, 27, 22, 17, 14]),
        'main': ([(1080, 560), (1270, 470), (1460, 508), (1660, 408), (1860, 428), (2090, 330), (2290, 352)], [15, 13, 11, 8.5, 7, 5.5, 3.5]),
        'up1': ([(520, 668), (600, 500), (560, 372), (650, 215), (640, 110)], [13, 10, 8, 5, 1.5]),
        'up2': ([(860, 520), (985, 385), (1010, 262), (1130, 140)], [11, 8, 6, 1.6]),
        'up3': ([(1270, 470), (1390, 330), (1370, 230), (1480, 96)], [8, 6, 4.5, 1.4]),
        'down1': ([(1080, 560), (1210, 690), (1400, 720), (1545, 840)], [9, 7, 5, 1.5]),
        'down2': ([(1660, 408), (1760, 560), (1925, 610), (2040, 720)], [6, 5, 3.6, 1.2]),
        'up4': ([(1860, 428), (1935, 290), (2050, 205), (2075, 110)], [5, 4, 3, 1.2]),
        'twig1': ([(560, 372), (430, 270), (400, 170)], [5, 3, 1]),
        'twig2': ([(700, 640), (800, 760), (930, 800)], [7, 4.5, 1.2]),
        'twig3': ([(1010, 262), (890, 170)], [4, 1]),
        'twig4': ([(1370, 230), (1260, 150)], [3.4, 1]),
        'twig5': ([(1400, 720), (1530, 660), (1640, 690)], [3.4, 2.4, 1]),
    }
    drawn = {}
    for name, (pts, w) in limbs.items():
        big = name in ('trunk', 'main')
        # Old wood is struck, not drawn: angular, dry, layered.
        zig = []
        for a, b in zip(pts, pts[1:]):
            a, b = np.array(a, float), np.array(b, float)
            zig += [a, a + (b - a) * .5 + rng.normal(0, 7 if big else 4, 2)]
        zig.append(np.array(pts[-1], float))
        drawn[name] = curve(zig, 6)
        stroke(ink, zig, w, rng, tone=.62 if big else .85, dry={'trunk': .60, 'main': .46}.get(name, .30),
               rough=.34, pool=.35, load=.05)
        if big:
            stroke(ink, [p + (0, 4) for p in zig], np.array(w) * .55, rng, tone=.85, dry=.62, rough=.5, pool=.1, load=.1)
            for p in zig[1:-1]:
                for _ in range(rng.integers(1, 4)):
                    r = rng.uniform(3, 8) * w[0] / 44
                    x, y = p + rng.normal(0, w[0] * .5, 2)
                    stroke(ink, [(x - r, y), (x + r, y + rng.normal(0, 2))], r, rng, tone=.95, dry=.2, rough=.4)
    stations = [(330, 802), (700, 632), (600, 500), (650, 215), (985, 385), (1130, 140), (1270, 470), (1390, 330),
                (1210, 690), (1545, 840), (1660, 408), (1925, 610), (1935, 290), (2090, 330), (400, 170), (930, 800),
                (2290, 352), (1480, 96), (2040, 720)]
    # Smaller blossoms crowd in behind some of the stations.
    for i in (1, 3, 4, 6, 7, 8, 10, 12, 14, 17):
        x, y = stations[i]
        for _ in range(rng.integers(1, 3)):
            a, d = rng.uniform(0, 6.28), rng.uniform(46, 66)
            blossom(ink, x + np.cos(a) * d, y + np.sin(a) * d * .8, rng.uniform(25, 36), rng, tone=.5,
                    side=a if rng.random() < .6 else None)
    for x, y in stations:
        blossom(ink, x, y, rng.uniform(38, 50), rng, tone=.86)
    for x, y in [(560, 372), (1010, 262), (1370, 230), (1400, 720), (1860, 428), (890, 170), (1260, 150), (1640, 690),
                 (2075, 110), (640, 110), (1460, 508), (2050, 205), (800, 760), (1760, 560)]:
        for _ in range(rng.integers(1, 4)):
            bud(ink, x + rng.normal(0, 10), y + rng.normal(0, 8), rng.uniform(9, 15), rng.uniform(-2.6, -.5), rng)
    # Loose petals, falling.
    for _ in range(9):
        x, y = rng.uniform(1050, 2250), rng.uniform(760, 960)
        dab(ink, x, y, rng.uniform(9, 13), rng.uniform(5, 8), rng, tone=.12, rim=1.2, angle=rng.uniform(-.8, .8))
    finish(ink, rng)
    export(ink, OUT / 'plum.webp', (2000, 833))
    preview(ink, HERE / '.preview-plum.jpg', size=(1600, 667))


    def along(name, a, b):
        c = drawn[name]
        i, k = (int(np.hypot(*(c - p).T).argmin()) for p in (a, b))
        return c[i:k + 1] if i <= k else c[k:i + 1][::-1]

    # One trip across the network, following the wood exactly as it was painted.
    trip = np.vstack([along('twig1', (400, 170), (560, 372)), along('up1', (560, 372), (520, 668)),
                      along('trunk', (520, 668), (1080, 560)), along('main', (1080, 560), (1660, 408)),
                      along('down2', (1660, 408), (2040, 720))])
    mark('plum', {'size': [W, H], 'trip': trip[::3].round(1).tolist(), 'stations': stations})


# ----------------------------------------------------------------- audience

def audience(seed=2, seats=250):
    """A full house, one touch of the brush per head."""
    W, H = 2400, 900
    rng = np.random.default_rng(seed)
    ink = sheet(W, H)
    # Lit stage: the paper stays bare inside a soft dark house.
    stroke(ink, [(560, 318), (900, 330), (1300, 326), (1840, 316)], [2, 8, 7, 8, 2], rng, tone=.75, dry=.62, rough=.4)
    x, y = 1200, 318
    s = 118
    P = lambda pts: [(x + a * s, y + b * s) for a, b in pts]
    # One actor: robe, sash, two long sleeves, head.
    stroke(ink, P([(-.02, -1.50), (-.04, -.9), (.03, -.04)]), np.array([.10, .20, .24, .33, .42]) * s, rng, tone=.86, dry=.42,
           rough=.12, cut=True)
    stroke(ink, P([(.02, -1.40), (.55, -1.52), (.98, -1.20), (1.22, -.66), (1.62, -.52)]), np.array([.07, .10, .10, .13, .02]) * s, rng,
           tone=.72, dry=.55, rough=.15)
    stroke(ink, P([(-.06, -1.38), (-.45, -1.10), (-.60, -.72), (-.92, -.42)]), np.array([.07, .10, .10, .12, .02]) * s, rng, tone=.72,
           dry=.55, rough=.15)
    dab(ink, x - .01 * s, y - 1.74 * s, .12 * s, .145 * s, rng, tone=.42)
    stroke(ink, P([(-.13, -1.84), (-.02, -1.95), (.13, -1.83)]), np.array([.03, .09, .03]) * s, rng, tone=.97, dry=.05, rough=.12)
    # Rows bow around the stage and grow toward the viewer.
    rows = [22, 26, 30, 34, 40, 46, 52]
    assert sum(rows) == seats
    for r, n in enumerate(rows):
        f = r / (len(rows) - 1)
        cy = 452 + 380 * f ** 1.12
        span = 760 + 1520 * f
        size = 9 + 11.5 * f
        for i in range(n):
            u = (i + .5) / n * 2 - 1
            px = W / 2 + u * span / 2 + rng.normal(0, size * .20)
            py = cy - 62 * (1 - f * .35) * u * u + rng.normal(0, size * .26)
            q = size * rng.uniform(.82, 1.12)
            t = rng.uniform(.34, .72) + .24 * f
            dab(ink, px, py - q * .1, q * .74, q * 1.0, rng, tone=t, angle=rng.normal(0, .12))
            stroke(ink, [(px - q * 1.05, py + q * 1.75), (px, py + q * 1.12), (px + q * 1.05, py + q * 1.75)],
                   [q * .22, q * .52, q * .22], rng, tone=t * .52, dry=.3, rough=.2, pool=.2)
    finish(ink, rng)
    export(ink, OUT / 'audience.webp', (1800, 675))
    preview(ink, HERE / '.preview-audience.jpg', size=(1600, 600))


# -------------------------------------------------------------------- shore

def shore(seed=14):
    """The end of the scroll: level distance."""
    W, H = 2400, 620
    rng = np.random.default_rng(seed)
    ink = sheet(W, H)
    far_range(ink, 90, 400, .16, rng, period=640, x0=-.2, x1=.9)
    far_range(ink, 210, 440, .24, rng, period=420, x0=.2, x1=1.25)
    ripples(ink, 200, 2100, 450, 600, 22, rng, tone=.28)
    boat(ink, 1690, 500, 52, rng, tone=.85, flip=-1)
    geese(ink, 1180, 130, 26, 5, rng, tone=.45)
    finish(ink, rng)
    export(ink, OUT / 'shore.webp', (2000, 517))
    preview(ink, HERE / '.preview-shore.jpg', size=(1600, 413))


# -------------------------------------------------------------------- paper

def paper(seed=6):
    """A seamless tile of raw xuan paper: cloudy pulp and a few long fibres."""
    S = 512
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(S)
    r = np.hypot(*np.meshgrid(f, f))
    r[0, 0] = 1

    def cloud(power, lo):
        spec = np.fft.fft2(rng.normal(size=(S, S))) / r ** power * (r > lo)
        out = np.fft.ifft2(spec).real
        return out / out.std()

    a = 238 + cloud(1.3, .006) * 1.1 + cloud(.2, .02) * 1.5
    fib = np.zeros((S * 3, S * 3), np.uint8)
    for _ in range(34):
        x, y, q = rng.uniform(0, S), rng.uniform(0, S), rng.uniform(0, 6.28)
        pts = [(x, y)]
        for _ in range(rng.integers(5, 14)):
            q += rng.normal(0, .32)
            pts.append((pts[-1][0] + np.cos(q) * 5, pts[-1][1] + np.sin(q) * 5))
        v = int(rng.uniform(20, 95))
        for ox in range(3):
            for oy in range(3):
                p = ((np.array(pts) + (ox * S, oy * S)) * 16).astype(np.int32)
                cv2.polylines(fib, [p], False, v, 1, cv2.LINE_AA, 4)
    a -= blur(fib[S:2 * S, S:2 * S], .5) * .10
    rgb = np.dstack([a, a + 1, a - 4]).clip(0, 255).round().astype(np.uint8)
    Image.fromarray(rgb).save(OUT / 'paper.webp', quality=88, method=6)


# ----------------------------------------------------------------- riverbank

def riverbank(seed=4):
    """For the bucket list: someone on the bank, and a boat that is nearly gone."""
    W, H = 2400, 1400
    rng = np.random.default_rng(seed)
    ink = sheet(W, H)
    far_range(ink, 560, 800, .13, rng, period=520, x0=.40, x1=1.1)
    far_range(ink, 660, 850, .20, rng, period=380, x0=.55, x1=1.2)
    ink *= smoothstep(880, 1560, np.arange(W))
    ripples(ink, 250, 1650, 930, 1330, 40, rng, tone=.30)
    willow(ink, 2120, 1170, 1030, rng)
    bank(ink, [(1480, 1262), (1640, 1212), (1840, 1176), (2050, 1140), (2230, 1128), (2400, 1104)], 230, rng)
    mourner(ink, 1775, 1206, 112, rng)
    finish(ink, rng)
    export(ink, OUT / 'riverbank.webp', (2000, 1167), quality=50, alpha=82)
    preview(ink, HERE / '.preview-riverbank.jpg', size=(1600, 933))
    ink = sheet(360, 260)
    boat(ink, 180, 165, 120, rng)
    finish(ink, rng, feather=.5)
    export(ink, OUT / 'skiff.webp', quality=80)
    # A single dry stroke, for the words left out of the question.
    ink = sheet(700, 44)
    stroke(ink, [(10, 24), (180, 21), (420, 25), (690, 20)], [4, 9, 8, 9, 3], rng, tone=.92, dry=.5, rough=.35, load=.1)
    finish(ink, rng, feather=.4, bloom=0)
    export(ink, OUT / 'dash.webp', quality=80)


# --------------------------------------------------------------------- seal

# Knife strokes on a 640 grid. A name seal is read from the top right: 曲 fills
# the right column, 俊 stands over 吉 in the left one.
NAME = [(30, [(381, 196), (537, 196)]), (30, [(381, 364), (537, 364)]), (30, [(381, 533), (537, 533)]),
        (30, [(381, 196), (381, 533)]), (30, [(537, 196), (537, 533)]),
        (30, [(433, 107), (433, 533)]), (30, [(485, 107), (485, 533)]),
        (25, [(150, 104), (100, 186)]), (25, [(128, 160), (128, 350)]),
        (25, [(244, 106), (188, 156), (322, 156)]), (25, [(284, 114), (318, 156)]),
        (25, [(228, 190), (188, 224)]), (25, [(280, 190), (320, 224)]),
        (25, [(246, 228), (184, 286)]), (25, [(228, 264), (312, 264), (268, 314), (182, 354)]), (25, [(214, 294), (324, 354)]),
        (25, [(101, 412), (323, 412)]), (25, [(212, 388), (212, 454)]), (25, [(136, 454), (288, 454)]),
        (25, [(122, 495), (302, 495), (302, 536), (122, 536), (122, 495)])]
# The surname alone, cut wide enough to read in a browser tab.
SURNAME = [(54, [(139, 230), (501, 230)]), (54, [(139, 373), (501, 373)]), (54, [(139, 517), (501, 517)]),
           (54, [(139, 230), (139, 517)]), (54, [(501, 230), (501, 517)]),
           (54, [(260, 119), (260, 517)]), (54, [(380, 119), (380, 517)])]


def carve(strokes, S=640, up=4):
    """Flat-ended cuts of an even width, each squared off half a width past its ends."""
    cut = np.zeros((S * up, S * up), np.uint8)
    for w, points in strokes:
        for a, b in zip(points, points[1:]):
            a, b = np.array(a, float), np.array(b, float)
            u = (b - a) / np.hypot(*(b - a)) * w / 2
            n = np.array([-u[1], u[0]])
            bar = np.array([a - u + n, b + u + n, b + u - n, a - u - n]) * up
            cv2.fillPoly(cut, [bar.round().astype(np.int32)], 255)
    return cv2.resize(cut, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def press(cut, seed, chips=.26, bare=.28):
    """Ink the stone with cinnabar paste and press it on paper."""
    H, W = size = cut.shape
    rng = np.random.default_rng(seed)
    a = np.zeros(size, np.float32)
    a[44:H - 44, 44:W - 44] = 1
    a *= 1 - blur(cut, 1.2)
    # Stone chips at the edges, and paste that never prints quite evenly.
    n = fbm(size, 26, rng, 4)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx, dy = [(fbm(size, 58, rng, 4) - .5) * 7 for _ in range(2)]
    a = cv2.remap(a, xx + dx, yy + dy, cv2.INTER_LINEAR)
    a = smoothstep(.38, .62, blur(a, 2) + (n - .5) * chips)
    a = a * (1 - bare * (1 - smoothstep(.17, .27, fbm(size, 9, rng, 3)))) * (.90 + .14 * fbm(size, 90, rng, 3))
    full = np.ones(size, np.float32)
    rgba = np.dstack([full * 176, full * 42, full * 28, np.clip(a, 0, 1) * 255])
    return Image.fromarray(rgba.round().astype(np.uint8), 'RGBA')


def seal(seed=8):
    """The name seal 曲俊吉, the surname 曲 by itself for small sizes, and a blank stone."""
    im = press(carve(NAME), seed)
    im.resize((320, 320), Image.LANCZOS).save(OUT / 'seal.webp', quality=80, alpha_quality=70, method=6)
    im = press(carve(SURNAME), seed, chips=.16, bare=0)
    im.crop((40, 40, 600, 600)).resize((64, 64), Image.LANCZOS).save(OUT.parent / 'favicon.png')
    touch = Image.new('RGBA', (180, 180), (238, 239, 234, 255))
    touch.alpha_composite(im.resize((164, 164), Image.LANCZOS), (8, 8))
    touch.convert('RGB').save(OUT.parent / 'apple-touch-icon.png')
    # An uncut stone, for the button that opens the bucket list.
    im = press(np.zeros((320, 640), np.float32), seed, chips=.22, bare=0).crop((36, 36, 604, 284))
    im.resize((284, 124), Image.LANCZOS).save(OUT / 'stone.webp', quality=80, alpha_quality=80, method=6)


ALL = {f.__name__: f for f in (seal, paper, landscape, bamboo, pond, fish, mirror, ring, plum, audience, shore, riverbank)}

if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ALL:
        ALL[name]()
        print('painted', name)
