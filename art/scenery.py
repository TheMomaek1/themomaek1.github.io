"""Things that appear in the paintings: peaks, trees, water, a boat, a person."""
import numpy as np

from ink import Hatch, blur, dab, fbm, glaze, lift, noise1, smoothstep, stroke


def ridge_profile(W, cx, top, base, half, rng, sharp=2.2, jag=0.05, steps=6):
    """Skyline of one column of rock as y for each x."""
    x = np.arange(W)
    rel = (x - cx) / half
    h = base - top
    shape = np.clip(1 - np.abs(rel) ** sharp, 0, None) ** 0.75 * 0.86
    # Rock breaks in ledges, not in a smooth curve: a union of blunt blocks.
    lead = rng.uniform(-0.25, 0.25)
    for k in range(steps):
        c = lead if k == 0 else rng.uniform(-0.85, 0.85)
        wd = rng.uniform(0.16, 0.36) * (1.15 if k == 0 else 1 - 0.35 * abs(c))
        ht = 1.0 if k == 0 else (1 - abs(c - lead) ** 1.35) * rng.uniform(0.80, 1.0)
        skew = 1 + 0.5 * np.sign(rel - c) * rng.uniform(-1, 1)
        block = ht * np.clip(1 - np.abs((rel - c) / (wd * skew)) ** 2.6, 0, None) ** 0.42
        shape = np.maximum(shape, block * smoothstep(1.0, 0.72, np.abs(rel)))
    n = noise1(W, half * 0.42, rng, 6)
    fine = noise1(W, max(6, half * 0.10), rng, 3)
    shape = shape + (jag * n + jag * 0.35 * fine) * smoothstep(0, 0.35, shape)
    shape /= shape.max()
    y = base - h * shape
    y[np.abs(rel) >= 1] = base + 1
    return y


def column(ink, cx, top, base, half, rng, tone=0.6, cun=1.0, contour=0.85, moss=1.0,
           sharp=2.2, light=-1, jag=0.05, occlude=0.97, mist=0.35, behind=()):
    """One rock column: occlude what is behind, wash, crease, texture, moss.

    mist    fraction of the height at the foot that dissolves into paper
    behind  other layers that this rock should also hide
    """
    H, W = ink.shape
    y = ridge_profile(W, cx, top, base, half, rng, sharp, jag)
    xs0, xs1 = max(0, int(cx - half)), min(W, int(cx + half) + 1)
    if xs1 - xs0 < 8:
        return y
    ys0, ys1 = max(0, int(top) - 30), min(H, int(base) + 4)
    sub = ink[ys0:ys1, xs0:xs1]
    yy = np.arange(ys0, ys1)[:, None].astype(np.float32)
    ry = y[xs0:xs1][None, :].astype(np.float32)
    rel = ((np.arange(xs0, xs1) - cx) / half)[None, :].astype(np.float32)
    d = yy - ry
    mask = smoothstep(-0.7, 0.7, d).astype(np.float32)
    foot = 1 - smoothstep(top + (base - top) * (1 - mist) * 0.72, base - (base - top) * 0.04, yy)
    clouds = fbm(sub.shape, 170, rng, 4, stretch=(0.45, 1.6))
    foot = np.clip(foot * (0.45 + 1.1 * clouds), 0, 1) * smoothstep(base, base - (base - top) * 0.2, yy)
    hide = mask * np.clip(foot * 1.7, 0, 1) * occlude
    sub *= 1 - hide
    for other in behind:
        other[ys0:ys1, xs0:xs1] *= 1 - hide

    n = fbm(sub.shape, 70, rng, 5, stretch=(1.8, 0.8))
    shade = smoothstep(-0.75, 0.85, -light * rel + (n - 0.5) * 1.5)
    near_edge = np.exp(-np.clip(d, 0, None) / (0.16 * (base - top)))
    body = tone * (0.07 + 0.42 * shade + 0.34 * near_edge * (0.25 + shade))
    glaze(sub, body * mask * foot * (0.55 + 0.75 * n))

    # Creases running down from the skyline divide the rock into planes.
    layer = np.zeros_like(sub)
    planes = []
    for _ in range(max(2, int(half / 34))):
        sx = rng.uniform(-0.72, 0.72) * half + cx
        if not (xs0 + 2 < sx < xs1 - 3):
            continue
        sy = y[int(sx)]
        ln = (base - sy) * rng.uniform(0.30, 0.72)
        lean = (sx - cx) / half * 0.32 + rng.uniform(-0.1, 0.1)
        pts = [(sx, sy + 3)]
        for k in range(1, 6):
            pts.append((sx + lean * ln * k / 5 + rng.normal(0, half * 0.035), sy + ln * k / 5))
        w = max(0.8, half * rng.uniform(0.010, 0.022))
        planes.append(pts)
        stroke(layer, np.array(pts) - (xs0, ys0), [w * 1.1, w * 1.5, w, w * 0.8, 0.4], rng,
               tone=contour * rng.uniform(0.45, 0.85), dry=0.5, rough=0.45, pool=0.1)
        # Dilute shadow on one side of the crease.
        side = -light * half * 0.05
        stroke(layer, np.array(pts) - (xs0 - side, ys0), [w * 2, w * 6, w * 7, w * 4, 1], rng,
               tone=tone * 0.38, dry=0.12, rough=0.3, pool=0)
    glaze(sub, layer * mask * foot)

    # Cun: short texture strokes that follow the fall of the rock.
    if cun > 0:
        ht = Hatch(sub.shape)
        for _ in range(int(cun * half * (base - top) / 95)):
            px = cx + rng.triangular(-1, -light * 0.35, 1) * half * 0.96
            if not (xs0 + 1 < px < xs1 - 2):
                continue
            room = base - y[int(px)]
            py = y[int(px)] + abs(rng.normal(0, 0.36)) * room
            r = (px - cx) / half
            ln = rng.uniform(0.016, 0.075) * (base - top) + 5
            dx = r * 0.5 + rng.normal(0, 0.13)
            seg = [(px, py)]
            for k in range(1, 5):
                seg.append((px + dx * ln * k / 4 + rng.normal(0, 0.8), py + ln * k / 4))
            s = smoothstep(-0.9, 0.7, -light * r)
            ht.line(np.array(seg) - (xs0, ys0), max(1.0, half * rng.uniform(0.004, 0.013)), 0.6,
                    contour * rng.uniform(0.2, 0.85) * (0.30 + 0.80 * s))
        glaze(sub, ht.ink(0.7) * mask * foot * smoothstep(0.30, 0.66, fbm(sub.shape, 60, rng, 3)))

    # Broken skyline.
    if contour > 0:
        layer = np.zeros_like(sub)
        xx = np.arange(xs0 + 2, xs1 - 2, 2)
        w = max(0.9, half * 0.014)
        prof = w * (0.75 + 0.9 * np.abs(noise1(24, 5, rng)))
        stroke(layer, np.c_[xx - xs0, y[xx] - ys0], prof, rng, tone=contour, dry=0.42, rough=0.4,
               pool=0.15, load=0.1, resample=True)
        fall = 1 - smoothstep(top + 0.30 * (base - top), top + 0.72 * (base - top), yy)
        glaze(sub, layer * foot * fall)

    # Dian: dots of moss and distant scrub, clustered on ledges.
    if moss > 0:
        ht = Hatch(sub.shape)
        spots = [(rng.uniform(-0.85, 0.85) * half + cx, None) for _ in range(int(moss * half / 20))]
        for pts in planes:
            for _ in range(int(2 * moss)):
                spots.append(pts[rng.integers(1, 5)])
        for sx, sy in spots:
            if not (xs0 + 3 < sx < xs1 - 4):
                continue
            sy = y[int(sx)] if sy is None else sy
            for _ in range(rng.integers(4, 13)):
                r = max(0.9, half * rng.uniform(0.006, 0.017))
                ht.dab(sx + rng.normal(0, half * 0.045) - xs0, sy + rng.normal(0, half * 0.018) - r - ys0,
                       r * 1.3, r * 0.85, rng.uniform(-30, 30), contour * rng.uniform(0.5, 1))
        glaze(sub, ht.ink(0.6) * np.clip(foot * 1.2, 0, 1))
    return y


def far_range(ink, ytop, ybase, tone, rng, period=420, x0=0.0, x1=1.0, rise=1.0):
    """Boneless mountains: pure wash with no outline, for the deep distance."""
    H, W = ink.shape
    n = noise1(W, period, rng, 5) * 0.5 + 0.5
    n = n ** 1.4
    x = np.linspace(0, 1, W)
    env = smoothstep(x0 - 0.02, x0 + 0.26, x) * (1 - smoothstep(x1 - 0.26, x1 + 0.02, x))
    y = ybase - (ybase - ytop) * n * env * rise
    yy = np.arange(H)[:, None]
    d = yy - y[None, :]
    m = smoothstep(-2.2, 2.2, d) * (1 - smoothstep(0, (ybase - ytop) * 0.9, d)) * env[None, :] ** 0.6
    m = m * (0.55 + 0.65 * blur(fbm(ink.shape, 300, rng, 4, stretch=(0.5, 1.6)), 26))
    edge = np.exp(-np.abs(d - 3) / 5) * 0.4 * env[None, :]
    glaze(ink, tone * np.clip(m + edge * m, 0, 1.4))


def pine_pad(ink, x, y, s, rng, tone=0.9):
    """A flat pad of needles: fans of short strokes over a little wash."""
    H, W = ink.shape
    x0, x1 = int(max(0, x - s * 2.4)), int(min(W, x + s * 2.4))
    y0, y1 = int(max(0, y - s * 1.7)), int(min(H, y + s * 1.1))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    sub = ink[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    e = 1 - smoothstep(0.3, 1.0, np.hypot((xx - x) / (s * 1.8), (yy - y + s * 0.30) / (s * 0.62)))
    glaze(sub, e * tone * 0.42 * (0.4 + fbm(sub.shape, s * 0.5, rng, 3)))
    ht = Hatch(sub.shape)
    for _ in range(int(9 + s * 0.14)):
        fx = x + rng.uniform(-1.45, 1.45) * s
        fy = y - (1 - ((fx - x) / (1.6 * s)) ** 2) * s * 0.30 * rng.uniform(0.2, 1.3)
        r = s * rng.uniform(0.34, 0.56)
        for a in np.linspace(np.pi * 1.02, np.pi * 1.98, rng.integers(9, 14)):
            a += rng.normal(0, 0.06)
            rr = r * rng.uniform(0.75, 1.08)
            ht.line([(fx - x0, fy - y0), (fx + np.cos(a) * rr * 0.55 - x0, fy + np.sin(a) * rr * 0.55 - y0),
                     (fx + np.cos(a) * rr - x0, fy + np.sin(a) * rr - y0)],
                    max(1.0, s * 0.030), 0.7, tone * rng.uniform(0.55, 1))
    glaze(sub, ht.ink(0.45))


def pine(ink, x, y, h, rng, lean=-0.5, tone=0.92, tiers=5):
    """A cliff pine reaching sideways, as on Huangshan."""
    pts = [(x, y)]
    for k in range(1, 6):
        f = k / 5
        pts.append((x + lean * h * f ** 1.3 + rng.normal(0, h * 0.025), y - h * f * (1 - 0.18 * f) + rng.normal(0, h * 0.02)))
    w = h * 0.030
    pads = []
    for k in range(tiers):
        f = 0.38 + 0.62 * k / max(1, tiers - 1)
        i = min(4, int(f * 5))
        q = f * 5 - i
        bx, by = np.array(pts[i]) * (1 - q) + np.array(pts[min(5, i + 1)]) * q
        side = np.sign(lean) * (1 if k % 2 == 0 else -0.62)
        ln = h * rng.uniform(0.34, 0.52) * (1.15 - 0.55 * f)
        ex, ey = bx + side * ln, by - h * rng.uniform(-0.02, 0.07)
        stroke(ink, [(bx, by), (bx + side * ln * 0.5, by - h * 0.05), (ex, ey)], [w * 0.5, w * 0.35, 0.6], rng,
               tone=tone * 0.9, dry=0.3, rough=0.4)
        pads += [(ex, ey, h * 0.15 * (1.2 - 0.4 * f)), (bx + side * ln * 0.5, by - h * 0.055, h * 0.12 * (1.2 - 0.4 * f))]
    stroke(ink, pts, [w * 1.25, w, w * 0.85, w * 0.6, w * 0.35], rng, tone=tone, dry=0.42, rough=0.4)
    tx, ty = pts[-1]
    pads.append((tx, ty, h * 0.14))
    for px, py, s in pads:
        pine_pad(ink, px, py, s, rng, tone)


def ripples(ink, x0, x1, y0, y1, n, rng, tone=0.35):
    for _ in range(n):
        f = rng.random() ** 0.8
        y = y0 + (y1 - y0) * f
        ln = (40 + 240 * f) * rng.uniform(0.5, 1.5)
        x = rng.uniform(x0, x1)
        m = [(x + ln * k / 4, y + rng.normal(0, 1.2 + 2 * f)) for k in range(5)]
        stroke(ink, m, [0.4, 1.0 + 1.6 * f, 1.4 + 1.6 * f, 0.8, 0.3], rng, tone=tone * rng.uniform(0.4, 1),
               dry=0.5, rough=0.3, pool=0)


def boat(ink, x, y, s, rng, tone=0.92, flip=1):
    """A skiff, its mat canopy and one person with a pole."""
    f = flip
    P = lambda pts: [(x + f * a * s, y + b * s) for a, b in pts]
    stroke(ink, P([(-1.05, -0.20), (-0.6, 0.02), (0, 0.08), (0.6, 0.02), (1.12, -0.24)]),
           [s * 0.02, s * 0.07, s * 0.085, s * 0.07, s * 0.015], rng, tone=tone, dry=0.12, rough=0.2)
    stroke(ink, P([(-0.55, -0.06), (-0.40, -0.33), (-0.05, -0.40), (0.26, -0.30), (0.34, -0.06)]),
           [s * 0.03, s * 0.05, s * 0.055, s * 0.05, s * 0.03], rng, tone=tone * 0.75, dry=0.35, rough=0.3)
    m = np.array(P([(-0.12, -0.20)]))[0]
    yy, xx = np.mgrid[0:ink.shape[0], 0:ink.shape[1]]
    e = 1 - smoothstep(0.7, 1.0, np.hypot((xx - m[0]) / (s * 0.40), (yy - m[1]) / (s * 0.17)))
    glaze(ink, e * tone * 0.42)
    # Figure: a robe in two touches, a head, a hat.
    stroke(ink, P([(0.70, -0.52), (0.69, -0.30), (0.73, -0.06)]), [s * 0.035, s * 0.075, s * 0.085], rng,
           tone=tone * 0.8, dry=0.1, rough=0.2)
    stroke(ink, P([(0.69, -0.61), (0.705, -0.58)]), [s * 0.045, s * 0.04], rng, tone=tone * 0.6, dry=0, rough=0.1)
    stroke(ink, P([(0.58, -0.60), (0.69, -0.69), (0.81, -0.60)]), [s * 0.012, s * 0.035, s * 0.012], rng,
           tone=tone, dry=0, rough=0.1)
    stroke(ink, P([(0.52, -1.02), (0.78, -0.42), (1.02, 0.22)]), [s * 0.010, s * 0.013, s * 0.010], rng,
           tone=tone * 0.9, dry=0.1, rough=0.1)
    # Broken reflection.
    for k in range(5):
        yk = 0.20 + 0.075 * k
        hw = 0.8 * (1 - 0.13 * k)
        o = rng.uniform(-0.15, 0.15)
        stroke(ink, P([(-hw + o, yk), (o, yk + 0.01), (hw * 0.7 + o, yk)]), [0.4, s * 0.018, 0.4], rng,
               tone=tone * (0.34 - 0.05 * k), dry=0.4, rough=0.3, pool=0)


def geese(ink, x, y, s, n, rng, tone=0.7):
    for k in range(n):
        gx, gy = x + k * s * 1.7 + rng.normal(0, s * 0.3), y - k * s * 0.55 + rng.normal(0, s * 0.25)
        q = s * rng.uniform(0.7, 1.0)
        stroke(ink, [(gx - q * 0.55, gy - q * 0.24), (gx - q * 0.2, gy - q * 0.20), (gx, gy)], [0.4, q * 0.07, q * 0.05],
               rng, tone=tone, dry=0, rough=0.1)
        stroke(ink, [(gx, gy), (gx + q * 0.25, gy - q * 0.22), (gx + q * 0.62, gy - q * 0.16)], [q * 0.05, q * 0.07, 0.4],
               rng, tone=tone, dry=0, rough=0.1)


def willow(ink, x, y, h, rng, tone=0.9, wind=-0.10):
    """An old willow, the tree Chinese painters plant where people say goodbye."""
    P = lambda pts: np.array([(x + a * h, y - b * h) for a, b in pts], float)
    trunk = P([(0.040, 0.03), (-0.006, 0.11), (-0.004, 0.22), (0.032, 0.33), (0.012, 0.43), (-0.040, 0.52), (-0.058, 0.63), (-0.105, 0.73)])
    limbs = [(P([(0.030, 0.31), (0.085, 0.40), (0.105, 0.50), (0.165, 0.58), (0.185, 0.69), (0.262, 0.78)]), 0.62, 27),
             (P([(-0.036, 0.50), (-0.110, 0.585), (-0.160, 0.60), (-0.225, 0.665), (-0.300, 0.665), (-0.395, 0.70)]), 0.58, 37),
             (P([(-0.100, 0.72), (-0.130, 0.80), (-0.185, 0.83), (-0.220, 0.90), (-0.330, 0.915)]), 0.50, 28),
             (P([(-0.100, 0.72), (-0.070, 0.82), (-0.015, 0.86), (0.020, 0.93), (0.130, 0.955)]), 0.50, 28),
             (P([(0.105, 0.50), (0.190, 0.545), (0.235, 0.60), (0.340, 0.62)]), 0.42, 16)]
    # Hair-fine branches spring up from the limbs, bend over and hang.
    back, front = Hatch(ink.shape), Hatch(ink.shape)
    for pts, _, count in limbs:
        away = np.sign(pts[-1][0] - pts[0][0])
        for _ in range(count):
            f = rng.beta(1.5, 0.95) * (len(pts) - 1.001)
            i = int(f)
            sx, sy = pts[i] + (pts[i + 1] - pts[i]) * (f - i)
            out = rng.normal(away * 0.045, 0.05) * h
            fall = h * rng.uniform(0.18, 0.55)
            n = max(18, int(fall / (h * 0.0135)))
            s = np.linspace(0, 1, n)
            bx = sx + out * np.sin(np.minimum(s * 2.4, 1) * np.pi / 2) + wind * fall * s ** 2 * rng.uniform(0.6, 1.4)
            bx = bx + h * 0.007 * noise1(n, 9, rng) * s
            by = sy - h * 0.035 * np.sin(np.minimum(s * 4.5, 1) * np.pi) + fall * np.maximum(s - 0.10, 0) / 0.9
            near = rng.random() < 0.55
            layer, ink_ = (front, tone * rng.uniform(0.60, 0.98)) if near else (back, tone * rng.uniform(0.20, 0.42))
            layer.line(np.c_[bx, by], max(1.0, h * 0.0022), 0.7, ink_ * 0.75)
            bare = rng.uniform(0.10, 0.28)
            for k in range(int(bare * n), n):
                side = 1 if k % 2 else -1
                for _ in range(1 + (rng.random() < 0.35)):
                    ln = h * rng.uniform(0.016, 0.032) * (1.1 - 0.4 * s[k])
                    q = np.pi / 2 + side * abs(rng.normal(0.20, 0.13)) - wind * 1.6
                    layer.dab(bx[k] + np.cos(q) * ln * 0.55, by[k] + np.sin(q) * ln * 0.55, ln / 2,
                              max(0.9, h * rng.uniform(0.0014, 0.0024)), np.degrees(q), ink_ * rng.uniform(0.65, 1.05))
    glaze(ink, back.ink(0.9))
    # The wood goes on its own sheet, so that joints do not darken where strokes cross.
    wood = np.zeros_like(ink)

    def strike(pts, w, **how):
        one = np.zeros_like(ink)
        stroke(one, pts, w, rng, **how)
        np.maximum(wood, one, out=wood)

    w = h * 0.029
    for pts, k, _ in limbs:
        zig = pts + rng.normal(0, h * 0.004, pts.shape)
        strike(zig, np.array([1.0, 0.86, 0.62, 0.42, 0.10]) * w * k, tone=tone * 0.72, dry=0.40, rough=0.42, load=0, pool=0.45)
        strike(zig + (0, w * k * 0.35), np.array([0.7, 0.5, 0.4, 0.3, 0.1]) * w * k, tone=tone, dry=0.50, rough=0.5, load=0)
    girth = np.array([2.3, 1.45, 1.16, 1.12, 1.0, 0.92, 0.74, 0.60]) * w
    strike(trunk, girth, tone=tone * 0.52, dry=0.34, rough=0.26, load=0, pool=0.85)
    strike(trunk + (w * 0.42, 0), girth * 0.52, tone=tone * 0.92, dry=0.56, rough=0.5, load=0)
    # Bark: short broken strokes that climb the trunk, and a few knots.
    bark = Hatch(ink.shape)
    for _ in range(150):
        f = rng.uniform(0, len(trunk) - 1.3)
        i = int(f)
        d = trunk[i + 1] - trunk[i]
        g = np.interp(f, np.arange(len(girth)), girth)
        across = rng.uniform(-0.85, 0.85)
        o = trunk[i] + d * (f - i) + (across * g, 0)
        ln = rng.uniform(0.10, 0.34)
        bark.line([o, o + d * ln * 0.5 + rng.normal(0, 2, 2), o + d * ln], rng.uniform(1.2, 3.4), 0.7, tone * rng.uniform(0.35, 0.95))
    glaze(wood, bark.ink(0.7) * smoothstep(0.02, 0.2, blur(wood, 3)))
    lift(ink, smoothstep(0.02, 0.25, blur(wood, 2.5)))
    glaze(ink, wood)
    glaze(ink, front.ink(0.6))


def bank(ink, points, depth, rng, tone=0.7):
    """A low shore: a rough edge, earth fading into water, reeds and stones."""
    H, W = ink.shape
    pts = np.array(points, float)
    xs = np.arange(int(pts[0][0]), min(W, int(pts[-1][0])))
    top = np.interp(xs, pts[:, 0], pts[:, 1]) + noise1(len(xs), 150, rng, 5) * 11
    full = np.full(W, H + 50.0)
    full[xs] = top
    d = np.arange(H)[:, None] - full[None, :]
    ramp = np.zeros(W)
    ramp[xs] = smoothstep(0, 0.35, (xs - xs[0]) / (xs[-1] - xs[0]))
    m = smoothstep(-1.5, 1.5, d) * (1 - smoothstep(depth * 0.15, depth, d + depth * 0.35 * (fbm(ink.shape, 120, rng, 4, (0.5, 2)) - 0.5)))
    lift(ink, m * 0.96)
    n = fbm(ink.shape, 80, rng, 5, stretch=(0.6, 1.8))
    glaze(ink, tone * m * ramp[None, :] * (0.12 + 0.62 * n * np.exp(-np.clip(d, 0, None) / (depth * 0.4))))
    stroke(ink, np.c_[xs, top][::3], [0.8, 3.0, 4.5, 3.5, 4.5, 3], rng, tone=tone * 1.2, dry=0.5, rough=0.5, load=0, resample=True)
    ht = Hatch(ink.shape)
    for _ in range(420):
        i = int(rng.beta(1.6, 1.0) * (len(xs) - 1))
        gx, gy = xs[i], top[i] + abs(rng.normal(0, depth * 0.24))
        ln = rng.uniform(14, 60)
        ht.line([(gx, gy), (gx + ln * 0.5, gy + rng.normal(2, 2)), (gx + ln, gy + rng.normal(5, 4))], rng.uniform(1, 2.4), 0.6, tone * rng.uniform(0.25, 0.8))
    for _ in range(46):
        i = int(rng.beta(1.3, 1.0) * (len(xs) - 1))
        for _ in range(rng.integers(3, 8)):
            gx, gy, ln, a = xs[i] + rng.normal(0, 9), top[i] + rng.uniform(0, 8), rng.uniform(14, 40), rng.normal(-0.18, 0.28)
            ht.line([(gx, gy), (gx + a * ln * 0.5, gy - ln * 0.6), (gx + a * ln * 1.3, gy - ln)], 1.8, 0.6, tone * rng.uniform(0.5, 1.1))
    glaze(ink, ht.ink(0.6))
    return xs, top


def mourner(ink, x, y, s, rng, tone=0.9):
    """Someone in a long robe, turned toward the water, hands folded in their sleeves."""
    P = lambda pts: [(x + a * s, y + b * s) for a, b in pts]
    stroke(ink, P([(0.00, -1.44), (0.06, -1.05), (0.05, -0.55), (0.02, 0.03)]), np.array([0.085, 0.185, 0.20, 0.235, 0.29]) * s, rng,
           tone=tone * 0.66, dry=0.16, rough=0.10, load=-0.12, pool=0.5, cut=True)
    stroke(ink, P([(0.12, -1.30), (0.17, -0.80), (0.20, -0.02)]), np.array([0.05, 0.06, 0.09]) * s, rng, tone=tone * 0.8, dry=0.42, rough=0.3, load=0)
    stroke(ink, P([(0.02, -1.28), (-0.14, -1.02), (-0.30, -0.92)]), np.array([0.085, 0.125, 0.085]) * s, rng, tone=tone * 0.86, dry=0.12, rough=0.12, load=0)
    stroke(ink, P([(-0.25, -0.95), (-0.27, -0.76), (-0.25, -0.60)]), np.array([0.09, 0.085, 0.015]) * s, rng, tone=tone * 0.74, dry=0.2, rough=0.2, load=0)
    dab(ink, x - 0.045 * s, y - 1.61 * s, 0.105 * s, 0.135 * s, rng, tone=0.55)
    stroke(ink, P([(-0.09, -1.74), (0.03, -1.74), (0.075, -1.58)]), np.array([0.03, 0.075, 0.05]) * s, rng, tone=0.98, dry=0, rough=0.1, load=0)
    dab(ink, x + 0.035 * s, y - 1.83 * s, 0.05 * s, 0.045 * s, rng, tone=0.98)
