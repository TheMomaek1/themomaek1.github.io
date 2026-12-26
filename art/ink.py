"""A small ink-wash engine.

Every painting is a float array of ink density (0 = bare paper, 1 = burnt ink).
Strokes and washes are glazed over one another, then `export` turns density
into a transparent WebP so that the page's own paper shows through.
"""
import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def noise1(n, period, rng, octaves=3):
    """Smooth 1-D noise in about [-1, 1]; `period` is in samples."""
    out, amp, total = np.zeros(n), 1.0, 0.0
    for _ in range(octaves):
        knots = rng.uniform(-1, 1, max(4, int(n / max(period, 1)) + 4))
        x = np.linspace(0, len(knots) - 1.001, n)
        i = x.astype(int)
        f = x - i
        f = f * f * (3 - 2 * f)
        out += amp * (knots[i] * (1 - f) + knots[i + 1] * f)
        total += amp
        amp *= 0.5
        period /= 2
    return out / total


def fbm(shape, scale, rng, octaves=4, stretch=(1, 1)):
    """2-D noise in about [0, 1]. `stretch` elongates it along (y, x)."""
    h, w = shape
    out, amp, total = np.zeros(shape, np.float32), 1.0, 0.0
    for _ in range(octaves):
        gh = max(2, int(np.ceil(h / (scale * stretch[0]))) + 2)
        gw = max(2, int(np.ceil(w / (scale * stretch[1]))) + 2)
        grid = rng.random((gh, gw)).astype(np.float32)
        out += amp * cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        total += amp
        amp *= 0.5
        scale = max(scale / 2, 1.5)
    return np.clip((out / total - 0.5) * 1.7 + 0.5, 0, 1)


def blur(a, s):
    return cv2.GaussianBlur(a.astype(np.float32), (0, 0), s) if s > 0 else a


def glaze(ink, add):
    """Lay transparent ink `add` over `ink`, in place."""
    ink[...] = 1 - (1 - ink) * (1 - np.clip(add, 0, 1))


def lift(ink, mask):
    """Take ink off where `mask` is 1, as if that part had been left dry."""
    ink *= 1 - np.clip(mask, 0, 1)


def bleed(ink, amount, scale, rng):
    """Feather edges the way unsized paper does, by displacing with noise."""
    h, w = ink.shape
    dx = (fbm(ink.shape, scale, rng, 3) - 0.5) * 2 * amount
    dy = (fbm(ink.shape, scale, rng, 3) - 0.5) * 2 * amount
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ink[...] = cv2.remap(ink, xx + dx, yy + dy, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)


def curve(points, step=1.5):
    """Catmull-Rom through `points`, resampled evenly."""
    p = np.asarray(points, float)
    if len(p) == 2:
        p = np.array([p[0], (p[0] + p[1]) / 2, p[1]])
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(q) - 2):
        t = np.linspace(0, 1, 24, endpoint=False)[:, None]
        a, b, c, d = q[i - 1], q[i], q[i + 1], q[i + 2]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2
                          + (3 * b - a - 3 * c + d) * t**3))
    out = np.vstack(out + [p[-1:]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(out, axis=0).T))]
    n = max(6, int(s[-1] / step))
    u = np.linspace(0, s[-1], n)
    return np.c_[np.interp(u, s, out[:, 0]), np.interp(u, s, out[:, 1])]


def stroke(ink, points, width, rng, tone=0.85, dry=0.3, pool=0.25, rough=0.12,
           load=0.35, soft=1.0, resample=True, cut=False):
    """One loaded brush stroke.

    width  number, or list of half-widths spread evenly along the stroke
    dry    how early the brush runs out and leaves streaks ("flying white")
    pool   extra ink gathered along the wet edge
    load   how much paler the stroke gets toward its end
    cut    end the stroke raggedly instead of with a round tip
    """
    p = curve(points) if resample else np.asarray(points, float)
    n = len(p)
    t = np.linspace(0, 1, n)
    wid = np.atleast_1d(np.asarray(width, float))
    w = np.interp(t, np.linspace(0, 1, len(wid)), wid) if len(wid) > 1 else np.full(n, wid[0])
    wm = float(w.max())
    pad = wm * 1.5 + 4
    H, W = ink.shape
    x0, y0 = np.maximum(np.floor(p.min(0) - pad), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(p.max(0) + pad), [W, H]).astype(int)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    px = np.c_[xx.ravel(), yy.ravel()].astype(float)
    dist, idx = cKDTree(p).query(px, distance_upper_bound=pad)
    ok = np.isfinite(dist)
    if not ok.any():
        return
    dist, idx, px = dist[ok], idx[ok], px[ok]
    tan = np.gradient(p, axis=0)
    tan /= np.hypot(tan[:, 0], tan[:, 1])[:, None] + 1e-9
    v = px - p[idx]
    side = np.sign(tan[idx, 0] * v[:, 1] - tan[idx, 1] * v[:, 0])
    # The two edges of a real stroke wander independently.
    e1 = 1 + rough * noise1(n, 70, rng, 4)
    e2 = 1 + rough * noise1(n, 70, rng, 4)
    wi = np.maximum(w[idx] * np.where(side > 0, e1[idx], e2[idx]), 0.05)
    u = dist / wi
    aa = np.clip(soft / wi, 0.02, 0.9)
    cover = 1 - smoothstep(1 - aa, 1 + aa, u)
    # Bristle marks: noise that is fine across the brush and long along it.
    rows = max(8, int(wm * 1.3))
    tex = fbm((rows, n), 2.2, rng, 3, stretch=(1, max(12, n / 14)))
    grain = fbm((rows, n), 2.0, rng, 2)
    r = np.clip(((side * u * 0.5 + 0.5) * (rows - 1)), 0, rows - 1).astype(int)
    b = tex[r, idx] * 0.8 + grain[r, idx] * 0.2
    ti = t[idx]
    th = dry * (0.25 + 0.95 * ti)
    streak = smoothstep(th - 0.10, th + 0.12, b) if dry > 0 else 1.0
    if cut:
        past = (tan[idx] * v).sum(1) * np.where(idx == n - 1, 1, 0)
        rag = noise1(rows, 3, rng, 2)[r] * wm * 0.28
        cover = cover * (1 - smoothstep(rag - 1.5, rag + 1.5, past))
    a = tone * (1 - load * ti) * (0.80 + 0.3 * b)
    a = a * (1 + pool * np.exp(-(((1 - u) / 0.16) ** 2))) * cover * streak
    sub = ink[y0:y1, x0:x1].ravel()
    k = np.flatnonzero(ok)
    sub[k] = 1 - (1 - sub[k]) * (1 - np.clip(a, 0, 0.985))
    ink[y0:y1, x0:x1] = sub.reshape(y1 - y0, x1 - x0)


class Hatch:
    """Many quick little strokes, drawn onto one 8-bit layer for speed."""

    def __init__(self, shape):
        self.a = np.zeros(shape, np.uint8)

    def line(self, pts, w0, w1, tone):
        pts = np.asarray(pts, float)
        n = len(pts) - 1
        for i in range(n):
            f = (i + 0.5) / n
            w = w0 + (w1 - w0) * f
            t = tone * (1 - 0.35 * f) * min(1.0, w)
            a, b = (pts[i] * 16).astype(int), (pts[i + 1] * 16).astype(int)
            cv2.line(self.a, tuple(map(int, a)), tuple(map(int, b)), int(255 * min(t, 1)),
                     max(1, int(round(w))), cv2.LINE_AA, 4)

    def dab(self, x, y, rx, ry, angle, tone):
        cv2.ellipse(self.a, (int(x * 16), int(y * 16)), (max(8, int(rx * 16)), max(8, int(ry * 16))),
                    angle, 0, 360, int(255 * min(tone, 1)), -1, cv2.LINE_AA, 4)

    def ink(self, soft=0.6):
        return blur(self.a.astype(np.float32) / 255, soft)


def wash(ink, mask, tone, rng, edge=0.5, edge_w=5, mottled=0.45, scale=90):
    """A pool of dilute ink: mottled inside, darker where it dried at the rim."""
    m = np.clip(mask, 0, 1).astype(np.float32)
    inner = blur(m, edge_w)
    rim = np.clip(m - inner, 0, 1) * 2 * edge
    body = m * (1 - mottled + mottled * 1.3 * fbm(m.shape, scale, rng, 5))
    glaze(ink, tone * np.clip(body + rim, 0, 1.6))


def dab(ink, x, y, rx, ry, rng, tone=0.6, rim=0.45, angle=0.0):
    """One touch of a wet brush tip."""
    H, W = ink.shape
    p = int(max(rx, ry) * 1.5 + 4)
    x0, x1, y0, y1 = max(0, int(x) - p), min(W, int(x) + p + 1), max(0, int(y) - p), min(H, int(y) + p + 1)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    c, s = np.cos(angle), np.sin(angle)
    u, v = ((xx - x) * c + (yy - y) * s) / rx, (-(xx - x) * s + (yy - y) * c) / ry
    th = np.arctan2(v, u)
    k = rng.uniform(-1, 1, 4) * (0.07, 0.05, 0.04, 0.03)
    q = rng.uniform(0, 6.28, 4)
    rad = np.hypot(u, v) / (1 + sum(k[i] * np.sin((i + 1) * th + q[i]) for i in range(4)))
    e = 1.2 / max(1.5, min(rx, ry))
    m = 1 - smoothstep(1 - e, 1 + e, rad)
    lx, ly = rng.uniform(-0.4, 0.4, 2)
    pool = 0.72 + 0.5 * np.clip(np.hypot(u - lx, v - ly), 0, 1)
    glaze(ink[y0:y1, x0:x1], tone * m * (pool + rim * np.exp(-((1 - rad) / 0.16) ** 2)))


def finish(ink, rng, grain=0.16, feather=0.8, bloom=0.16, bloom_r=9):
    """Let the ink settle into the sheet."""
    bleed(ink, feather * 1.6, 26, rng)
    bleed(ink, feather * 0.7, 5, rng)
    if bloom:
        glaze(ink, blur(ink, bloom_r) * bloom)
    g = fbm(ink.shape, 2.4, rng, 2) * 0.6 + fbm(ink.shape, 5, rng, 2, stretch=(1, 3)) * 0.4
    ink *= 1 - grain + grain * 1.6 * g
    np.clip(ink, 0, 1, out=ink)


# Diluted ink shifts from warm black toward a cool blue-grey.
DARK = np.array([22, 23, 25], np.float32)
PALE = np.array([74, 86, 94], np.float32)


def to_rgba(ink):
    d = np.clip(ink, 0, 1)
    k = smoothstep(0.05, 0.75, d)[..., None]
    rgb = PALE * (1 - k) + DARK * k
    a = np.clip(d * 1.02, 0, 1)
    a[a < 0.012] = 0
    return np.dstack([rgb, a * 255]).round().astype(np.uint8)


def export(ink, path, size=None, quality=72, alpha=None):
    im = Image.fromarray(to_rgba(ink), 'RGBA')
    if size:
        im = im.resize(size, Image.LANCZOS)
    im.save(path, 'WEBP', quality=quality, alpha_quality=alpha or quality, method=6)


def preview(layers, path, paper=(238, 239, 234), size=None):
    if not isinstance(layers, (list, tuple)):
        layers = [layers]
    h, w = layers[0].shape
    im = Image.new('RGBA', (w, h), paper + (255,))
    for l in layers:
        im.alpha_composite(Image.fromarray(to_rgba(l), 'RGBA'))
    im = im.convert('RGB')
    if size:
        im = im.resize(size, Image.LANCZOS)
    im.save(path, quality=90)
    return im
