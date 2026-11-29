"""Stand-alone prototype: flame, spark and lightning effects driven by an image's edges.

Not part of imgfx: no imports from it, only NumPy, SciPy, OpenCV and scikit-image.
It shows the simpler options from the scoping discussion side by side, so we can
judge the looks before designing algorithm files:

  flame_smear      Edge colours smeared upwards (what existing stages nearly do)
  flame_trails     Heat traced back through turbulence, cooling, breaking into tongues
  flame_lick       The same, flowing from bright areas towards dark ones
  sparks_hot       Particles thrown off the edges, gravity and drag, cooling as they fly
  sparks_colour    The same particles in the image's colours
  bolt_geodesic    A lightning tree: cheapest paths through noisy edge cost
  bolt_midpoint    A lightning bolt by recursive midpoint displacement, with branches
  electric_edges   Jittered skeleton of the edges, glowing

Everything is computed in linear light; emission is added (plus) over the image,
glow is a sum of blurs, and a highlight shoulder rolls values above 1 into white.

    .venv/bin/python prototypes/fire_fx.py [IMAGE] [--out DIR] [--seed N] [--dim F]

Without IMAGE it uses scikit-image's bundled "rocket" photo. Writes each effect as
a PNG and a contact sheet, contact.png, to DIR (default output/fx, git-ignored).
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from skimage import data, graph, morphology

LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)


# ----------------------------------------------------------------------- colour

def srgb_to_linear(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(v):
    v = np.clip(v, 0, 1)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)


def shoulder(rgb, knee=0.8):
    """Scale each colour as a whole so its largest channel rolls smoothly into 1."""
    m = rgb.max(axis=-1, keepdims=True)
    soft = knee + (1 - knee) * (1 - np.exp(-(m - knee) / (1 - knee)))
    return rgb * np.where(m > knee, soft / np.maximum(m, 1e-6), 1)


def _g(lam, mu, s1, s2):
    s = np.where(lam < mu, s1, s2)
    return np.exp(-0.5 * ((lam - mu) / s) ** 2)


def _blackbody_table(t_min=800.0, t_max=7000.0, n=256):
    """Chromaticity of a black body from t_min to t_max kelvin, as linear sRGB with
    the largest channel 1. CIE 1931 matching functions by Wyman, Sloan & Shirley's
    multi-lobe fit; colours outside sRGB (deep reds) lose their negative channels."""
    lam = np.arange(380.0, 781.0, 5.0)
    xb = 1.056 * _g(lam, 599.8, 37.9, 31.0) + 0.362 * _g(lam, 442.0, 16.0, 26.7) - 0.065 * _g(lam, 501.1, 20.4, 26.2)
    yb = 0.821 * _g(lam, 568.8, 46.9, 40.5) + 0.286 * _g(lam, 530.9, 16.3, 31.1)
    zb = 1.217 * _g(lam, 437.0, 11.8, 36.0) + 0.681 * _g(lam, 459.0, 26.0, 13.8)
    to_rgb = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    out = []
    for t in np.linspace(t_min, t_max, n):
        lm = lam * 1e-9
        planck = 1 / (lm ** 5 * (np.exp(1.4388e-2 / (lm * t)) - 1))
        rgb = to_rgb @ np.array([(planck * xb).sum(), (planck * yb).sum(), (planck * zb).sum()])
        rgb = np.maximum(rgb, 0)
        out.append(rgb / rgb.max())
    return np.array(out, np.float32)


BLACKBODY = _blackbody_table()


def fire_ramp(heat, intensity=3.0):
    """Heat 0..1 -> emitted linear rgb: temperature rises with heat (dull red to
    yellow-white) and brightness rises steeply, so cool edges are dim and red."""
    h = np.clip(heat, 0, 1)
    rgb = BLACKBODY[(h * (len(BLACKBODY) - 1)).astype(int)]
    return rgb * (intensity * h ** 2.2)[..., None]


def electric_ramp(core, intensity=2.5, tint=(0.25, 0.45, 1.0)):
    """Intensity 0..1 -> blue-violet fringe with a white core."""
    c = np.clip(core, 0, None)[..., None]
    white = np.clip(c, 0, 1) ** 2
    return intensity * c * (np.array(tint, np.float32) * (1 - white) + white)


def glow(rgb, long_side, strength=1.0):
    """Bloom: the emission plus wider and wider blurs of it."""
    out = rgb.copy()
    for frac, w in [(0.002, 0.6), (0.006, 0.45), (0.018, 0.3), (0.05, 0.2)]:
        s = max(0.5, frac * long_side)
        out += strength * w * cv2.GaussianBlur(rgb, (0, 0), s)
    return out


# ---------------------------------------------------------------- image features

def lightness(rgb):
    return np.cbrt(np.maximum(rgb @ LUM, 0)).astype(np.float32)  # roughly perceptual


def edge_strength(rgb, blur):
    lum = cv2.GaussianBlur(lightness(rgb), (0, 0), blur)
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3) / 8
    mag = np.hypot(gx, gy) * blur * 4           # gradients scaled by the blur radius
    return np.clip(mag, 0, 1).astype(np.float32), gx, gy


def emitter(edges, lo=0.08, hi=0.3):
    """Edges -> 0..1 source strength: weak edges emit nothing, strong ones fully."""
    t = np.clip((edges - lo) / (hi - lo), 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)


def fbm(h, w, cell, seed, octaves=4, aspect=1.0):
    """Value noise in 0..1, cells of `cell` pixels (taller by `aspect`)."""
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        cx = max(cell / 2 ** o, 1.0)
        cy = cx * aspect
        gw, gh = int(w / cx) + 3, int(h / cy) + 3
        grid = rng.random((gh, gw)).astype(np.float32)
        big = cv2.resize(grid, (int(gw * cx), int(gh * cy)), interpolation=cv2.INTER_CUBIC)
        out += amp * big[:h, :w]
        total += amp
        amp *= 0.5
    return np.clip(out / total, 0, 1)


def noise_field(h, w, cell, amp, seed):
    return np.dstack([(fbm(h, w, cell, seed + i) - 0.5) * 2 * amp for i in (0, 1)]).astype(np.float32)


def sample(arr, x, y):
    return cv2.remap(arr, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# ----------------------------------------------------------------------- flames

def flame_smear(rgb, edges, long_side, seed):
    """Edge colours (image colour where it has edges) dragged upwards along a wavy
    field: a one-sided smear, as the Smear stage's "trail" would do."""
    h, w = edges.shape
    src = rgb / np.maximum(rgb.max(-1, keepdims=True), 0.05) * emitter(edges)[..., None]
    field = noise_field(h, w, long_side * 0.06, 0.6, seed)
    field[..., 1] -= 1.0
    length, n = long_side * 0.08, 40
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y, acc = xs.copy(), ys.copy(), np.zeros_like(rgb)
    for k in range(n):
        v = sample(field, x, y)
        x -= v[..., 0] * length / n
        y -= v[..., 1] * length / n
        acc += sample(src, x, y) * (1 - k / n)
    emission = glow(acc / n * 2.5, long_side, 0.8)
    return emission


def flame_heat(edges, field, long_side, seed, height=0.12, n=48):
    """Heat at each pixel: walk back against the flow and collect the source met on
    the way. Contributions cool with distance, and only survive that far where a
    vertically stretched noise ("tongues") is high enough, so flames break up."""
    h, w = edges.shape
    src = emitter(edges)
    tongues = fbm(h, w, long_side * 0.02, seed + 7, octaves=3, aspect=3.0)
    tongues = np.clip((tongues - 0.25) * 1.8, 0, 1)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = xs.copy(), ys.copy()
    acc = np.zeros((h, w), np.float32)
    step = long_side * height / n
    for k in range(n):
        t = k / n
        v = sample(field, x, y)
        x -= v[..., 0] * step
        y -= v[..., 1] * step
        reach = np.clip((tongues * 1.3 - t) * 5, 0, 1)
        acc += sample(src, x, y) * reach * (1 - t) ** 1.5
    return 1 - np.exp(-acc / n * 6)


def flame_trails(rgb, edges, long_side, seed):
    h, w = edges.shape
    field = noise_field(h, w, long_side * 0.05, 0.7, seed)   # turbulence
    field[..., 1] -= 1.0                                      # rising
    heat = flame_heat(edges, field, long_side, seed)
    return glow(fire_ramp(heat), long_side, 0.7)


def flame_lick(rgb, edges, long_side, seed):
    """Flames leaving bright areas towards darker ones (down the blurred lightness)."""
    h, w = edges.shape
    lum = cv2.GaussianBlur(lightness(rgb), (0, 0), long_side * 0.01)
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy) + 1e-6
    field = -np.dstack([gx / mag, gy / mag])
    field += noise_field(h, w, long_side * 0.04, 0.6, seed)
    field[..., 1] -= 0.3                                      # a little buoyancy
    heat = flame_heat(edges, field.astype(np.float32), long_side, seed, height=0.08)
    return glow(fire_ramp(heat), long_side, 0.7)


# ----------------------------------------------------------------------- sparks

def _splat(canvas, x, y, rgb):
    """Add rgb at float positions with bilinear weights."""
    h, w = canvas.shape[:2]
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    for dx, dy, wt in [(0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)]:
        xi, yi = x0 + dx, y0 + dy
        ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        for c in range(3):
            np.add.at(canvas[..., c], (yi[ok], xi[ok]), rgb[ok, c] * wt[ok])


def sparks(rgb, edges, long_side, seed, colour="hot", count=220):
    h, w = edges.shape
    rng = np.random.default_rng(seed)
    p = emitter(edges).ravel() ** 2
    idx = rng.choice(p.size, size=count, p=p / p.sum())
    py, px = np.divmod(idx, w)
    pos = np.stack([px + rng.random(count), py + rng.random(count)], 1).astype(np.float32)
    base = rgb[py, px] / np.maximum(rgb[py, px].max(1, keepdims=True), 1e-3)   # hue of the source
    ang = np.deg2rad(-90 + rng.normal(0, 40, count))
    speed = long_side * 0.35 * rng.lognormal(0, 0.45, count)
    vel = np.stack([np.cos(ang), np.sin(ang)], 1) * speed[:, None]
    life = rng.uniform(0.25, 1.0, count)
    gravity, drag, steps, dur = long_side * 0.9, 1.2, 60, 0.7
    dt = dur / steps
    canvas = np.zeros((h, w, 3), np.float32)
    for k in range(steps):
        age = k * dt / dur
        alive = age < life
        new = pos + vel * dt
        heat = np.clip(1 - age / life, 0, 1)
        if colour == "hot":
            col = BLACKBODY[(0.35 + 0.65 * heat).clip(0, 1).__mul__(255).astype(int)] * (heat ** 1.5)[:, None]
        else:
            col = base * (heat ** 1.2)[:, None]
        for s in range(3):                                    # sub-steps make streaks
            q = pos + (new - pos) * (s / 3)
            _splat(canvas, q[alive, 0], q[alive, 1], col[alive] * 0.9)
        vel[:, 1] += gravity * dt
        vel *= np.exp(-drag * dt)
        pos = new
    canvas = cv2.GaussianBlur(canvas, (0, 0), max(0.6, long_side * 0.0008))
    return glow(canvas * 1.2, long_side, 0.6)


# -------------------------------------------------------------------- lightning

def _draw_paths(shape, paths, weights, long_side):
    """Antialiased polylines, added up: where branches share a path it gets brighter."""
    h, w = shape
    acc = np.zeros((h, w), np.float32)
    thick = max(1, int(round(long_side * 0.0015)))
    for pts, wt in zip(paths, weights):
        tmp = np.zeros((h, w), np.uint8)
        cv2.polylines(tmp, [np.round(pts * 16).astype(np.int32)], False, 255, thick, cv2.LINE_AA, shift=4)
        acc += tmp.astype(np.float32) / 255 * wt
    return acc


def bolt_geodesic(rgb, edges, long_side, seed, root=(0.5, 0.0), branches=40):
    """Cheapest paths from a root to random points on the edges, through a cost that
    is low on edges and noisy everywhere. Paths that share a route merge into a trunk."""
    h, w = edges.shape
    gs = 320 / max(h, w)                                       # solve on a small grid
    gh, gw = int(h * gs), int(w * gs)
    e = cv2.resize(edges, (gw, gh), interpolation=cv2.INTER_AREA)
    rng = np.random.default_rng(seed)
    jag = rng.random((gh, gw)).astype(np.float32) ** 3
    cost = 0.3 + 4 * jag + 2.5 * (1 - e)
    mcp = graph.MCP_Geometric(cost)
    r = (min(int(root[1] * gh), gh - 1), min(int(root[0] * gw), gw - 1))
    mcp.find_costs([r])
    p = emitter(e).ravel() ** 2
    targets = rng.choice(p.size, size=branches, p=p / p.sum())
    paths, weights = [], []
    for i, t in enumerate(sorted(targets, key=lambda t: -np.hypot(*(np.divmod(t, gw) - np.array(r))))):
        tr = np.array(mcp.traceback(tuple(np.divmod(t, gw))), np.float32)[:, ::-1]  # (x, y)
        tr = cv2.approxPolyDP(tr.reshape(-1, 1, 2), 0.9, False).reshape(-1, 2)    # zigzag segments
        paths.append((tr + 0.5) / gs)
        weights.append(1.5 if i == 0 else 0.35)
    acc = _draw_paths((h, w), paths, weights, long_side)
    return glow(electric_ramp(1 - np.exp(-acc * 1.2)), long_side, 1.2)


def _midpoint(a, b, rough, depth, rng, out, weight, branch_p=0.35):
    if depth == 0:
        out.append((np.array([a, b]), weight))
        return
    d = b - a
    n = np.array([-d[1], d[0]])
    m = (a + b) / 2 + n * rng.normal(0, rough)
    _midpoint(a, m, rough, depth - 1, rng, out, weight, branch_p)
    _midpoint(m, b, rough, depth - 1, rng, out, weight, branch_p)
    if depth >= 3 and rng.random() < branch_p:               # fork off a thinner branch
        ang = rng.choice([-1, 1]) * rng.uniform(0.3, 0.7)
        c, s = np.cos(ang), np.sin(ang)
        bd = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]]) * rng.uniform(0.5, 0.9)
        _midpoint(m, m + bd, rough, depth - 1, rng, out, weight * 0.4, branch_p * 0.7)


def bolt_midpoint(rgb, edges, long_side, seed, root=(0.5, 0.0)):
    """Recursive midpoint displacement from the root to the strongest edge point."""
    h, w = edges.shape
    rng = np.random.default_rng(seed)
    blurred = cv2.GaussianBlur(edges, (0, 0), long_side * 0.01)
    ty, tx = np.unravel_index(np.argmax(blurred * (np.arange(h)[:, None] > h * 0.3)), blurred.shape)
    segs = []
    _midpoint(np.array([root[0] * w, root[1] * h]), np.array([tx, ty], float), 0.2, 8, rng, segs, 1.0)
    acc = _draw_paths((h, w), [s for s, _ in segs], [wt for _, wt in segs], long_side)
    return glow(electric_ramp(np.clip(acc, 0, 1.5)), long_side, 1.2)


def electric_edges(rgb, edges, long_side, seed):
    """Thin lines along the strongest edges, jittered by fine noise, twice."""
    h, w = edges.shape
    lines = morphology.skeletonize(emitter(edges) > 0.5).astype(np.float32)
    if long_side > 1500:
        lines = ndimage.binary_dilation(lines, iterations=int(long_side / 1500)).astype(np.float32)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    acc = np.zeros((h, w), np.float32)
    for i in range(2):
        f = noise_field(h, w, long_side * 0.012, long_side * 0.006, seed + 10 * i)
        acc += sample(lines, xs + f[..., 0], ys + f[..., 1])
    acc = cv2.GaussianBlur(acc, (0, 0), 0.7)
    return glow(electric_ramp(np.clip(acc, 0, 1.5), 1.5), long_side, 0.6)


# ------------------------------------------------------------------------- main

EFFECTS = {
    "flame_smear": ("Flame: edge colours smeared up", flame_smear),
    "flame_trails": ("Flame: heat trails + tongues", flame_trails),
    "flame_lick": ("Flame: bright -> dark", flame_lick),
    "sparks_hot": ("Sparks: cooling", lambda *a: sparks(*a, colour="hot")),
    "sparks_colour": ("Sparks: image colours", lambda *a: sparks(*a, colour="image")),
    "bolt_geodesic": ("Lightning: geodesic tree", bolt_geodesic),
    "bolt_midpoint": ("Lightning: midpoint", bolt_midpoint),
    "electric_edges": ("Electric edges", electric_edges),
}


def load(path, max_side):
    if path is None:
        img = data.rocket()
    else:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise SystemExit(f"can't read {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rgb = srgb_to_linear(img.astype(np.float32) / 255)
    s = max_side / max(rgb.shape[:2])
    if s < 1:
        rgb = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return rgb


def to_8bit(rgb):
    return (linear_to_srgb(shoulder(rgb)) * 255 + 0.5).astype(np.uint8)


def label(img8, text):
    bar = np.full((28, img8.shape[1], 3), 24, np.uint8)
    cv2.putText(bar, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    return np.vstack([bar, img8])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", nargs="?")
    ap.add_argument("--out", default="output/fx")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dim", type=float, default=0.6, help="background brightness under the effects")
    ap.add_argument("--max-side", type=int, default=1200)
    ap.add_argument("--only", nargs="*", choices=list(EFFECTS))
    args = ap.parse_args()

    rgb = load(args.image, args.max_side)
    h, w = rgb.shape[:2]
    long_side = max(h, w)
    edges, _, _ = edge_strength(rgb, blur=max(1.0, long_side * 0.002))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tiles = [label(to_8bit(rgb), "Original")]
    for key in args.only or EFFECTS:
        title, fn = EFFECTS[key]
        t = time.perf_counter()
        emission = fn(rgb, edges, long_side, args.seed)
        img8 = to_8bit(rgb * args.dim + emission)
        print(f"{key:16s} {time.perf_counter() - t:5.1f} s")
        cv2.imwrite(str(out / f"{key}.png"), cv2.cvtColor(img8, cv2.COLOR_RGB2BGR))
        tiles.append(label(img8, title))

    tw = 480
    tiles = [cv2.resize(t, (tw, int(t.shape[0] * tw / t.shape[1])), interpolation=cv2.INTER_AREA) for t in tiles]
    th = max(t.shape[0] for t in tiles)
    tiles = [np.vstack([t, np.zeros((th - t.shape[0], tw, 3), np.uint8)]) for t in tiles]
    cols = 3
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(str(out / "contact.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print(f"wrote {out}/contact.png")


if __name__ == "__main__":
    main()
