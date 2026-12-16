"""Wind Field: offsets that blow one way across the canvas, fanned, gusty and bent by edges.

Direction is where the wind blows (counter-clockwise on screen from the right, as
every direction here). Spread fans the wind out of a point behind the canvas: it is
the angle between the rays at the two ends of the canvas's upwind edge (the extent
of the canvas across the wind, on the side the wind comes from), so 0 is parallel
wind and 60° a fan like light rays from a source just out of frame. The source is
on the canvas's centre line, at distance (extent across the wind / 2) /
tan(Spread / 2) behind that edge, so it is always outside the canvas; near ±180° it
approaches the edge. A negative Spread makes the rays converge on a point that far
beyond the downwind edge instead. Every ray is straight; only the direction varies,
never the length.

Turbulence comes in two styles. Turn (the default) turns each offset by fractal
noise: about 95 % of offsets are turned by less than Turbulence (in degrees).
Turning rather than adding noise keeps every offset the same length, so streaks
stay even; but the turned field has places where it converges and diverges, so
Advect piles content up into soft blobs. Curl adds swirls instead: the curl of
fractal noise (its gradient turned by 90°), which is divergence-free, so it only
stretches and folds what it carries, into the thin wisps and eddies of smoke. Its
average speed is Turbulence / 60 × Amount (60: as fast as the wind; 180: three
times), and offsets vary in length (0 where a swirl cancels the wind). In both
styles Gust size is the coarsest noise cell, as a percentage of the canvas's long
side, and Detail the number of octaves (each half the size and half the weight; for
curl, each octave swirls about as fast as the last, so more Detail adds wisps).

Follow edges bends the wind around the edges of the guide input (an image's OKLab
lightness, or a scalar's own contours, as in Edge Flow): the part of the wind that
crosses an edge is removed, in proportion to Follow edges × the edge's strength ×
its coherence, so the wind slides along strong straight edges and blows straight
through flat areas (a slip boundary in fluid terms). Unlike Edge Flow's, the result
has a consistent sign: it always points with the wind. Where the wind meets an edge
nearly head-on and Follow edges is near 1, the flow splits and the offsets shorten
to 0 there. Blur, Smooth and Strength are Edge Flow's: gradients blurred by Blur
(at least 2 px, the finest detail a proxy shows), their directions averaged over
Smooth (larger values deflect the wind over a wider band around each edge), and
Strength scales the edge strength (capped at 1). With Follow edges 0 the guide is
not read: it only sets the canvas. For an image guide, transparent areas don't
deflect the wind.

Amount is the length of every offset (the wind's, before Curl's swirls), as a percentage of the canvas's long side.
Smear, Advect, Displace and Flow Sort multiply it by their own Amount.

Resolution: the fan's geometry and the noise are in fractions of the canvas, noise
sampled on a grid at fixed fractions of the long side (imgfx.noise.fbm_canvas), and
Blur and Smooth are spatial, so proxy and full render match.
"""

import numpy as np

from imgfx import noise
from imgfx.color import rgb_to_oklab
from imgfx.filters import edge_normaliser, orientation, structure_tensor, unpremultiply

NAME = "Wind Field"
CATEGORY = "Field"
DESCRIPTION = "Offsets blowing one way (parallel or fanned), turned by gusts and bent along edges."
INPUTS = {"guide": ["image", "scalar"]}
OUTPUT = "vector"
PARAMS = {
    "direction":  {"type": "angle", "default": 0.0, "step": 1.0},
    "spread":     {"type": "angle", "default": 0.0, "min": -170.0, "max": 170.0, "step": 1.0},
    "amount":     {"type": "float", "default": 1.0, "min": 0.0, "max": 25.0, "step": 0.05,
                   "label": "Amount (% of long side)"},
    "turbulence": {"type": "float", "default": 0.0, "min": 0.0, "max": 180.0, "step": 1.0,
                   "label": "Turbulence"},
    "style":      {"type": "enum", "default": "turn", "options": ["turn", "curl"],
                   "label": "Turbulence style"},
    "gust_size":  {"type": "float", "default": 30.0, "min": 1.0, "max": 200.0, "step": 0.5,
                   "label": "Gust size (% of long side)"},
    "detail":     {"type": "int", "default": 3, "min": 1, "max": 6},
    "seed":       {"type": "seed", "default": 1},
    "follow":     {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                   "label": "Follow edges"},
    "blur":       {"type": "float", "default": 2.0, "min": 2.0, "max": 50.0, "step": 0.5, "spatial": True,
                   "label": "Blur (px)"},
    "smooth":     {"type": "float", "default": 16.0, "min": 0.5, "max": 200.0, "step": 0.5, "spatial": True,
                   "label": "Smooth (px)"},
    "strength":   {"type": "float", "default": 4.0, "min": 0.1, "max": 50.0, "step": 0.1},
}

_SPLIT = 0.25  # offsets fade to 0 where less than this fraction of the wind survives an edge


def wind_directions(w: int, h: int, direction: float, spread: float) -> tuple[np.ndarray, np.ndarray]:
    """Unit (ux, uy) of the wind at each pixel: parallel, or fanned from or to a point."""
    a = np.radians(direction)
    dx, dy = float(np.cos(a)), -float(np.sin(a))  # screen y points down
    if abs(spread) < 1e-3:
        return np.full((h, w), dx, np.float32), np.full((h, w), dy, np.float32)
    across = (abs(dy) * w + abs(dx) * h) / 2  # half the canvas's extent across the wind
    along = (abs(dx) * w + abs(dy) * h) / 2   # half its extent along the wind
    dist = along + across / np.tan(np.radians(abs(spread)) / 2)  # from the centre
    side = -1.0 if spread > 0 else 1.0  # source behind the canvas, or focus ahead of it
    ox, oy = w / 2 + side * dx * dist, h / 2 + side * dy * dist
    x = (np.arange(w, dtype=np.float32) + 0.5)[None, :]
    y = (np.arange(h, dtype=np.float32) + 0.5)[:, None]
    vx, vy = x - np.float32(ox), y - np.float32(oy)
    if spread < 0:
        vx, vy = -vx, -vy
    length = np.maximum(np.hypot(vx, vy), 1e-6)
    return (vx / length).astype(np.float32), (vy / length).astype(np.float32)


def run(guide, direction, spread, amount, turbulence, style, gust_size, detail, seed, follow, blur, smooth,
        strength, ctx):
    h, w = guide.shape[:2]
    ux, uy = wind_directions(w, h, direction, spread)
    if turbulence > 0 and style == "curl":
        cx, cy = noise.curl_canvas(w, h, gust_size / 100, detail, 0.5, seed)
        k = np.float32(turbulence / 60)
        ux, uy = ux + k * cx, uy + k * cy
    elif turbulence > 0:
        # About 95 % of turns within ±Turbulence: the noise has standard deviation ~1.
        turn = noise.fbm_canvas(w, h, gust_size / 100, detail, 0.5, seed)
        turn *= np.float32(np.radians(turbulence) / 2)
        c, s = np.cos(turn), np.sin(turn)
        ux, uy = ux * c + uy * s, uy * c - ux * s  # counter-clockwise on screen
    scale = np.ones((h, w), np.float32)
    if follow > 0:
        before = np.hypot(ux, uy)
        if guide.ndim == 2:
            plane, alpha = np.asarray(guide, np.float32), None
        else:
            rgb, alpha = unpremultiply(guide)
            plane = rgb_to_oklab(np.maximum(rgb, 0))[..., 0]
        jxx, jxy, jyy = structure_tensor(plane, blur, smooth, alpha)
        angle, coherence, energy = orientation(jxx, jxy, jyy)
        edge = np.clip(energy * np.float32(edge_normaliser(blur) * strength), 0, 1) * coherence
        if alpha is not None:
            edge *= alpha
        k = np.float32(follow) * edge.astype(np.float32)
        nx, ny = np.cos(angle), np.sin(angle)  # across the edge (an axis; the sign cancels)
        cross = (ux * nx + uy * ny) * k
        ux, uy = ux - cross * nx, uy - cross * ny
        # The fraction of each offset's length that survives (1 everywhere for Turn).
        left = np.hypot(ux, uy) / np.maximum(before, 1e-6)
        scale = np.clip(left / _SPLIT, 0, 1) / np.maximum(left, 1e-6)
    scale = scale * np.float32(amount / 100 * max(ctx.width, ctx.height))
    out = np.empty((h, w, 2), np.float32)
    out[..., 0] = ux * scale
    out[..., 1] = uy * scale
    return out
