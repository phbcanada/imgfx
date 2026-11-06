"""Radial Field: offsets out of, into or around a centre point (bursts, zooms, vortices).

Direction turns every offset away from straight out of the centre: 0° points
outwards (a burst), 180° inwards (an implosion), 90° counter-clockwise around the
centre on screen and -90° clockwise (a vortex); angles in between give spirals.

Strength is the length of the offsets where the profile is at full strength, as
a fraction of Radius, so changing Radius scales the whole effect without changing
its shape. With R = Radius and d the distance from the centre, the length is
Strength × R × profile(d / R):
  constant   1 inside R and 0 outside: a disc that bursts or spins against a still
             background, torn at its edge
  grow       knee(d / R): rising in a straight line from the centre, so inside R
             each offset is Strength × d. Content moves in proportion to its
             distance: with Displace, Strength 0.2 enlarges (burst) or shrinks
             (implosion) the middle by about 20 %; with Advect a vortex turns the
             inner disc rigidly by Strength radians (1 ≈ 57°, 1.57 a quarter turn).
             Around R it rounds off towards Strength × R. The largest Radius
             zooms or turns the whole canvas.
  fade       1 - knee(d / R): Strength × R at the centre, falling in a straight
             line and rounding off towards 0 around R
where knee(x) = x / (1 + x⁴)^¼ is within 2 % of x up to x = 0.5, 0.84 at 1,
0.96 at 1.5, and approaches 1 without a corner. Negative Strength reverses every
offset. Smear, Displace and Advect multiply the offsets by their own Amount.

Rays break the field into that many wedges of random length (Ray contrast sets how
much they differ, Seed picks them): with Smear this gives starbursts and light
streaks, with Displace a jagged explosion.

Resolution: the centre and Radius are fractions of the canvas (Radius of its long
side) and Strength a fraction of Radius, so proxy and full render match.
"""

import numpy as np

NAME = "Radial Field"
CATEGORY = "Field"
DESCRIPTION = "Offsets out of, into or around a point: bursts, zooms, vortices and spirals."
INPUTS = {}
OUTPUT = "vector"
PARAMS = {
    "direction":    {"type": "float", "default": 0.0, "min": -180.0, "max": 180.0, "step": 1.0,
                     "label": "Direction (°)"},
    "strength":     {"type": "float", "default": 0.25, "min": -4.0, "max": 4.0, "step": 0.01,
                     "label": "Strength (× radius)"},
    "profile":      {"type": "enum", "default": "grow", "options": ["constant", "grow", "fade"]},
    "radius":       {"type": "float", "default": 0.5, "min": 0.01, "max": 4.0, "step": 0.01},
    "center_x":     {"type": "float", "default": 0.5, "min": -0.5, "max": 1.5, "step": 0.01},
    "center_y":     {"type": "float", "default": 0.5, "min": -0.5, "max": 1.5, "step": 0.01},
    "rays":         {"type": "int", "default": 0, "min": 0, "max": 500},
    "ray_contrast": {"type": "float", "default": 0.8, "min": 0.0, "max": 1.0, "step": 0.01},
    "seed":         {"type": "seed", "default": 1},
}


def _rays(theta, count, contrast, seed):
    """Length factor per angle: `count` random levels around the circle, blended
    smoothly from one wedge to the next, between 1 - contrast and 1."""
    rng = np.random.default_rng(seed)
    levels = rng.random(count).astype(np.float32)
    t = (theta / np.float32(2 * np.pi) + np.float32(rng.random())) % 1 * count
    i = np.floor(t).astype(np.int64)
    f = t - i
    f = f * f * (3 - 2 * f)
    a = levels[i % count] * (1 - f) + levels[(i + 1) % count] * f
    return (1 - contrast) + contrast * a


def run(direction, strength, profile, radius, center_x, center_y, rays, ray_contrast, seed, ctx):
    w, h = ctx.width, ctx.height
    r_px = np.float32(radius * max(w, h))
    dx = (np.arange(w, dtype=np.float32) + 0.5 - np.float32(center_x * w))[None, :]
    dy = (np.arange(h, dtype=np.float32) + 0.5 - np.float32(center_y * h))[:, None]
    d = np.hypot(dx, dy)
    inv = np.divide(1, d, out=np.zeros_like(d), where=d > 0)
    ux, uy = dx * inv, dy * inv  # unit vector out of the centre (0 at the centre itself)

    if profile in ("grow", "fade"):
        x = d / r_px
        knee = x / np.sqrt(np.sqrt(1 + np.square(np.square(x))))
        length = np.float32(strength) * r_px * (knee if profile == "grow" else 1 - knee)
    else:
        length = np.where(d < r_px, np.float32(strength) * r_px, np.float32(0))
    if rays > 0:
        length = length * _rays(np.arctan2(-dy, dx), rays, np.float32(ray_contrast), seed)

    # Turn counter-clockwise on screen (y points down) by Direction.
    a = np.radians(direction)
    c, s = np.float32(np.cos(a)), np.float32(np.sin(a))
    out = np.empty((h, w, 2), np.float32)
    out[..., 0] = (ux * c + uy * s) * length
    out[..., 1] = (uy * c - ux * s) * length
    return out
