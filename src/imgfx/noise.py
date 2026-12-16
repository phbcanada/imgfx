"""Gradient (Perlin) noise shared by generators (Noise, Domain Warp).

Lattice corners are hashed from their integer coordinates and a salt, so the same
coordinates give the same noise at any resolution: callers pass positions in a
resolution-independent unit (full-resolution pixels, or fractions of the canvas).
"""

import numpy as np

# Standard deviation of one octave of `perlin` (measured); folded (2|n|) noise has
# mean FOLDED_MEAN and standard deviation FOLDED_STD.
STD = 0.217
FOLDED_MEAN = 0.355
FOLDED_STD = 0.25


def lattice_hash(ix: np.ndarray, iy: np.ndarray, salt: int) -> np.ndarray:
    """uint32 hash of integer lattice coordinates (wrapping arithmetic)."""
    h = ix.astype(np.uint32) * np.uint32(0x8DA6B343) ^ iy.astype(np.uint32) * np.uint32(0xD8163841) ^ np.uint32(salt)
    h ^= h >> np.uint32(16)
    h *= np.uint32(0x7FEB352D)
    h ^= h >> np.uint32(15)
    h *= np.uint32(0x846CA68B)
    h ^= h >> np.uint32(16)
    return h


def perlin(px: np.ndarray, py: np.ndarray, salt: int) -> np.ndarray:
    """2-D gradient noise at lattice coordinates; px and py broadcast against each
    other (e.g. a row vector and a column vector, or two full grids)."""
    x0, y0 = np.floor(px), np.floor(py)
    fx, fy = (px - x0).astype(np.float32), (py - y0).astype(np.float32)
    x0, y0 = x0.astype(np.int64), y0.astype(np.int64)

    def corner(dx, dy):
        ang = lattice_hash(x0 + dx, y0 + dy, salt).astype(np.float32) * np.float32(2 * np.pi / 2**32)
        return np.cos(ang) * (fx - dx) + np.sin(ang) * (fy - dy)

    ux = fx * fx * fx * (fx * (fx * 6 - 15) + 10)  # quintic fade
    uy = fy * fy * fy * (fy * (fy * 6 - 15) + 10)
    top = corner(0, 0) + ux * (corner(1, 0) - corner(0, 0))
    bottom = corner(0, 1) + ux * (corner(1, 1) - corner(0, 1))
    return top + uy * (bottom - top)


def octave_salt(seed: int, octave: int, channel: int = 0) -> int:
    """Salt for one octave (and channel) of a seeded fractal sum."""
    return (seed * 0x9E3779B1 + octave * 0x632BE5AB + channel * 0x85EBCA77) & 0xFFFFFFFF


def fbm_canvas(width: int, height: int, cell: float, octaves: int, roughness: float, seed: int,
               channel: int = 0, max_points: int = 1024) -> np.ndarray:
    """Smooth fractal noise over a width × height canvas, normalised to standard
    deviation about 1 (H×W float32).

    `cell` is the coarsest noise cell as a fraction of the canvas's long side; each
    further octave halves it and is weighted by `roughness`. The noise is evaluated on a
    grid whose points lie at fixed fractions of the long side (about 8 per finest cell,
    at most `max_points` along the long side) and interpolated to the pixels, so proxy
    and full render sample the same function at the same points. Octaves finer than
    2 grid points are left out but still count towards the normalisation."""
    grid, step = _fbm_grid(width, height, cell, octaves, roughness, seed, channel, max_points)
    if grid is None:
        return np.zeros((height, width), np.float32)
    return _resample(grid, step, width, height)


def curl_canvas(width: int, height: int, cell: float, octaves: int, roughness: float, seed: int,
                channel: int = 0, max_points: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Divergence-free swirls over the canvas: the gradient of `fbm_canvas`'s noise
    turned by 90° (flowing counter-clockwise on screen around its peaks), as two H×W
    float32 arrays (x right, y down), scaled to an average speed of 1 over the canvas.

    The gradient is taken on the noise's fixed grid and then interpolated, so proxy and
    full render match (differentiating the interpolated pixels amplifies its error)."""
    grid, step = _fbm_grid(width, height, cell, octaves, roughness, seed, channel, max_points)
    if grid is None:
        return np.zeros((height, width), np.float32), np.zeros((height, width), np.float32)
    gy, gx = np.gradient(grid)
    cx = _resample(np.ascontiguousarray(gy, np.float32), step, width, height)
    cy = _resample(np.ascontiguousarray(-gx, np.float32), step, width, height)
    speed = float(np.mean(np.hypot(cx, cy)))
    if speed <= 0:
        return np.zeros_like(cx), np.zeros_like(cy)
    return cx / np.float32(speed), cy / np.float32(speed)


def _fbm_grid(width, height, cell, octaves, roughness, seed, channel, max_points):
    """The fractal noise on its grid of fixed fractions of the long side, and the grid
    step (as a fraction of the long side); (None, None) when no octave is used."""
    long_px = max(width, height)
    finest = 1 / max_points
    weights = [roughness ** o for o in range(octaves)]
    used = [o for o in range(octaves) if weights[o] > 0 and cell / 2**o >= 2 * finest]
    if not used:
        return None, None
    step = max(cell / 2**used[-1] / 8, finest)
    gw = int(np.ceil(width / long_px / step)) + 3
    gh = int(np.ceil(height / long_px / step)) + 3
    u = ((np.arange(gw, dtype=np.float64) - 1) * step)[None, :]
    v = ((np.arange(gh, dtype=np.float64) - 1) * step)[:, None]
    grid = np.zeros((gh, gw), np.float32)
    for o in used:
        c = cell / 2**o
        grid += np.float32(weights[o]) * perlin(u / c, v / c, octave_salt(seed, o, channel))
    grid /= np.float32(STD * float(np.sqrt(sum(w * w for w in weights))))
    return grid, step


def _resample(grid: np.ndarray, step: float, width: int, height: int) -> np.ndarray:
    """A grid from `_fbm_grid` interpolated to the canvas's pixels."""
    import cv2

    long_px = max(width, height)
    px = 1 / (long_px * step)  # grid points per pixel
    if px > 1:  # a small canvas: soften the grid over about a pixel
        grid = cv2.GaussianBlur(grid, (0, 0), 0.5 * px, borderType=cv2.BORDER_REPLICATE)
    gx = ((np.arange(width, dtype=np.float64) + 0.5) / long_px / step + 1).astype(np.float32)
    gy = ((np.arange(height, dtype=np.float64) + 0.5) / long_px / step + 1).astype(np.float32)
    out = np.empty((height, width), np.float32)
    for r0 in range(0, height, 512):  # in bands, to bound the coordinate maps' memory
        r1 = min(height, r0 + 512)
        mx = np.ascontiguousarray(np.broadcast_to(gx, (r1 - r0, width)))
        my = np.ascontiguousarray(np.broadcast_to(gy[r0:r1, None], (r1 - r0, width)))
        out[r0:r1] = cv2.remap(grid, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out
