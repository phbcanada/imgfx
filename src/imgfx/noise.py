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
