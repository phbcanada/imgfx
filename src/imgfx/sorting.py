"""Sorting pixels in runs along lines, shared by Pixel Sort and Flow Sort.

A caller describes its lines as three arrays in one sequence: `seq`, the row-major
pixel indices ordered line by line and along each line; `line`, each of those
pixels' line number; and `t`, its position along its line (pixels). `sort_runs`
cuts each line into runs where the mask is on and reorders the pixels of each run.
"""

import numpy as np

from imgfx.color import rgb_to_oklab
from imgfx.filters import unpremultiply

KEYS = ["lightness", "chroma", "hue", "red", "green", "blue"]


def sort_key(image: np.ndarray, key: str) -> np.ndarray:
    """The H×W value pixels are sorted by, measured on unpremultiplied colour."""
    rgb, _ = unpremultiply(image)
    if key in ("red", "green", "blue"):
        return rgb[..., ("red", "green", "blue").index(key)]
    lab = rgb_to_oklab(np.maximum(rgb, 0))
    if key == "lightness":
        return lab[..., 0]
    if key == "chroma":
        return np.hypot(lab[..., 1], lab[..., 2])
    return np.arctan2(lab[..., 2], lab[..., 1]) % np.float32(2 * np.pi)


def sort_runs(image: np.ndarray, mask: np.ndarray, seq: np.ndarray, line: np.ndarray, t: np.ndarray,
              key: str, order: str, threshold: float, max_length: float, min_length: float,
              seed: int, fade: float = 0.0) -> np.ndarray:
    """Reorder the pixels of every run (consecutive pixels of one line where the mask
    is at least `threshold`) by `key`, rising along the line ("ascending") or falling.

    Runs longer than `max_length` (> 0) are cut into pieces of at most that length,
    each run's cuts shifted by a random amount drawn from `seed`; runs shorter than
    `min_length` are left alone. Pixels are moved whole, never resampled; with
    `fade` > 0, each run's sorted pixels are blended into the original ones over
    that distance from both of its ends, so streaks fade in and out instead of
    stopping on a pixel edge (a pixel at the very end is mostly the original)."""
    h, w = mask.shape
    on = (mask.ravel() >= threshold)[seq]
    # Runs: consecutive "on" pixels of one line, numbered from 1 (0 = not in a run).
    start = on.copy()
    start[1:] &= ~on[:-1] | (line[1:] != line[:-1])
    run_id = np.cumsum(start) * on
    if not on.any():
        return np.array(image, np.float32)
    first = np.flatnonzero(start)  # sequence position of each run's first pixel
    t0 = np.zeros(len(first) + 1, np.float32)
    t0[1:] = t[first]
    along = t - t0[run_id]  # distance from the start of the run
    if max_length > 0:
        shift = np.zeros(len(first) + 1, np.float32)
        shift[1:] = np.random.default_rng(seed).random(len(first)) * max_length
        piece = np.floor((along + shift[run_id]) / max(max_length, 1.0)).astype(np.int64)
        start = on.copy()
        start[1:] &= (run_id[1:] != run_id[:-1]) | (piece[1:] != piece[:-1])
        run_id = np.cumsum(start) * on
        first = np.flatnonzero(start)
        t0 = np.zeros(len(first) + 1, np.float32)
        t0[1:] = t[first]
    if min_length > 0:
        extent = np.zeros(len(first) + 1, np.float32)
        np.maximum.at(extent, run_id, t - t0[run_id])
        run_id = np.where(extent[run_id] + 1 >= min_length, run_id, 0)

    positions = np.flatnonzero(run_id)  # in sequence order: run by run, along each run
    values = sort_key(image, key).ravel()[seq[positions]]
    if order == "descending":
        values = -values
    # Sort by run, then value: rank the values once (ties keep sequence order), then
    # one integer sort, which is about twice as fast as a lexsort.
    rank = np.empty(len(values), np.int64)
    rank[np.argsort(values, kind="stable")] = np.arange(len(values))
    by_key = positions[np.argsort(run_id[positions].astype(np.int64) * len(values) + rank, kind="stable")]
    out = np.array(image, np.float32)
    flat_in = image.reshape(h * w, -1)
    flat_out = out.reshape(h * w, -1)
    moved = flat_in[seq[by_key]]
    if fade > 0:
        a = t[positions] - t0[run_id[positions]]  # from the run's start
        end = np.zeros(len(first) + 1, np.float32)
        np.maximum.at(end, run_id[positions], a)
        d = np.minimum(a, end[run_id[positions]] - a) + 0.5  # from the nearer end, pixel centres
        weight = np.clip(d / np.float32(fade), 0, 1)[:, None]
        kept = flat_in[seq[positions]]
        moved = kept + (moved - kept) * weight
    flat_out[seq[positions]] = moved
    return out
