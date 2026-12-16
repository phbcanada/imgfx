"""Sampling a stage array at arbitrary positions, for distortions.

`sample` looks up an image or field at float pixel coordinates (pixel centres at
whole numbers, x right, y down) with bilinear interpolation. It uses OpenCV's
`remap`, which is many times faster than `scipy.ndimage.map_coordinates` and gives
the same result (2000 × 2000 rgba in under 10 ms).
"""

from __future__ import annotations

import cv2
import numpy as np

EDGES = ("clamp", "mirror", "wrap")
_BORDERS = {"clamp": cv2.BORDER_REPLICATE, "mirror": cv2.BORDER_REFLECT_101, "wrap": cv2.BORDER_WRAP}
_MAX_CHANNELS = 4  # remap handles at most this many channels at once


def sample(arr: np.ndarray, x: np.ndarray, y: np.ndarray, edges: str = "clamp",
           nearest: bool = False) -> np.ndarray:
    """`arr` (H×W or H×W×C float) looked up at positions (x, y), each an h×w array.
    Returns an h×w(×C) float32 array. `edges` says what lies beyond the array: the
    nearest edge pixel ("clamp"), a mirror image ("mirror") or the opposite side ("wrap").
    `nearest` takes the nearest pixel instead of interpolating (see `sample_labels`)."""
    if edges not in _BORDERS:
        raise ValueError(f"edges must be one of {list(EDGES)}, got {edges!r}")
    src = np.ascontiguousarray(arr, dtype=np.float32)
    mx = np.ascontiguousarray(x, dtype=np.float32)
    my = np.ascontiguousarray(y, dtype=np.float32)

    def remap(a):
        how = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
        out = cv2.remap(a, mx, my, how, borderMode=_BORDERS[edges])
        return out.reshape(*mx.shape, *a.shape[2:])  # remap drops a trailing axis of 1

    if src.ndim == 2 or src.shape[2] <= _MAX_CHANNELS:
        return remap(src)
    parts = [remap(np.ascontiguousarray(src[..., c:c + _MAX_CHANNELS]))
             for c in range(0, src.shape[2], _MAX_CHANNELS)]
    return np.concatenate(parts, axis=2)


def grid(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates (x, y) of an height × width array, as float32 arrays."""
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    return xs, ys


_FLAT_ROW = 4096  # remap's maps are at most 32767 wide, so flat lookups are folded into rows


def _sample_flat(arr: np.ndarray, x: np.ndarray, y: np.ndarray, edges: str, nearest: bool = False) -> np.ndarray:
    """`sample` at 1-D positions (any length): returns n(×C)."""
    n = x.size
    rows = max(1, -(-n // _FLAT_ROW))
    pad = rows * _FLAT_ROW - n
    fx = np.pad(x.astype(np.float32, copy=False), (0, pad)).reshape(rows, _FLAT_ROW)
    fy = np.pad(y.astype(np.float32, copy=False), (0, pad)).reshape(rows, _FLAT_ROW)
    out = sample(arr, fx, fy, edges, nearest)
    return out.reshape(rows * _FLAT_ROW, *out.shape[2:])[:n]


def sample_labels(labels: np.ndarray, x: np.ndarray, y: np.ndarray, edges: str = "clamp") -> np.ndarray:
    """A labels array (H×W int) looked up at positions (x, y) of any shape: the
    nearest pixel's id, never a blend of ids. Returns int32 of x's shape. Ids pass
    through float32, exact up to 2²⁴."""
    shape = np.shape(x)
    src = np.asarray(labels, np.float32)
    out = _sample_flat(src, np.ravel(x), np.ravel(y), edges, nearest=True)
    return np.rint(out).astype(np.int32).reshape(shape)


_LEVEL_SCALE = 2 ** -0.5  # a footprint f reads levels with pixels f / √2 wide (see Pyramid)


class Pyramid:
    """An array and successively halved copies of it (each pixel the mean of 2 × 2),
    for lookups that shrink the source a lot: `sample` blends the two levels whose
    pixel size brackets each position's footprint, so a lookup minifying 16 ×
    averages instead of picking one pixel in 256 (no shimmering). Levels are built as
    they are first needed.

    The footprint is the size, in pixels of the original array, that one output pixel
    covers. A footprint f reads levels with pixels about f / √2 wide: the bilinear
    lookup in a level spreads it a little further, and against supersampled
    references (photos and a zone plate on ray-cast shapes) this is both the
    closest and free of moiré, where Gaussian levels (`cv2.pyrDown`) at f were
    clearly blurrier. Footprints up to √2 read the original array only, exactly as
    `sample`."""

    def __init__(self, arr: np.ndarray, edges: str = "clamp"):
        if edges not in _BORDERS:
            raise ValueError(f"edges must be one of {list(EDGES)}, got {edges!r}")
        self.edges = edges
        self.levels = [np.ascontiguousarray(arr, dtype=np.float32)]

    def level(self, k: int) -> np.ndarray:
        while len(self.levels) <= k:
            prev = self.levels[-1]
            if min(prev.shape[:2]) < 2:
                return self.levels[-1]
            h, w = prev.shape[:2]
            size = ((w + 1) // 2, (h + 1) // 2)
            if prev.ndim == 3 and prev.shape[2] > _MAX_CHANNELS:
                parts = [cv2.resize(np.ascontiguousarray(prev[..., c:c + _MAX_CHANNELS]), size,
                                    interpolation=cv2.INTER_AREA) for c in range(0, prev.shape[2], _MAX_CHANNELS)]
                parts = [p if p.ndim == 3 else p[..., None] for p in parts]
                down = np.concatenate(parts, axis=2)
            else:
                down = cv2.resize(prev, size, interpolation=cv2.INTER_AREA)
                if prev.ndim == 3 and down.ndim == 2:
                    down = down[..., None]
            self.levels.append(down)
        return self.levels[k]

    def _at(self, k: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        lev = self.level(k)
        h0, w0 = self.levels[0].shape[:2]
        fx, fy = lev.shape[1] / w0, lev.shape[0] / h0
        return _sample_flat(lev, (x + 0.5) * fx - 0.5, (y + 0.5) * fy - 0.5, self.edges)

    def sample(self, x: np.ndarray, y: np.ndarray, footprint: np.ndarray | float) -> np.ndarray:
        """The array at positions (x, y) (any shape, as `sample`), each averaged over
        about `footprint` pixels. Returns x.shape(×C) float32."""
        shape = np.shape(x)
        x = np.ravel(x).astype(np.float32, copy=False)
        y = np.ravel(y).astype(np.float32, copy=False)
        fp = np.broadcast_to(np.asarray(footprint, np.float32), shape).ravel()
        lev = np.log2(np.maximum(fp * np.float32(_LEVEL_SCALE), 1.0))
        lo = np.floor(lev).astype(np.int32)
        frac = (lev - lo).astype(np.float32)
        base = self.levels[0]
        out = np.empty((x.size, *base.shape[2:]), np.float32)
        for k in np.unique(lo):
            sel = np.flatnonzero(lo == k)
            a = self._at(int(k), x[sel], y[sel])
            f = frac[sel]
            blend = f > 1e-4
            if blend.any():
                b = self._at(int(k) + 1, x[sel[blend]], y[sel[blend]])
                fb = f[blend].reshape(-1, *([1] * (a.ndim - 1)))
                a[blend] = a[blend] * (1 - fb) + b * fb
            out[sel] = a
        return out.reshape(*shape, *base.shape[2:])

    def sample_aniso(self, x: np.ndarray, y: np.ndarray, du: np.ndarray, dv: np.ndarray,
                     max_aniso: int = 8) -> np.ndarray:
        """The array at positions (x, y) (1-D, n), each averaged over the
        parallelogram an output pixel covers: `du` and `dv` (n×2) are how far the
        position moves, in pixels of the original array, one output pixel right and
        one down. Where the footprint is stretched (a surface seen at a slant), up to
        `max_aniso` lookups are spread along its long axis, each filtered only to the
        width of its short axis, so detail across the stretch stays sharp (as GPUs'
        anisotropic filtering). An unstretched footprint is one `sample` lookup."""
        x = np.ravel(x).astype(np.float32, copy=False)
        y = np.ravel(y).astype(np.float32, copy=False)
        a, c = du[:, 0].astype(np.float32), du[:, 1].astype(np.float32)
        b, d = dv[:, 0].astype(np.float32), dv[:, 1].astype(np.float32)
        # Singular values of the Jacobian [[a, b], [c, d]] and the long axis's direction
        # (the leading eigenvector of J Jᵀ).
        p, q, r = a * a + b * b, c * c + d * d, a * c + b * d
        half = (p + q) / 2
        root = np.sqrt(np.maximum(((p - q) / 2) ** 2 + r * r, 0))
        s1 = np.sqrt(half + root)
        s2 = np.sqrt(np.maximum(half - root, 0))
        ang = 0.5 * np.arctan2(2 * r, p - q)
        n = np.clip(np.ceil(s1 / np.maximum(s2, 1e-6) - 1e-3), 1, max_aniso).astype(np.int32)
        fp = np.maximum(s2, s1 / n)  # each lookup's own footprint
        ex, ey = np.cos(ang) * s1, np.sin(ang) * s1
        base = self.levels[0]
        out = np.zeros((x.size, *base.shape[2:]), np.float32)
        for k in np.unique(n):
            sel = np.flatnonzero(n == k)
            xs, ys, f = x[sel], y[sel], fp[sel]
            acc = 0
            for i in range(k):
                t = (i + 0.5) / k - 0.5
                acc = acc + self.sample(xs + t * ex[sel], ys + t * ey[sel], f)
            out[sel] = acc / k
        return out


def sample_filtered(arr: np.ndarray, x: np.ndarray, y: np.ndarray, footprint, edges: str = "clamp") -> np.ndarray:
    """`sample`, averaged over each position's footprint (see `Pyramid`). For repeated
    lookups in the same array, keep a `Pyramid` instead."""
    return Pyramid(arr, edges).sample(x, y, footprint)


# --- carrying fields through a warp -------------------------------------------------

# What a distortion does to the vectors of a vector field it moves (its Vectors setting).
VECTORS = ("as they are", "scaled", "turned", "turned and scaled")
_TINY_DET = 1e-4  # local area changes are capped at 1 / this, so singular points stay finite


def edge_sign(t: np.ndarray, n: int, edges: str) -> np.ndarray:
    """−1 where a lookup at position t (pixel coordinates) in an array n pixels long
    reads a mirror image (`edges` "mirror", beyond the array), else 1."""
    if edges != "mirror" or n < 2:
        return np.ones(np.shape(t), np.float32)
    m = np.mod(t, 2 * (n - 1))
    return np.where(m > n - 1, np.float32(-1), np.float32(1))


def jacobian(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How lookup positions (x, y) (h×w each) move per output pixel right (du) and
    down (dv), each h×w×2, by one-sided differences: at each pixel the smaller of the
    two, so a seam where positions jump (wrapping round a circle) doesn't count."""
    def diff(a, axis):
        if a.shape[axis] < 2:
            return np.zeros(a.shape, np.float32)
        d = np.diff(a.astype(np.float32, copy=False), axis=axis)
        first = np.take(d, [0], axis=axis)
        last = np.take(d, [-1], axis=axis)
        fwd = np.concatenate([d, last], axis=axis)
        bwd = np.concatenate([first, d], axis=axis)
        return np.where(np.abs(fwd) <= np.abs(bwd), fwd, bwd)
    du = np.stack([diff(x, 1), diff(y, 1)], axis=-1)
    dv = np.stack([diff(x, 0), diff(y, 0)], axis=-1)
    return du, dv


def carry_vectors(vals: np.ndarray, du: np.ndarray, dv: np.ndarray, how: str,
                  x: np.ndarray | None = None, y: np.ndarray | None = None,
                  size: tuple[int, int] | None = None, edges: str = "clamp") -> np.ndarray:
    """Vectors `vals` (…×2, in pixels of the source, x right, y down) looked up through
    a warp, made into vectors of the output as `how` (one of VECTORS) says.

    `du` and `dv` (…×2) are how far the lookup position moves in the source per output
    pixel right and down: the Jacobian J of the output → source map. The warp itself
    (source → output) has the Jacobian M = J⁻¹ at each pixel, and:
      "as they are"        leaves the vectors alone;
      "scaled"             scales them by M's change of size, √|det M| (a warp that
                           enlarges 2× doubles them; no turn);
      "turned"             turns them by M's rotation (its closest rotation, or
                           reflection where the warp mirrors), keeping their length;
      "turned and scaled"  applies M itself (shear included), so the field is carried
                           exactly as the warp moves the image.
    When x, y (the lookup positions), `size` (the source's width and height) and
    `edges` are given, lookups that read a mirror image beyond the source count as
    mirrored too."""
    if how == "as they are":
        return vals
    if how not in VECTORS:
        raise ValueError(f"vectors must be one of {list(VECTORS)}, got {how!r}")
    a, c = du[..., 0].astype(np.float32), du[..., 1].astype(np.float32)
    b, d = dv[..., 0].astype(np.float32), dv[..., 1].astype(np.float32)
    if x is not None and edges == "mirror":
        sx = np.reshape(edge_sign(x, size[0], edges), a.shape)
        sy = np.reshape(edge_sign(y, size[1], edges), a.shape)
        a, b, c, d = a * sx, b * sx, c * sy, d * sy
    det = a * d - b * c
    det = np.where(det < 0, np.minimum(det, -_TINY_DET), np.maximum(det, _TINY_DET)).astype(np.float32)
    vx, vy = vals[..., 0], vals[..., 1]
    if how == "scaled":
        k = 1 / np.sqrt(np.abs(det))
        return np.stack([vx * k, vy * k], axis=-1).astype(np.float32)
    m00, m01, m10, m11 = d / det, -b / det, -c / det, a / det
    if how == "turned":
        flip = det < 0  # the warp mirrors here: the closest orthogonal map is a reflection
        ang = np.where(flip, np.arctan2(m10 + m01, m00 - m11), np.arctan2(m10 - m01, m00 + m11))
        cs, sn = np.cos(ang), np.sin(ang)
        m00, m01, m10, m11 = cs, np.where(flip, sn, -sn), sn, np.where(flip, -cs, cs)
    return np.stack([m00 * vx + m01 * vy, m10 * vx + m11 * vy], axis=-1).astype(np.float32)


def sample_any(arr: np.ndarray, x: np.ndarray, y: np.ndarray, edges: str = "clamp",
               vectors: str = "as they are") -> np.ndarray:
    """`sample` for any stage array: labels take the nearest pixel (`sample_labels`),
    and a vector field's vectors are carried through the warp as `vectors` says
    (`carry_vectors`, with the Jacobian of the positions measured by `jacobian`)."""
    if np.issubdtype(arr.dtype, np.integer):
        return sample_labels(arr, x, y, edges)
    out = sample(arr, x, y, edges)
    if arr.ndim == 3 and arr.shape[2] == 2 and vectors != "as they are":
        du, dv = jacobian(x, y)
        out = carry_vectors(out, du, dv, vectors, x, y, (arr.shape[1], arr.shape[0]), edges)
    return out
