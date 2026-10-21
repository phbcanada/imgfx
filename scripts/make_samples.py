"""Generate the small test images in samples/.

Run with: .venv/bin/python scripts/make_samples.py
"""

from pathlib import Path

import numpy as np
import OpenImageIO as oiio

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


def write(name: str, data: np.ndarray, fmt=oiio.UINT8, unassociated: bool = False) -> None:
    h, w, c = data.shape
    spec = oiio.ImageSpec(w, h, c, fmt)
    if unassociated:
        spec.attribute("oiio:UnassociatedAlpha", 1)
    path = SAMPLES / name
    out = oiio.ImageOutput.create(str(path))
    out.open(str(path), spec)
    out.write_image(data)
    out.close()
    print(f"wrote {path.relative_to(SAMPLES.parent)}")


def gradient_srgb() -> np.ndarray:
    """Gray ramp, hue sweep, and 1-px stripes (which should average to sRGB ~188, not 128)."""
    w, band = 768, 96
    x = np.linspace(0, 1, w, dtype=np.float32)
    gray = np.repeat(x[None, :, None], 3, axis=2)
    hue = x * 6
    rgb = np.clip(np.stack([np.abs(hue - 3) - 1, 2 - np.abs(hue - 2), 2 - np.abs(hue - 4)], -1), 0, 1)
    stripes = np.zeros((band, w, 3), np.float32)
    stripes[:, ::2] = 1
    img = np.concatenate([np.repeat(gray, band, 0), np.repeat(rgb[None], band, 0), stripes])
    return (img * 255 + 0.5).astype(np.uint8)


def soft_alpha() -> np.ndarray:
    """Orange disc with a soft radial alpha edge, unassociated 8-bit."""
    n = 512
    y, x = np.mgrid[0:n, 0:n] / (n - 1) * 2 - 1
    alpha = np.clip((0.8 - np.hypot(x, y)) / 0.3, 0, 1)
    img = np.zeros((n, n, 4), np.float32)
    img[..., :3] = (1.0, 0.55, 0.1)
    img[..., 3] = alpha
    return (img * 255 + 0.5).astype(np.uint8)


def linear_hdr() -> np.ndarray:
    """Linear ramp from 0 to 4 (values above 1 are kept), half-float EXR."""
    x = np.linspace(0, 4, 512, dtype=np.float32)
    img = np.repeat(np.repeat(x[None, :, None], 3, axis=2), 128, axis=0)
    img[64:, :, 1:] *= 0.5
    return img


if __name__ == "__main__":
    SAMPLES.mkdir(exist_ok=True)
    write("gradient_srgb.png", gradient_srgb())
    write("soft_alpha.png", soft_alpha(), unassociated=True)
    write("linear_hdr.exr", linear_hdr(), fmt=oiio.HALF)
