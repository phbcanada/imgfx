from pathlib import Path

import numpy as np
import OpenImageIO as oiio
import pytest


def write_image(path: Path, data: np.ndarray, fmt=oiio.UINT8, unassociated: bool = True) -> Path:
    """Write `data` as-is (no alpha conversion) for use as a test fixture."""
    if data.ndim == 2:
        data = data[..., np.newaxis]
    h, w, c = data.shape
    spec = oiio.ImageSpec(w, h, c, fmt)
    if unassociated:
        spec.attribute("oiio:UnassociatedAlpha", 1)
    out = oiio.ImageOutput.create(str(path))
    assert out is not None, oiio.geterror()
    assert out.open(str(path), spec), out.geterror()
    assert out.write_image(data), out.geterror()
    out.close()
    return path


@pytest.fixture
def write_img():
    return write_image
