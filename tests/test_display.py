import numpy as np

from imgfx.gui.display import histogram


def test_histogram_counts_each_channel():
    rgba = np.zeros((2, 3, 4), np.uint8)
    rgba[..., 3] = 255
    rgba[0, :, 0] = 255  # three red-clipped pixels
    rgba[1, 0] = (10, 20, 30, 255)
    h = histogram(rgba)
    assert h.shape == (3, 256) and h.sum(axis=1).tolist() == [6, 6, 6]
    assert h[0, 255] == 3 and h[0, 10] == 1 and h[1, 20] == 1 and h[2, 30] == 1


def test_histogram_ignores_fully_transparent_pixels():
    rgba = np.full((2, 2, 4), 128, np.uint8)
    rgba[0, 0, 3] = 0
    assert histogram(rgba).sum(axis=1).tolist() == [3, 3, 3]
