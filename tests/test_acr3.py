import numpy as np
import pytest

from imgfx.color import PROPHOTO_TO_WORKING, WORKING_TO_PROPHOTO
from imgfx.acr3 import ACR3_TABLE, DEFAULT_BLACK, acr3, exposure_ramp, exposure_tone, rgb_tone


def test_table_is_the_dng_sdk_curve():
    assert len(ACR3_TABLE) == 1025
    assert ACR3_TABLE[0] == 0 and ACR3_TABLE[-1] == 1
    assert np.all(np.diff(ACR3_TABLE) >= 0)
    np.testing.assert_allclose(ACR3_TABLE[:4], [0.0, 0.00078, 0.00160, 0.00242])


def test_acr3_interpolates_and_clamps():
    n = len(ACR3_TABLE) - 1
    x = np.array([-1.0, 0.0, 1 / n, 1.5 / n, 1.0, 2.0], np.float32)
    np.testing.assert_allclose(acr3(x), [0, 0, ACR3_TABLE[1], (ACR3_TABLE[1] + ACR3_TABLE[2]) / 2, 1, 1], atol=1e-6)


def test_exposure_ramp_clips_black_with_a_smooth_toe():
    x = np.linspace(0, 1, 100001, dtype=np.float32)
    y = exposure_ramp(x)
    assert y[x <= DEFAULT_BLACK / 2].max() == 0
    assert y[-1] == 1.0
    assert np.all(np.diff(y) >= 0)
    # Continuous through the toe: no step where the quadratic meets the line.
    assert np.abs(np.diff(y)).max() < 1e-4
    # Positive exposure moves white down: 1 stop maps 0.5 to (almost) 1.
    assert exposure_ramp(np.float32(0.5), exposure=1.0) == pytest.approx(1.0, abs=0.02)


def test_exposure_tone_darkens_but_keeps_white():
    x = np.array([0.1, 0.25, 1.0], np.float32)
    y = exposure_tone(x, -1.0)
    assert y[0] == pytest.approx(0.05) and y[1] == pytest.approx(0.125) and y[2] == pytest.approx(1.0)
    np.testing.assert_array_equal(exposure_tone(x, 0.5), x)


def test_rgb_tone_curves_max_and_min_and_interpolates_the_middle():
    # RGBTone works in ProPhoto: give it a known ProPhoto colour via the working space.
    prophoto = np.array([[0.2, 0.5, 0.3], [0.4, 0.4, 0.4]], np.float32)
    rgb = prophoto @ PROPHOTO_TO_WORKING.T
    rgb_tone(rgb, lambda v: v ** 0.5)
    out = rgb @ WORKING_TO_PROPHOTO.T
    np.testing.assert_allclose(out[0, 1], 0.5 ** 0.5, rtol=1e-5)  # max
    np.testing.assert_allclose(out[0, 0], 0.2 ** 0.5, rtol=1e-5)  # min
    expected_mid = 0.2 ** 0.5 + (0.5 ** 0.5 - 0.2 ** 0.5) * (0.3 - 0.2) / (0.5 - 0.2)
    np.testing.assert_allclose(out[0, 2], expected_mid, rtol=1e-5)
    np.testing.assert_allclose(rgb[1], 0.4 ** 0.5, rtol=1e-5)  # grey stays grey
