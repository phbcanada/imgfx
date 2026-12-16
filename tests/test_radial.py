"""Radial Field, Advect and Polar Remap."""

import numpy as np
import pytest

from imgfx import algorithms, warp
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def algs():
    found = {}
    for name in ("radial_field", "advect", "polar", "displace"):
        a = algorithms.load_file(algorithms.default_algorithms_dir() / f"{name}.py")
        assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
        found[name] = a
    return found


def run(alg, inputs, scale=1.0, **values):
    return evaluate(alg, inputs, values, scale)


def gen(alg, width, height, at=1.0, **values):
    return evaluate(alg, [], values, at, canvas=(width, height))


def smooth_image(h, w, seed=0):
    """Smooth rgb with structure in every direction, coarse enough to survive resampling."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    rng = np.random.default_rng(seed)
    chans = [0.5 + 0.4 * np.sin(x / rng.uniform(6, 12) + y / rng.uniform(6, 12) + c) for c in range(3)]
    return np.stack(chans, -1).astype(np.float32)


# Radial Field

def test_burst_points_out_and_vortex_turns_counter_clockwise(algs):
    out = gen(algs["radial_field"], 101, 101, profile="constant", strength=10 / 50.5)  # R = 50.5 px
    assert out.shape == (101, 101, 2) and out.dtype == np.float32
    np.testing.assert_allclose(out[50, 90], [10, 0], atol=0.2)   # right of centre: points right
    np.testing.assert_allclose(out[10, 50], [0, -10], atol=0.2)  # above: points up
    ccw = gen(algs["radial_field"], 101, 101, profile="constant", strength=10 / 50.5, direction=90.0)
    np.testing.assert_allclose(ccw[50, 90], [0, -10], atol=0.2)  # right of centre: moves up
    np.testing.assert_allclose(ccw[10, 50], [-10, 0], atol=0.2)  # above: moves left
    inward = gen(algs["radial_field"], 101, 101, profile="constant", strength=10 / 50.5, direction=180.0)
    np.testing.assert_allclose(inward, -out, atol=1e-4)


def test_profiles(algs):
    grow = gen(algs["radial_field"], 200, 200, strength=0.8, radius=0.25)  # R = 50 px, so 40 px at full strength
    assert np.hypot(*grow[100, 105]) == pytest.approx(40 * 5.5 / 50, rel=0.01)  # linear near the centre
    assert np.hypot(*grow[100, 120]) == pytest.approx(40 * 20.5 / 50, rel=0.01)  # still linear at 0.4 R
    assert np.hypot(*grow[100, 150]) == pytest.approx(40 * 0.84, rel=0.01)  # rounding off at R
    assert 39.5 < np.hypot(*grow[0, 0]) < 40  # easing towards Strength × R far out
    const = gen(algs["radial_field"], 200, 200, profile="constant", strength=0.8, radius=0.25)
    assert np.hypot(*const[100, 140]) == pytest.approx(40, rel=1e-4)
    assert np.abs(const[100, 160]).max() == 0
    fade = gen(algs["radial_field"], 200, 200, profile="fade", strength=0.8, radius=0.25)
    assert np.hypot(*fade[100, 101]) == pytest.approx(40 * (1 - np.hypot(1.5, 0.5) / 50), rel=0.01)
    assert np.hypot(*fade[100, 120]) == pytest.approx(40 * (1 - 20.5 / 50), rel=0.01)  # linear fall
    assert np.hypot(*fade[100, 150]) == pytest.approx(40 * (1 - 1.01 / (1 + 1.01 ** 4) ** 0.25), rel=0.01)
    assert 0 < np.hypot(*fade[0, 0]) < 40 * 0.01  # easing towards 0 beyond 2R


def test_rays_vary_length_by_angle_only(algs):
    out = gen(algs["radial_field"], 201, 201, profile="constant", strength=10 / 100.5, rays=12, ray_contrast=1.0)
    length = np.hypot(out[..., 0], out[..., 1])
    assert length.max() <= 10 + 1e-4 and length.min() < 3
    # Along one ray from the centre (the middle row of an odd-sized canvas) the length stays the same.
    assert np.ptp(length[100, 110:201]) < 1e-3
    other = gen(algs["radial_field"], 201, 201, profile="constant", strength=10 / 100.5, rays=12, ray_contrast=1.0, seed=2)
    assert not np.allclose(out, other)


def test_radial_field_matches_across_scales(algs):
    full = gen(algs["radial_field"], 400, 200, strength=0.3, direction=30.0, rays=8)
    half = gen(algs["radial_field"], 200, 100, at=0.5, strength=0.3, direction=30.0, rays=8)
    # Vectors are in pixels of their own array, so half-scale offsets are half as long.
    np.testing.assert_allclose(half[50, 160], full[101, 321] / 2, rtol=0.05, atol=0.3)


# Advect

def test_advect_one_step_through_a_uniform_field_is_displace(algs):
    img = smooth_image(40, 50)
    field = np.zeros((40, 50, 2), np.float32)
    field[..., 0], field[..., 1] = 3.5, -1.25
    np.testing.assert_allclose(run(algs["advect"], [img, field], steps=1),
                               run(algs["displace"], [img, field]), atol=1e-5)
    np.testing.assert_allclose(run(algs["advect"], [img, field], steps=20),
                               run(algs["displace"], [img, field]), atol=1e-4)


def test_advect_through_a_vortex_rotates(algs):
    # A rigid rotation by 90° over the whole canvas: grow with Strength π/2 radians.
    size = 101
    field = gen(algs["radial_field"], size, size, direction=90.0, profile="grow",
                strength=float(np.pi / 2), radius=4.0)  # large: linear over the canvas
    img = smooth_image(size, size)
    out = run(algs["advect"], [img, field], steps=64)
    # Content turns counter-clockwise on screen: the pixel above the centre now shows
    # what was to its right.
    expected = np.rot90(img, k=1)  # rot90 turns the array counter-clockwise as displayed
    inner = (slice(30, 71), slice(30, 71))
    np.testing.assert_allclose(out[inner], expected[inner], atol=0.03)
    # A single straight jump does not rotate.
    jump = run(algs["displace"], [img, field])
    assert np.abs(jump[inner] - expected[inner]).max() > 0.1


def test_advect_accepts_masks_and_keeps_alpha_with_colour(algs):
    field = gen(algs["radial_field"], 60, 60, strength=0.25, direction=90.0, profile="fade")
    mask = smooth_image(60, 60)[..., 0]
    assert run(algs["advect"], [mask, field]).shape == (60, 60)
    rgba = np.zeros((60, 60, 4), np.float32)
    rgba[20:40, 20:40] = [0.3, 0.2, 0.1, 0.5]  # premultiplied: colour never exceeds alpha
    out = run(algs["advect"], [rgba, field])
    assert (out[..., :3] <= out[..., 3:] + 1e-6).all()


# Polar Remap

def test_to_polar_then_from_polar_gives_back_the_image(algs):
    img = smooth_image(120, 120)
    strip = run(algs["polar"], [img], mode="to polar", radius=0.7071, rotate=20.0)
    back = run(algs["polar"], [strip], mode="from polar", radius=0.7071, rotate=20.0)
    y, x = np.mgrid[0:120, 0:120]
    inside = np.hypot(x + 0.5 - 60, y + 0.5 - 60) < 50
    inside &= np.hypot(x + 0.5 - 60, y + 0.5 - 60) > 5  # the centre is stretched over the top row
    assert np.abs(back - img)[inside].max() < 0.05


def test_to_polar_layout(algs):
    # An image that is 1 right of the centre and 0 elsewhere shows up at angle 0 and
    # 360°: the strip's left and right edges.
    img = np.zeros((100, 100), np.float32)
    img[45:55, 60:100] = 1
    strip = run(algs["polar"], [img], mode="to polar", radius=0.7071)
    assert strip[70, 0] > 0.9 and strip[70, -1] > 0.9 and strip[70, 50] == 0
    # A quarter of the way across is straight up.
    img2 = np.zeros((100, 100), np.float32)
    img2[0:40, 45:55] = 1
    assert run(algs["polar"], [img2], mode="to polar", radius=0.7071)[70, 25] > 0.9


def test_from_polar_makes_rays_from_columns_and_rings_from_rows(algs):
    cols = np.zeros((101, 101), np.float32)
    cols[:, ::10] = 1
    rays = run(algs["polar"], [cols], mode="from polar", radius=0.7071)
    y, x = np.mgrid[0:101, 0:101] + 0.5
    ring = np.abs(np.hypot(x - 50.5, y - 50.5) - 30) < 1
    # Along a circle the value changes; along a ray (the middle row) it doesn't, once
    # the ray is clear of the centre, where the strip's columns are squeezed together
    # and filtered to their mean.
    assert np.ptp(rays[ring]) > 0.5
    assert np.ptp(rays[50, 70:101]) < 1e-3
    assert abs(rays[50, 51] - 0.1) < 0.05  # one column in 10 is 1
    rows = np.zeros((101, 101), np.float32)
    rows[::10] = 1
    rings = run(algs["polar"], [rows], mode="from polar", radius=0.7071)
    # Rings are the same all round: a quarter turn changes nothing.
    np.testing.assert_allclose(rings, np.rot90(rings), atol=0.02)
    assert np.ptp(rings[50, 55:101]) >= 0.5
    # With 4 repeats the pattern repeats every quarter turn; with 1 it does not.
    quad = run(algs["polar"], [smooth_image(101, 101)[..., 0]], mode="from polar", repeats=4)
    np.testing.assert_allclose(quad, np.rot90(quad), atol=0.02)
    once = run(algs["polar"], [smooth_image(101, 101)[..., 0]], mode="from polar")
    assert np.abs(once - np.rot90(once)).max() > 0.2


def test_advect_stop_at_sources_fills_a_burst_with_the_centre(algs):
    # A constant burst tears the image open at its centre. Crossing the centre
    # gives rings of colour from around it; stopping fills the tear with the
    # centre itself, also when the burst spirals slightly.
    h = w = 120
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    coords = np.stack([x, y, np.zeros_like(x)], -1)  # each pixel's own position
    r = np.hypot(x - 59.5, y - 59.5)
    for direction in (0.0, 3.0):
        field = gen(algs["radial_field"], w, h, profile="constant", strength=0.25, radius=1.0,
                    direction=direction)  # 30 px everywhere
        inside = r < 25
        for sources, ok in (("cross", False), ("stop", True)):
            out = run(algs["advect"], [coords, field], steps=5, sources=sources)
            d = np.hypot(out[..., 0] - 59.5, out[..., 1] - 59.5)
            assert (d[inside].max() < 1.5) == ok, (direction, sources, d[inside].max())
            # Outside the tear the content is pushed out the same either way.
            assert np.allclose(out[r > 40][..., :2], run(algs["advect"], [coords, field],
                               steps=5)[r > 40][..., :2], atol=0.05)


def test_advect_transparent_cuts_the_tear_out(algs):
    h = w = 120
    r = np.hypot(*np.mgrid[0:h, 0:w] - np.float32(59.5))
    field = gen(algs["radial_field"], w, h, profile="constant", strength=0.25, radius=1.0)  # 30 px
    img = smooth_image(h, w)
    out = run(algs["advect"], [img, field], steps=5, sources="transparent")
    assert out.shape == (h, w, 4)
    alpha = out[..., 3]
    assert (alpha[r < 28] == 0).all() and (alpha[r > 32] == 1).all()
    edge = (r > 28) & (r < 32)
    assert ((alpha[edge] > 0) & (alpha[edge] < 1)).any()  # anti-aliased
    stop = run(algs["advect"], [img, field], steps=5, sources="stop")
    np.testing.assert_allclose(out[..., :3], stop * alpha[..., None], atol=1e-6)  # premultiplied
    # A mask is 0 in the tear, labels have no segment there, rgba keeps four channels.
    mask = run(algs["advect"], [np.ones((h, w), np.float32), field], steps=5, sources="transparent")
    assert mask.shape == (h, w) and (mask[r < 28] == 0).all() and (mask[r > 32] == 1).all()
    labels = run(algs["advect"], [np.ones((h, w), np.int32), field], steps=5, sources="transparent")
    assert labels.dtype == np.int32 and (labels[r < 28] == 0).all() and (labels[r > 32] == 1).all()
    rgba = np.concatenate([img, np.ones((h, w, 1), np.float32)], -1)
    assert run(algs["advect"], [rgba, field], steps=5, sources="transparent").shape == (h, w, 4)


def test_polar_remap_filters_what_it_shrinks(algs):
    # A 1 px checkerboard unrolled to polar is squeezed along the angle far from the
    # centre (the strip's width spans the whole circumference): filtered, it averages
    # to grey instead of picking stray black and white pixels.
    y, x = np.mgrid[0:200, 0:200]
    checks = ((x + y) % 2).astype(np.float32)
    strip = run(algs["polar"], [checks], mode="to polar", radius=0.7071)
    assert abs(strip[150:].mean() - 0.5) < 0.05
    assert strip[150:].std() < 0.12
    # Rolled back, thin columns of the strip stay continuous rays rather than
    # breaking into dots where they converge.
    cols = np.zeros((200, 200), np.float32)
    cols[:, ::8] = 1
    disc = run(algs["polar"], [cols], mode="from polar", radius=0.7071)
    yy, xx = np.mgrid[0:200, 0:200] + 0.5
    near = np.hypot(xx - 100, yy - 100) < 30
    assert abs(disc[near].mean() - 1 / 8) < 0.03
