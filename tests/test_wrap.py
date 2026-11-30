"""Wrap Solid and Wrap Revolved (imgfx.raycast)."""

import cv2
import numpy as np
import pytest

from imgfx import algorithms
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def algs():
    found = {}
    for name in ("wrap_solid", "wrap_revolved"):
        a = algorithms.load_file(algorithms.default_algorithms_dir() / f"{name}.py")
        assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
        found[name] = a
    return found


def smooth_image(h, w):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32) / w
    return np.stack([0.5 + 0.4 * np.sin(x * 20), 0.5 + 0.4 * np.sin(y * 17), 0.5 + 0.4 * np.sin((x + y) * 9)],
                    -1).astype(np.float32)


FLAT = dict(fov=0.0, pitch=0.0, ambient=1.0, diffuse=0.0, specular=0.0)  # orthographic, unlit


def disc_coverage(n, radius, cx, cy):
    """Exact-ish area coverage of a disc on an n × n grid, by 8 × 8 supersampling."""
    k = 8
    off = (np.arange(k) + 0.5) / k
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    cov = np.zeros((n, n))
    for oy in off:
        for ox in off:
            cov += np.hypot(x + ox - cx, y + oy - cy) <= radius
    return cov / k / k


def test_sphere_silhouette_is_a_smooth_disc(algs):
    img = np.full((200, 200, 3), 0.5, np.float32)
    out = evaluate(algs["wrap_solid"], [img], dict(FLAT, size=0.6), 1.0)
    assert out.shape == (200, 200, 4) and out.dtype == np.float32
    ref = disc_coverage(200, 60, 100, 100)  # size 0.6 of the short side = 120 px across
    np.testing.assert_allclose(out[..., 3], ref, atol=0.13)  # 4 × 4 rays vs 8 × 8
    assert abs(out[..., 3].sum() - ref.sum()) < 0.01 * ref.sum()
    edge = (ref > 0.05) & (ref < 0.95)
    assert edge.any() and ((out[..., 3][edge] > 0.02) & (out[..., 3][edge] < 0.98)).mean() > 0.8
    # Unlit (ambient 1), the colour is the image's, premultiplied.
    np.testing.assert_allclose(out[..., 0], 0.5 * out[..., 3], atol=1e-3)


def test_sphere_front_shows_the_image_centre_upright(algs):
    h, w = 120, 160
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([x / w, y / h, np.zeros_like(x)], -1)
    out = evaluate(algs["wrap_solid"], [img], dict(FLAT, size=0.5), 1.0)
    c = out[60, 80]
    assert c[3] == pytest.approx(1)
    assert c[0] == pytest.approx(0.5, abs=0.02) and c[1] == pytest.approx(0.5, abs=0.02)
    # Above the centre on screen is higher up the image; right is further right.
    assert out[40, 80, 1] < c[1] - 0.05
    assert out[60, 100, 0] > c[0] + 0.02
    # Turning the sphere (yaw) carries the front to the right: the centre now shows
    # what was to its left.
    turned = evaluate(algs["wrap_solid"], [img], dict(FLAT, size=0.5, yaw=45.0), 1.0)
    assert turned[60, 80, 0] == pytest.approx(0.5 - 45 / 360, abs=0.02)


def test_squareness_one_gives_a_box(algs):
    img = np.full((101, 101, 3), 0.5, np.float32)
    out = evaluate(algs["wrap_solid"], [img], dict(FLAT, size=0.6, square_around=1.0, square_vertical=1.0), 1.0)
    a = out[..., 3]
    # A 60.6 px square, sharp-cornered up to the 0.7 % rounding.
    assert a[50, 50] == 1 and a[23, 23] == 1 and a[77, 77] == 1
    assert a[18, 50] == 0 and a[50, 82] == 0
    assert a.sum() == pytest.approx(60.6 ** 2, rel=0.02)


def test_top_mapping_faces_the_viewer_upright_when_pitched_over(algs):
    h, w = 120, 160
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([x / w, y / h, np.zeros_like(x)], -1)
    out = evaluate(algs["wrap_solid"], [img], dict(FLAT, size=0.8, mapping="top", pitch=90.0, radius_y=0.2,
                                                   square_around=1.0), 1.0)
    assert out[60, 80, 0] == pytest.approx(0.5, abs=0.02) and out[60, 80, 1] == pytest.approx(0.5, abs=0.02)
    assert out[30, 80, 1] < 0.4 and out[60, 120, 0] > 0.6  # image top at the top, right at the right


def test_input_alpha_is_carried(algs):
    img = np.zeros((100, 100, 4), np.float32)
    img[..., 3] = 0.5
    img[..., :3] = 0.25  # premultiplied 0.5 grey at half coverage
    out = evaluate(algs["wrap_solid"], [img], dict(FLAT, size=0.5), 1.0)
    assert out[50, 50, 3] == pytest.approx(0.5, abs=1e-3)
    assert out[50, 50, 0] == pytest.approx(0.25, abs=1e-3)
    assert out[0, 0].max() == 0


def test_cylinder_and_cone_silhouettes(algs):
    img = np.full((200, 200, 3), 0.5, np.float32)
    rev = algs["wrap_revolved"]
    # Size 0.5 → 50 px per unit. A cylinder with radius 0.6 and height 1.4: 60 × 70 px rectangle.
    cyl = evaluate(rev, [img], dict(FLAT, size=0.5, fillet=0.0), 1.0)[..., 3]
    assert cyl.sum() == pytest.approx(60 * 70, rel=0.01)
    assert cyl[100, 71] == 1 and cyl[100, 129] == 1 and cyl[100, 69] == 0 and cyl[100, 131] == 0
    # A cone (top radius 0): a triangle with base 60 px and height 70 px.
    cone = evaluate(rev, [img], dict(FLAT, size=0.5, fillet=0.0, top_radius=0.0), 1.0)[..., 3]
    assert cone.sum() == pytest.approx(60 * 70 / 2, rel=0.02)
    row = cone[100]  # halfway up: 30 px wide
    assert row.sum() == pytest.approx(30, abs=1.0)


def test_torus_matches_its_analytic_outline(algs):
    img = np.full((200, 200, 3), 0.5, np.float32)
    # Seen from above (pitch 90): an annulus between radii 0.3 and 0.9 (× 50 px).
    out = evaluate(algs["wrap_revolved"], [img],
                   dict(FLAT, size=0.5, pitch=90.0, ring_radius=0.6, bottom_radius=0.3, top_radius=0.3,
                        height=0.6, fillet=1.0), 1.0)[..., 3]
    ref = disc_coverage(200, 45, 100, 100) - disc_coverage(200, 15, 100, 100)
    np.testing.assert_allclose(out, ref, atol=0.13)
    # From the front (pitch 0): a stadium 90 px wide by 30 px tall through the tube.
    side = evaluate(algs["wrap_revolved"], [img],
                    dict(FLAT, size=0.5, ring_radius=0.6, bottom_radius=0.3, top_radius=0.3,
                         height=0.6, fillet=1.0), 1.0)[..., 3]
    assert side[100].sum() == pytest.approx(90, abs=1.0)
    assert side[:, 100].sum() == pytest.approx(30, abs=1.0)


def test_profile_arc_length_runs_smoothly_over_fillets(algs):
    """v along the profile is continuous and increasing from the base, over the rounded
    rim and up the side: look straight at the front of a filleted cylinder and the
    image's rows must change smoothly down the middle column."""
    h, w = 400, 100
    y = np.repeat((np.arange(h, dtype=np.float32) / h)[:, None], w, 1)
    img = np.stack([y, y, y], -1)
    out = evaluate(algs["wrap_revolved"], [img], dict(FLAT, size=0.5, fillet=0.6), 1.0)
    col = out[:, w // 2, 0]
    vis = out[:, w // 2, 3] > 0.999
    vals = col[vis]
    steps = np.diff(vals)
    assert (steps > -1e-3).all()          # v (the image's row) only grows down the screen
    assert steps.max() < 6 * np.median(steps)  # no jumps where the fillets meet the side or top


def test_proxy_matches_full_render(algs):
    for name, vals in [("wrap_solid", dict(square_around=0.7, square_vertical=0.4, yaw=25.0)),
                       ("wrap_revolved", dict(top_radius=0.2, fillet=0.5, pitch=30.0))]:
        full = evaluate(algs[name], [smooth_image(300, 400)], vals, 1.0)
        half = evaluate(algs[name], [smooth_image(150, 200)], vals, 0.5)
        down = cv2.resize(full, (200, 150), interpolation=cv2.INTER_AREA)
        d = np.abs(down - half)
        assert d.mean() < 0.005 and np.percentile(d, 99) < 0.05, name


def test_size_is_relative_to_the_short_side(algs):
    img = np.full((100, 300, 3), 0.5, np.float32)
    out = evaluate(algs["wrap_solid"], [img], dict(FLAT, size=1.0), 1.0)[..., 3]
    assert out[:, 150].sum() == pytest.approx(100, abs=1.0)  # just fits the height
    assert out[50].sum() == pytest.approx(100, abs=1.0)


def test_mappings_and_empty_shape(algs):
    img = smooth_image(64, 64)
    for m in ("around", "faces", "front", "top"):
        out = evaluate(algs["wrap_solid"], [img], dict(mapping=m, square_around=1.0, square_vertical=1.0, yaw=30.0), 1.0)
        assert np.isfinite(out).all() and out[..., 3].max() == 1
    for m in ("around", "side + caps", "front"):
        out = evaluate(algs["wrap_revolved"], [img], dict(mapping=m, pitch=40.0), 1.0)
        assert np.isfinite(out).all() and out[..., 3].max() == 1
    empty = evaluate(algs["wrap_revolved"], [img], dict(bottom_radius=0.0, top_radius=0.0), 1.0)
    assert empty.max() == 0


def test_compiled_distances_match_exact_formulas():
    from imgfx import raycast

    class Shape:
        pass

    rng = np.random.default_rng(4)
    pts = rng.uniform(-2, 2, (5000, 3))
    sq = Shape()
    sq.kind, sq.params = raycast.SUPERQUADRIC, np.array([2.0, 2.0])
    np.testing.assert_allclose(raycast.sdf(sq, pts), np.linalg.norm(pts, axis=1) - 1, atol=1e-6)
    sq.params = np.array([14.0, 6.0])
    a = np.abs(pts)
    ref = ((a[:, 0] ** 14 + a[:, 2] ** 14) ** (6 / 14) + a[:, 1] ** 6) ** (1 / 6) - 1
    np.testing.assert_allclose(raycast.sdf(sq, pts), ref, rtol=1e-5, atol=1e-6)
    # A torus: profile a circle of radius 0.3 (a square trapezoid fully rounded) at radius 0.6.
    tor = Shape()
    tor.kind, tor.params = raycast.REVOLVED, np.array([0.0, 0.0, 0.0, 0.0, 0.3, 0.6])
    ref = np.hypot(np.hypot(pts[:, 0], pts[:, 2]) - 0.6, pts[:, 1]) - 0.3
    np.testing.assert_allclose(raycast.sdf(tor, pts), ref, atol=1e-6)


def test_concurrent_renders_agree(algs):
    from concurrent.futures import ThreadPoolExecutor
    img = smooth_image(300, 300)
    vals = dict(square_around=0.6, square_vertical=0.3, yaw=20.0)
    ref = evaluate(algs["wrap_solid"], [img], vals, 1.0)
    with ThreadPoolExecutor(3) as ex:
        outs = list(ex.map(lambda _: evaluate(algs["wrap_solid"], [img], vals, 1.0), range(3)))
    for o in outs:
        np.testing.assert_array_equal(o, ref)


def test_light_and_ambient_colours_tint_their_terms(algs):
    img = np.full((100, 100, 3), 0.5, np.float32)
    base = dict(fov=0.0, size=0.6, light_elevation=90.0, specular=0.0)  # light from the viewer
    white = evaluate(algs["wrap_solid"], [img], base, 1.0)[50, 50]
    # Ambient only: the ambient colour (sRGB [1, 0, 0] is linear red) scales the image.
    amb = evaluate(algs["wrap_solid"], [img], dict(base, ambient=1.0, diffuse=0.0, ambient_color=[1.0, 0.0, 0.0]),
                   1.0)[50, 50]
    assert amb[:3] == pytest.approx([0.5, 0, 0], abs=1e-3)
    # Diffuse only, blue light: the lit front is blue, with the same brightness as in white light.
    dif = evaluate(algs["wrap_solid"], [img], dict(base, ambient=0.0, light_color=[0.0, 0.0, 1.0]), 1.0)[50, 50]
    assert dif[0] == pytest.approx(0, abs=1e-3) and dif[2] == pytest.approx(0.5 * 0.75, abs=1e-2)
    # The specular highlight takes the light's colour, not the image's.
    spec = evaluate(algs["wrap_revolved"], [img], dict(base, ambient=0.0, diffuse=0.0, specular=1.0, pitch=0.0,
                                                       light_color=[0.0, 1.0, 0.0]), 1.0)[50, 50]
    assert spec[1] > 0.5 and spec[0] == pytest.approx(0, abs=1e-3)
    assert white[3] == 1


def test_old_centre_pairs_load_as_a_point(algs):
    from imgfx.graph import Pipeline

    p = Pipeline.from_json({"format": "imgfx-pipeline", "version": 3, "stages": [
        {"id": 1, "kind": "file", "path": None},
        {"id": 2, "kind": "algorithm", "algorithm": "wrap_solid", "inputs": [1],
         "values": {"center_x": 0.3, "center_y": 0.7, "yaw": 200.0}}]})
    notes = p.update_algorithms({"wrap_solid": algs["wrap_solid"]})
    values = p.stages[1].values
    assert values["center"] == (0.3, 0.7) and values["yaw"] == pytest.approx(-160)
    assert any("became the point center" in n for n in notes)
    assert not any("dropped" in n for n in notes)
