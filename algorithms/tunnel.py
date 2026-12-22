"""Tunnel: the image tiled over the walls of an n-sided tube, seen from inside.

The camera stands in a long straight tube whose cross-section is a regular polygon
of Sides walls, looking along it, so the walls recede to a vanishing point. Each
wall is tiled with the image, its width running down the tube (or across).

Geometry:
  Sides            how many walls the tube has (4: floor, walls and ceiling)
  Field of view    the camera's angle across the canvas's long side: wide angles
                   give a deep, dramatic tunnel
  Vanishing point  where the far end of the tube appears on the canvas (⌖ Pick it
                   on the result); this sets the direction the camera looks
  Roll             turns the tube about its axis (counter-clockwise on screen);
                   at 0 a wall lies flat at the bottom, as a floor
  Off centre       moves the camera from the tube's axis toward a wall, as a
  Toward           fraction of the way there, in the direction Toward (on screen;
                   −90° is down, toward the floor)

Tiling:
  Mapping      "each face" repeats the image on every wall (with its width down
               the tunnel, standing upright on the walls, its top toward the
               ceiling), "mirrored" flips every other wall so the image meets
               itself at the corners (seamless when Sides is even, but some walls
               are upside down), "around" wraps the image once round the whole
               perimeter (seamless with a whole number of Tiles across, an even
               number with mirror repeats)
  Image width  "down the tunnel" (the default) lays the image's width along the
               tube: on the side walls it stands upright, its left edge toward
               the end; "across" lays it round the tube, its top toward the end
  Tiles across how many copies of the image span a wall (or the perimeter, for
               "around"): its height with the width down the tunnel, its width
               when across
  Repeats      how many copies of the image run along each wall within Length
               (1.5 is one and a half); each copy is Length / Repeats long, so
               the image is stretched or squashed down the tube to fit
  Travel       moves the camera along the tube, in copies: positive values fly in
               (the end wall comes closer; the camera stops just short of it),
               negative values back out of the tube's mouth, so the tunnel is
               seen from outside, set in its surroundings (see End)
  Repeat       how the image repeats, across and along: "mirror" (seamless) or
               "wrap"

End:
  End          "open" lets the tube recede to its vanishing point, "image" closes
               it with a wall showing the image (its short side across the
               polygon, turned with Roll), "transparent" leaves a hole there, so
               an rgb image becomes rgba and anything can be composited behind
  Length       how deep the tunnel is, in tube widths, from where the walls come
               into view at Travel 0 (the edge of the canvas: the tube's mouth) to
               the end wall. With End open the tube carries on past it, the copies
               keeping the same spacing. A whole copy always starts at the mouth, so
               End doesn't change the walls; with a fractional Repeats the last copy
               is cut off by the end wall

  With a negative Travel, the surroundings of the mouth follow End for now: the
  image on the plane of the mouth (as on the end wall, repeated beyond) for
  "image", nothing for "transparent", and the Fog colour for "open".

Look:
  Shading      walls darken as they turn away from the camera (a light at the
               camera), so the facets read as 3D
  Fog          fades into Fog colour with distance, little at first and then
               faster (a squared exponential, as OpenGL's EXP2 fog): at 1, half
               way one tube width from the camera, 1/16 two widths away

Fields: the image may also be a mask, labels (the nearest pixel's id) or a vector
field. Fields get no Shading or Fog, and what lies beyond is 0 (no segment, no
offset). Vectors says what happens to a field's offsets: kept as they are, or
scaled and turned with the walls, so they recede and turn in perspective (see
`imgfx.warp.carry_vectors`). Vectors has no effect on other inputs.

How it works: each wall is a plane, so every output pixel's ray hits the nearest
wall in front of it exactly (no ray marching) and the wall's texture position is a
projective function of the pixel, as for Transform's tilted card. Its derivatives
give the footprint for `warp.Pyramid.sample_aniso`, so the receding walls don't
shimmer. The rims of the end wall and the mouth are anti-aliased from their
distance in output pixels; the corners between walls are not, which shows only with "each face".

Resolution: everything is relative or an angle, so proxy and full render match.
"""

import numpy as np

from imgfx import warp

NAME = "Tunnel"
CATEGORY = "Distort"
DESCRIPTION = "Tile the image over the walls of an n-sided tube, seen from inside, with an optional end wall."
INPUTS = {"image": ["image", "scalar", "vector", "labels"]}
OUTPUT = ["rgb", "rgba", "scalar", "vector", "labels"]
PARAMS = {
    "sides":      {"type": "int", "default": 4, "min": 3, "max": 12},
    "fov":        {"type": "float", "default": 90.0, "min": 20.0, "max": 150.0, "step": 1.0,
                   "label": "Field of view"},
    "vanishing":  {"type": "point", "default": [0.5, 0.5], "min": -2.0, "max": 3.0, "label": "Vanishing point"},
    "roll":       {"type": "angle", "default": 0.0, "step": 1.0},
    "off_centre": {"type": "float", "default": 0.0, "min": 0.0, "max": 0.9, "step": 0.01,
                   "label": "Off centre"},
    "toward":     {"type": "angle", "default": -90.0, "step": 1.0},
    "orientation": {"type": "enum", "default": "down the tunnel", "options": ["down the tunnel", "across"],
                    "label": "Image width"},
    "mapping":    {"type": "enum", "default": "each face", "options": ["each face", "mirrored", "around"]},
    "tiles":      {"type": "float", "default": 1.0, "min": 0.25, "max": 8.0, "step": 0.05,
                   "label": "Tiles across"},
    "repeats":    {"type": "float", "default": 4.0, "min": 0.25, "max": 50.0, "step": 0.05},
    "travel":     {"type": "float", "default": 0.0, "min": -1.0, "max": 1.0, "step": 0.01},
    "repeat":     {"type": "enum", "default": "mirror", "options": ["mirror", "wrap"]},
    "end":        {"type": "enum", "default": "open", "options": ["open", "image", "transparent"]},
    "length":     {"type": "float", "default": 3.0, "min": 0.1, "max": 50.0, "step": 0.1},
    "shading":    {"type": "float", "default": 0.3, "min": 0.0, "max": 1.0, "step": 0.01},
    "fog":        {"type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01},
    "fog_color":  {"type": "color", "default": [0.0, 0.0, 0.0], "label": "Fog colour"},
    "vectors":    {"type": "enum", "default": "as they are", "options": list(warp.VECTORS)},
}

_EPS = 1e-9
_FAR = 1e4  # rays are cut off this many world units away (the walls are 1 from the axis)


def _period(size, repeat):
    """The period of `warp.sample`'s edge mode, in pixels (REFLECT_101 for mirror)."""
    return float(size) if repeat == "wrap" else float(max(2 * size - 2, 1))


def _cycle(repeat):
    """Tiles per period: a mirrored period holds the image and its mirror image."""
    return 1 if repeat == "wrap" else 2


def _fade(fog, distance):
    """How much of a surface shows through the fog at `distance` (world units; a
    tube width is 2): 2^−(Fog × widths)², so the fog thickens with distance."""
    return 2.0 ** (-(fog * distance / 2) ** 2)


def _footprint(t, c, ex, ey, n):
    """How a hit point p = o + t c on the plane with normal n moves per output pixel
    right (ex: the ray's change per pixel right) and down (ey). Returns two lists of
    3 arrays."""
    cn = c[0] * n[0] + c[1] * n[1] + c[2] * n[2]
    cn = np.where(np.abs(cn) > _EPS, cn, _EPS)
    out = []
    for e in (ex, ey):
        en = e[0] * n[0] + e[1] * n[1] + e[2] * n[2]
        k = en / cn
        out.append([t * (e[i] - c[i] * k) for i in range(3)])
    return out


def _nearest_wall(c, o, nx, ny):
    """Distance t along rays c (3 arrays, the tube's frame) from o to the nearest wall
    in front, and that wall's index; t is inf for rays along the axis."""
    t = np.full(np.shape(c[0]), np.inf)
    idx = np.zeros(np.shape(c[0]), np.int32)
    for k in range(len(nx)):
        dn = c[0] * nx[k] + c[1] * ny[k]
        tk = np.where(dn > _EPS, (1 - (o[0] * nx[k] + o[1] * ny[k])) / np.maximum(dn, _EPS), np.inf)
        better = tk < t
        t = np.where(better, tk, t)
        idx[better] = k
    return t, idx


def _near_depth(m, f, w, h, o, nx, ny):
    """The depth at which the walls first come into view: the nearest wall hit by a
    ray through the canvas's border (measured on the continuous border, so the
    same at every scale)."""
    a = np.linspace(-0.5, 0.5, 1025)
    xs = np.concatenate([a * w, a * w, np.full_like(a, -w / 2), np.full_like(a, w / 2)])
    ys = np.concatenate([np.full_like(a, -h / 2), np.full_like(a, h / 2), a * h, a * h])
    c = [m[i, 0] * xs + m[i, 1] * ys + m[i, 2] * f for i in range(3)]
    t, _ = _nearest_wall(c, o, nx, ny)
    z = t * c[2]
    z = z[np.isfinite(z)]
    return max(float(z.min()), 0.0) if z.size else 0.0


def run(image, sides, fov, vanishing, roll, off_centre, toward, orientation, mapping, tiles, repeats, travel, repeat,
        end, length, shading, fog, fog_color, vectors, ctx):
    h, w = image.shape[:2]
    n_sides = int(sides)
    labels = np.issubdtype(image.dtype, np.integer)
    field = image.ndim == 3 and image.shape[2] == 2  # a vector field
    if labels or field:
        shading, fog = 0.0, 0.0  # fields aren't lit

    # Camera: x right, y down, z forward; the tube's frame has its axis along e3.
    f = (max(w, h) / 2) / np.tan(np.radians(fov) / 2)
    e3 = np.array([(vanishing[0] - 0.5) * w, (vanishing[1] - 0.5) * h, f], np.float64)
    e3 /= np.linalg.norm(e3)
    e1 = np.array([1.0, 0, 0]) - e3[0] * e3
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(e3, e1)
    m = np.stack([e1, e2, e3])  # camera → tube frame
    X = (np.arange(w, dtype=np.float64) + 0.5 - w / 2)[None, :]
    Y = (np.arange(h, dtype=np.float64) + 0.5 - h / 2)[:, None]
    c = [m[i, 0] * X + m[i, 1] * Y + m[i, 2] * f for i in range(3)]  # each pixel's ray
    ex, ey = m[:, 0], m[:, 1]  # its change per pixel right and down
    clen = np.sqrt(c[0] ** 2 + c[1] ** 2 + c[2] ** 2)
    tmax = _FAR / clen

    a = np.radians(toward)
    o = np.array([np.cos(a), -np.sin(a)]) * off_centre  # camera position across the tube

    # Walls: the plane p·n = 1, n at screen angle roll − 90° + k·360°/Sides.
    phi = np.radians(roll - 90.0 + 360.0 * np.arange(n_sides) / n_sides)
    nx, ny = np.cos(phi), -np.sin(phi)
    # Copies run from where the walls come into view (the mouth, seen from the camera
    # before it travels) to the end, Repeats of them in Length tube widths, the
    # image's top toward the end. They start with a whole copy at the mouth whatever
    # End is, so End never changes the walls.
    z_near = _near_depth(m, f, w, h, o, nx, ny)
    z_end = z_near + 2 * length
    tile_h = 2 * length / repeats
    # Travel moves the camera along the tube (in copies); it stops short of the end.
    cam_z = travel * tile_h
    if end != "open":
        cam_z = min(cam_z, z_end - 0.01)

    t, idx = _nearest_wall(c, o, nx, ny)
    t = np.minimum(t, tmax)
    wn = [nx[idx], ny[idx], np.zeros((h, w))]

    # Texture position on the walls: s across the wall (from −half to half), z along.
    half = np.tan(np.pi / n_sides)
    tx, ty = wn[1], -wn[0]  # along the wall, counter-clockwise on screen
    px, py, pz = o[0] + t * c[0], o[1] + t * c[1], cam_z + t * c[2]
    (dxx, dxy, dxz), (dyx, dyy, dyz) = _footprint(t, c, ex, ey, wn)
    s = px * tx + py * ty
    ds_x, ds_y = dxx * tx + dxy * ty, dyx * tx + dyy * ty
    turn = 1.0
    if mapping == "around":
        tile_w = n_sides * 2 * half / tiles
        across = idx * 2 * half + s + half
        sign = 1.0
    else:
        tile_w = 2 * half / tiles
        sign = np.where((idx % 2 == 1) & (mapping == "mirrored"), -1.0, 1.0)
        if mapping == "each face" and orientation == "down the tunnel":
            # Stand each wall's copy upright: the image's top toward the ceiling (away
            # from the floor, which turns with Roll). Floor and ceiling keep the turn.
            r = np.radians(roll)
            down = np.sin(r) * ny + np.cos(r) * -nx  # each wall's direction T · the floor's normal
            upright = np.where(np.abs(down) > 1e-6, -np.sign(down), 1.0)  # the image's y runs along −sign · T
            sign = upright[idx]
            turn = sign  # a copy turned upright is turned half round, not mirrored: its x reverses too
        across = sign * s + half
    # Position in tiles: a across the walls, b along the tube from the far end of the
    # first copy (b grows toward the camera: 1 at the mouth), with their changes per
    # output pixel right and down.
    anchor = z_near + tile_h
    a, da_x, da_y = across / tile_w, sign * ds_x / tile_w, sign * ds_y / tile_w
    b, db_x, db_y = (anchor - pz) / tile_h, -dxz / tile_h, -dyz / tile_h
    if orientation == "across":
        # The image's x round the tube, its top (y = 0) at the end.
        ix, ix_x, ix_y, iy, iy_x, iy_y = a, da_x, da_y, b, db_x, db_y
    else:
        # The image's x down the tube, its left edge at the end; y runs against the
        # walls' counter-clockwise direction, so a side wall shows it upright.
        if repeat == "mirror":
            # Under mirror repeats a coordinate's negative reads the same, so reverse
            # a copy by moving one tile on, onto the mirrored copy.
            ix, ix_x, ix_y = np.where(turn < 0, b + 1, b), db_x, db_y
        else:
            ix, ix_x, ix_y = turn * b, turn * db_x, turn * db_y
        iy, iy_x, iy_y = tiles - a, -da_x, -da_y
    # One tile spans half the edge mode's period (exactly, so whole tiles meet without
    # seams): pixel centres 0 … w − 1 with mirror, edges −0.5 … w − 0.5 with wrap.
    span_u, span_v = _period(w, repeat) / _cycle(repeat), _period(h, repeat) / _cycle(repeat)
    start = -0.5 if repeat == "wrap" else 0.0
    u = ix * span_u + start
    v = iy * span_v + start
    du = np.stack([ix_x * span_u, iy_x * span_v], axis=-1)
    dv = np.stack([ix_y * span_u, iy_y * span_v], axis=-1)
    u = np.mod(u, _period(w, repeat))
    v = np.mod(v, _period(h, repeat))

    # Lighting along each ray: shading by the angle to the wall, fog by distance.
    lit_wall = 1 - shading * (1 - np.clip(np.abs(c[0] * wn[0] + c[1] * wn[1]) / clen, 0, 1))
    fade_wall = _fade(fog, t * clen)

    def plane(zp):
        """Where each ray crosses the plane z = zp across the tube: the distance t,
        the point q, its signed distance sd to the polygon (positive inside), sd's
        change per output pixel g, and q's change per pixel right and down."""
        ahead = c[2] > _EPS
        tp = np.where(ahead, (zp - cam_z) / np.where(ahead, c[2], 1), 0)
        qx, qy = o[0] + tp * c[0], o[1] + tp * c[1]
        reach = np.stack([qx * nx[k] + qy * ny[k] for k in range(n_sides)])
        kmax = np.argmax(reach, axis=0)
        sd = 1 - np.take_along_axis(reach, kmax[None], 0)[0]
        axis_n = [np.zeros((h, w)), np.zeros((h, w)), np.ones((h, w))]
        (qxx, qxy, _), (qyx, qyy, _) = _footprint(tp, c, ex, ey, axis_n)
        g = np.hypot(qxx * nx[kmax] + qxy * ny[kmax], qyx * nx[kmax] + qyy * ny[kmax])
        return {"t": tp, "q": (qx, qy), "dq": (qxx, qxy, qyx, qyy), "ahead": ahead,
                "sd": sd, "g": np.maximum(g, _EPS)}

    # End wall at the end of the copies; cover is the fraction of each pixel it
    # covers, from its signed distance to the polygon in output pixels.
    cover = np.zeros((h, w))
    if end != "open":
        cap = plane(z_end)
        cover = np.where(cap["ahead"], np.clip(cap["sd"] / cap["g"] + 0.5, 0, 1), 0)
    # Outside: once the camera has backed out of the mouth, rays that miss it see the
    # plane of the mouth around it, drawn as End says.
    if cam_z < 0:
        mouth = plane(z_near)
        outside = np.where(mouth["ahead"], np.clip(0.5 - mouth["sd"] / mouth["g"], 0, 1), 1)
    else:
        outside = (pz < z_near - 1e-6).astype(np.float64)  # only rays looking back out of the tube

    if labels:  # one id per pixel: no partial coverage
        cover = (cover >= 0.5).astype(np.float64)
        outside = (outside >= 0.5).astype(np.float64)
    pyramid = None if labels else warp.Pyramid(image, repeat)
    shape = image.shape[2:]

    def look(x, y, jx, jy):
        """The image at positions x, y (1-D), whose change per output pixel right
        and down is jx, jy (n×2): filtered, ids for labels, vectors carried."""
        if labels:
            return warp.sample_labels(image, x, y, repeat).astype(np.float32)
        vals = pyramid.sample_aniso(x, y, jx, jy)
        if field:
            vals = warp.carry_vectors(vals, jx, jy, vectors, x, y, (w, h), repeat)
        return vals

    fog_value = np.asarray(fog_color, np.float32)
    if image.ndim == 2:
        fog_value = np.float32(np.asarray(ctx.luminance(fog_value[None, None]))).reshape(())
    rgb = image.ndim == 3 and image.shape[2] == 3

    def finish(vals, lit, fade):
        """Shade and fog looked-up values (n × C or n): premultiplied, alpha kept."""
        if labels or field:
            return vals
        lit, fade = lit.astype(np.float32), fade.astype(np.float32)
        if vals.ndim == 1:
            return vals * lit * fade + fog_value * (1 - fade)
        out = vals.copy()
        alpha = vals[:, 3:4] if vals.shape[1] == 4 else np.float32(1)
        out[:, :3] = vals[:, :3] * (lit * fade)[:, None] + fog_value[:3] * alpha * (1 - fade)[:, None]
        return out

    def weighted(vals, weight):
        weight = weight.astype(np.float32)
        return vals * (weight if vals.ndim == 1 else weight[:, None])

    def face_on(pl, sel):
        """The image on a plane across the tube (its short side across the polygon's
        inscribed circle, turned with Roll, repeated beyond), shaded and fogged."""
        r = np.radians(roll)
        er, ed = (np.cos(r), -np.sin(r)), (np.sin(r), np.cos(r))
        k = min(w, h) / 2
        qx, qy = pl["q"]
        qxx, qxy, qyx, qyy = pl["dq"]
        fu = w / 2 + k * (qx * er[0] + qy * er[1]) - 0.5
        fv = h / 2 + k * (qx * ed[0] + qy * ed[1]) - 0.5
        fdu = np.stack([k * (qxx * er[0] + qxy * er[1]), k * (qxx * ed[0] + qxy * ed[1])], axis=-1)
        fdv = np.stack([k * (qyx * er[0] + qyy * er[1]), k * (qyx * ed[0] + qyy * ed[1])], axis=-1)
        vals = look(fu.ravel()[sel], fv.ravel()[sel], fdu.reshape(-1, 2)[sel], fdv.reshape(-1, 2)[sel])
        lit = 1 - shading * (1 - np.clip(c[2] / clen, 0, 1))
        fade = _fade(fog, pl["t"] * clen)
        vals = finish(vals, lit.ravel()[sel], fade.ravel()[sel])
        return np.where(pl["ahead"].ravel()[sel].reshape(-1, *([1] * (vals.ndim - 1))), vals, fill)

    fill = fog_value if image.ndim == 2 or rgb else np.append(fog_value, np.float32(1))  # a plain backdrop
    if labels or field:
        fill = np.zeros(shape, np.float32)
    result = np.zeros((h * w, *shape), np.float32)
    cover_f, outside_f = cover.ravel(), outside.ravel()
    sel = np.flatnonzero((cover_f < 1) & (outside_f < 1))
    if sel.size:
        vals = look(u.ravel()[sel], v.ravel()[sel], du.reshape(-1, 2)[sel], dv.reshape(-1, 2)[sel])
        result[sel] = weighted(finish(vals, lit_wall.ravel()[sel], fade_wall.ravel()[sel]), 1 - cover_f[sel])
    if end == "image":
        sel = np.flatnonzero((cover_f > 0) & (outside_f < 1))
        if sel.size:
            result[sel] += weighted(face_on(cap, sel), cover_f[sel])
    if outside.any():
        result *= (1 - outside_f).astype(np.float32).reshape(-1, *([1] * (result.ndim - 1)))
        sel = np.flatnonzero(outside_f > 0)
        if end == "image" and cam_z < 0:
            result[sel] += weighted(face_on(mouth, sel), outside_f[sel])
        elif end != "transparent":
            result[sel] += weighted(np.broadcast_to(fill, (sel.size, *shape)), outside_f[sel])

    result = result.reshape(h, w, *shape)
    if labels:
        return np.rint(result).astype(np.int32)
    if end == "transparent" and rgb:
        alpha = ((1 - cover) * (1 - outside)).astype(np.float32)
        return np.concatenate([result, alpha[..., None]], axis=2)
    return result
