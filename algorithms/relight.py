"""Relight: light the image again as if it were a relief, from a new direction.

The Surface (usually Depth: 0 far, 1 near) is a height field rising Relief pixels
where it is 1, after a Smooth blur (depth maps are coarse and stepped at outlines,
which would otherwise show as fringes). The image is treated as the colour of the
relief (its albedo) and lit by an ambient light and one directional light:

    out = image × (Ambient·ambient colour + Diffuse·light colour·max(n·L, 0)·shadow) × occlusion
          + Specular·light colour·(n·h)^Shininess·shadow·alpha

Ambient 1 with Diffuse 0 gives the image back. The photo's own lighting stays in
the albedo, so lower Ambient to dim it under the new light. Cast shadows are traced
through the height field up to Shadow length away (see imgfx.heightfield: on a
fixed ~1000 px grid, so the proxy and the full render agree); Light size is the
light's angular diameter, which sets how soft they are, and Shadow strength how
dark (0 keeps only the shading). Occlusion darkens just behind occluding edges, as
Depth Darkening does: Luft et al.'s unsharp mask of the depth buffer, measured in
Surface units over Occlusion radius.

The light direction is counter-clockwise on screen from the right, its elevation
from the image plane towards the viewer. Relief, Smooth, Shadow length and Occlusion
radius are spatial; slopes are height over distance at the current scale, so they
match at every scale. Results may exceed 1 (scene-referred); alpha is unchanged.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

from imgfx import heightfield

NAME = "Relight"
CATEGORY = "Finishing"
DESCRIPTION = "Light the image again as a relief given by a depth or height map, with cast shadows."
INPUTS = {"image": "image", "surface": "scalar"}
OUTPUT = "same"
PARAMS = {
    "relief":          {"type": "float", "default": 600.0, "min": 0.0, "max": 5000.0, "step": 10.0, "spatial": True,
                        "label": "Relief (px)"},
    "smooth":          {"type": "float", "default": 6.0, "min": 0.0, "max": 100.0, "step": 0.5, "spatial": True,
                        "label": "Smooth (px)"},
    "light_azimuth":   {"type": "angle", "default": 150.0, "step": 1.0, "label": "Light direction"},
    "light_elevation": {"type": "angle", "default": 30.0, "min": 0.0, "max": 90.0, "step": 1.0,
                        "label": "Light elevation"},
    "light_color":     {"type": "color", "default": [1.0, 1.0, 1.0], "label": "Light colour"},
    "diffuse":         {"type": "float", "default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01},
    "ambient":         {"type": "float", "default": 0.4, "min": 0.0, "max": 2.0, "step": 0.01},
    "ambient_color":   {"type": "color", "default": [1.0, 1.0, 1.0], "label": "Ambient colour"},
    "shadow_length":   {"type": "float", "default": 400.0, "min": 0.0, "max": 4000.0, "step": 10.0, "spatial": True,
                        "label": "Shadow length (px)"},
    "light_size":      {"type": "float", "default": 4.0, "min": 0.0, "max": 45.0, "step": 0.5,
                        "label": "Light size (°)"},
    "shadow_strength": {"type": "float", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01},
    "occlusion":       {"type": "float", "default": 2.0, "min": 0.0, "max": 10.0, "step": 0.1},
    "occlusion_radius": {"type": "float", "default": 80.0, "min": 1.0, "max": 1000.0, "step": 1.0, "spatial": True,
                         "label": "Occlusion radius (px)"},
    "specular":        {"type": "float", "default": 0.0, "min": 0.0, "max": 4.0, "step": 0.01},
    "shininess":       {"type": "float", "default": 30.0, "min": 1.0, "max": 500.0, "step": 1.0},
}


def run(image, surface, relief, smooth, light_azimuth, light_elevation, light_color, diffuse,
        ambient, ambient_color, shadow_length, light_size, shadow_strength, occlusion,
        occlusion_radius, specular, shininess, ctx):
    s = np.asarray(surface, np.float32)
    if smooth > 0.3:
        s = gaussian_filter(s, smooth, mode="nearest")
    h = s * np.float32(relief)
    n = heightfield.normals(h)
    L = heightfield.light_vector(light_azimuth, light_elevation)
    lam = np.clip(n @ L, 0, None)

    lit = np.ones_like(lam)
    if shadow_strength > 0 and shadow_length > 0 and relief > 0:
        sh = heightfield.shadows(h, light_azimuth, light_elevation, shadow_length, light_size)
        lit = 1 - np.float32(shadow_strength) * (1 - sh)

    key = np.asarray(light_color, np.float32)
    amb = np.float32(ambient) * np.asarray(ambient_color, np.float32)
    gain = amb + (np.float32(diffuse) * lam * lit)[..., None] * key

    if occlusion > 0:
        ao = np.clip(1 - np.float32(occlusion) * np.maximum(heightfield.unsharp(s, occlusion_radius), 0), 0, 1)
        gain *= ao[..., None]

    out = np.empty(image.shape, np.float32)
    out[..., :3] = image[..., :3] * gain
    if specular > 0:
        hv = L + np.array([0, 0, 1], np.float32)          # viewer straight above
        hv /= np.linalg.norm(hv)
        spec = np.float32(specular) * np.clip(n @ hv, 0, 1) ** np.float32(shininess) * (lam > 0) * lit
        alpha = image[..., 3] if image.shape[2] == 4 else np.float32(1)
        out[..., :3] += (spec * alpha)[..., None] * key
    if image.shape[2] == 4:
        out[..., 3] = image[..., 3]
    return out
