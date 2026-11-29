"""Sources, operator and canvas; evaluation.

`evaluate` calls one algorithm on its inputs at a given scale: it checks the
inputs' types (converting rgba to its alpha for a scalar input and a scalar to grey
for an image input; imgfx.fields.conversion), fits inputs of another size to the canvas, resolves parameters
(scaling spatial ones), builds `ctx`, protects the inputs from modification, and checks that the result matches the declared
OUTPUT at canvas size. The stage graph (imgfx.graph) builds on it.
"""

from __future__ import annotations

import logging
import traceback
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from imgfx import align, color, fields
from imgfx.algorithms import Algorithm

log = logging.getLogger(__name__)

# Spatial parameters are measured in pixels of an image this long on its long side; the
# framework scales them to the actual canvas, so a pipeline looks the same on any image size.
REFERENCE_LONG_SIDE = 4000

_CHANNELS = {"rgb": 3, "rgba": 4, "scalar": None, "vector": 2, "labels": None}


class AlgorithmError(Exception):
    """An algorithm raised or returned something invalid. `details` holds a traceback."""

    def __init__(self, message: str, details: str = ""):
        super().__init__(message)
        self.details = details


@dataclass(frozen=True)
class SourceInfo:
    """What the framework knows about one input, beyond its pixels."""
    referred: str = "unknown"    # "display" (already rendered, e.g. a JPEG), "scene"
                                 # (raw or linear float, not yet tone mapped), or "unknown"


@dataclass(frozen=True)
class Context:
    scale: float                 # 1.0 for full res, < 1 for proxies
    width: int                   # canvas size at this scale
    height: int
    working_space: str = field(default=color.WORKING_SPACE)
    sources: tuple[SourceInfo, ...] = ()  # one per input, in INPUTS order (empty if unknown)

    @staticmethod
    def luminance(rgb: np.ndarray) -> np.ndarray:
        """Working-space luminance (H×W) of an rgb or rgba image."""
        return color.luminance(rgb)


def spatial_factor(full_width: int, full_height: int, scale: float) -> float:
    """What spatial values are multiplied by on a canvas of full_width × full_height
    evaluated at `scale`: pixels at REFERENCE_LONG_SIDE become pixels at this scale."""
    return scale * max(full_width, full_height) / REFERENCE_LONG_SIDE


def resolve_params(alg: Algorithm, values: dict[str, Any], scale: float) -> dict[str, Any]:
    """Coerce values (falling back to defaults) and multiply spatial parameters by `scale`
    (see `spatial_factor`)."""
    resolved = {}
    for name, spec in alg.params.items():
        v = spec.coerce(values.get(name, spec.default))
        if spec.spatial:
            if spec.type == "range":
                v = (v[0] * scale, v[1] * scale)
            else:
                v = v * scale if spec.type == "float" else int(round(v * scale))
        if spec.type == "color":
            # Stored sRGB-encoded (as picked); algorithms get linear working-space values.
            v = tuple(float(c) for c in color.srgb_to_linear(np.array(v, np.float32)))
        resolved[name] = v
    return resolved


def validate_output(result: Any, alg: Algorithm, first_input: np.ndarray | None, width: int, height: int) -> np.ndarray:
    """Check `result` against OUTPUT and the expected size (width × height)."""
    where = f"{alg.name} ({alg.path.name})"
    if not isinstance(result, np.ndarray):
        raise AlgorithmError(f"{where}: run returned {type(result).__name__}, expected a NumPy array")
    expected_type = fields.data_type(first_input) if alg.output == "same" else alg.output
    if "|" in expected_type:  # OUTPUT is a list: the result may be any of them
        options = expected_type.split("|")
        actual = fields.data_type(result)
        if actual not in options:
            raise AlgorithmError(f"{where}: OUTPUT is one of {options}, got {actual}")
        expected_type = actual
    if expected_type == "labels":
        if not np.issubdtype(result.dtype, np.integer):
            raise AlgorithmError(f"{where}: OUTPUT is labels, so expected an integer array, got {result.dtype}")
    elif not np.issubdtype(result.dtype, np.floating):
        raise AlgorithmError(f"{where}: run returned dtype {result.dtype}, expected float32")
    channels = _CHANNELS[expected_type]
    expected = (height, width) if channels is None else (height, width, channels)
    if result.shape != expected:
        out = f"OUTPUT is {alg.output!r}" + (f" (here {expected_type})" if alg.output == "same" else "")
        raise AlgorithmError(f"{where}: {out}, so expected shape {expected}, got {result.shape}")
    if expected_type == "labels":
        return result.astype(np.int32, copy=False)
    if result.dtype != np.float32:
        log.debug("%s returned %s; converting to float32", where, result.dtype)
        result = result.astype(np.float32)
    bad = np.count_nonzero(~np.isfinite(result))
    if bad:
        log.warning("%s: result has %d NaN or infinite values", where, bad)
    return result


def check_inputs(alg: Algorithm, inputs: list[np.ndarray]) -> None:
    """Raise AlgorithmError if the inputs don't match INPUTS in number or type."""
    if len(inputs) != len(alg.inputs):
        raise AlgorithmError(f"{alg.name} needs {len(alg.inputs)} input(s), got {len(inputs)}")
    for name, declared, arr in zip(alg.inputs, alg.types, inputs):
        actual = fields.data_type(arr)
        if fields.conversion(declared, actual) is None:
            hint = " (only an rgba image can be used as a scalar: its alpha)" if actual == "rgb" else ""
            raise AlgorithmError(f"{alg.name}: input {name!r} expects {declared}, got {actual}{hint}")


def evaluate(
    alg: Algorithm,
    inputs: list[np.ndarray],
    values: dict[str, Any],
    scale: float,
    sources: list[SourceInfo] | None = None,
    canvas: tuple[int, int] | None = None,
    spatial: float | None = None,
) -> np.ndarray:
    """Run `alg` on `inputs` and return a canvas-sized result.

    `canvas` is (width, height) at this scale; by default the first input's size.
    `sources` describes the inputs (see SourceInfo) and reaches the algorithm as ctx.sources.
    Inputs of another size (secondary files) are fitted to the canvas (align "fill"),
    unless the algorithm declares ALIGNS = True and lines them up itself.
    With ANALYSIS_SIZE, the inputs are shrunk by one common factor so the canvas fits,
    the algorithm runs at that size, and its result is resized to the canvas.
    `spatial` multiplies spatial parameters (`spatial_factor`; the stage graph passes it).
    By default it is `scale`, so spatial values are pixels of the full-resolution array.
    """
    check_inputs(alg, inputs)
    # An rgba image into a scalar input gives its alpha; a scalar into an image input, grey.
    inputs = [fields.convert(a, declared) for a, declared in zip(inputs, alg.types)]
    if canvas is None:
        if not inputs:
            raise AlgorithmError(f"{alg.name} is a generator and needs a canvas size")
        canvas = (inputs[0].shape[1], inputs[0].shape[0])
    width, height = canvas
    if not alg.aligns:
        inputs = [a if a.shape[:2] == (height, width) else align.place(a, width, height, "fill") for a in inputs]

    factor = 1.0
    if alg.analysis_size and max(width, height) > alg.analysis_size:
        factor = alg.analysis_size / max(width, height)
        inputs = [
            fields.resize(a, max(1, round(a.shape[1] * factor)), max(1, round(a.shape[0] * factor))) for a in inputs
        ]
    run_w, run_h = (max(1, round(width * factor)), max(1, round(height * factor))) if factor != 1.0 else (width, height)
    ctx = Context(scale=scale * factor, width=run_w, height=run_h, sources=tuple(sources or ()))

    kwargs: dict[str, Any] = {}
    for name, arr in zip(alg.inputs, inputs):
        view = arr.view()
        view.flags.writeable = False  # inputs may be cached proxies shared with the GUI
        kwargs[name] = view
    kwargs.update(resolve_params(alg, values, (scale if spatial is None else spatial) * factor))
    kwargs["ctx"] = ctx

    try:
        result = alg.run(**kwargs)
    except Exception as e:
        raise AlgorithmError(f"{alg.name}: {type(e).__name__}: {e}", traceback.format_exc()) from e
    result = validate_output(result, alg, inputs[0] if inputs else None, run_w, run_h)
    if factor != 1.0:
        result = fields.resize(result, width, height)
    return result


# --- picking a colour on the viewer ------------------------------------------------

def sample_colour(arr: np.ndarray, fx: float, fy: float, radius: int = 2) -> tuple[float, float, float] | None:
    """The colour of a stage array at (fx, fy), fractions of its width and height:
    linear, unpremultiplied rgb averaged over the (2·radius+1)² pixels around it
    (weighted by alpha, so transparent pixels don't count). A scalar counts as grey, as
    it would on an image input. None for vectors and labels, or where it's transparent."""
    kind = fields.data_type(arr)
    if kind == "scalar":
        arr = fields.convert(arr, "rgb")
    elif kind not in ("rgb", "rgba"):
        return None
    h, w = arr.shape[:2]
    x, y = min(max(int(fx * w), 0), w - 1), min(max(int(fy * h), 0), h - 1)
    patch = np.asarray(arr[max(y - radius, 0):y + radius + 1, max(x - radius, 0):x + radius + 1], np.float64)
    patch = patch.reshape(-1, patch.shape[-1])
    if patch.shape[1] == 4:
        total = patch[:, 3].sum()
        if total <= 1e-6:
            return None
        rgb = patch[:, :3].sum(axis=0) / total   # premultiplied sums / alpha: straight colour
    else:
        rgb = patch.mean(axis=0)
    return tuple(float(c) for c in rgb)


def apply_pick(alg: Algorithm, colour: tuple[float, float, float], values: dict[str, Any],
               extend: bool) -> dict[str, Any]:
    """The stage's values after picking `colour` (see `sample_colour`): calls the
    algorithm's `pick` with the current values (as stored) and returns all values with
    its changes coerced. `extend` is True for Shift-click."""
    if alg.pick is None:
        raise AlgorithmError(f"{alg.name} has no pick(colour, values, extend)")
    current = {name: spec.coerce(values.get(name, spec.default)) for name, spec in alg.params.items()}
    try:
        changes = alg.pick(colour=tuple(colour), values=dict(current), extend=bool(extend))
    except Exception as e:
        raise AlgorithmError(f"{alg.name} ({alg.path.name}): pick raised {type(e).__name__}: {e}",
                             traceback.format_exc()) from e
    if not isinstance(changes, dict):
        raise AlgorithmError(f"{alg.name}: pick must return a dict of parameter values, got {type(changes).__name__}")
    unknown = set(changes) - set(alg.params)
    if unknown:
        raise AlgorithmError(f"{alg.name}: pick returned unknown parameters {sorted(unknown)}")
    try:
        return current | {name: alg.params[name].coerce(v) for name, v in changes.items()}
    except (ValueError, TypeError) as e:
        raise AlgorithmError(f"{alg.name}: pick returned an invalid value: {e}") from e
