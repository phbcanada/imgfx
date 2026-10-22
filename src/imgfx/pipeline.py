"""Sources, operator and canvas; evaluation.

`evaluate` calls one algorithm on its inputs at a given scale: it resolves
parameters (scaling spatial ones), builds `ctx`, protects the inputs from
modification, and checks that the result matches the declared OUTPUT.
"""

from __future__ import annotations

import logging
import traceback
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from imgfx import color
from imgfx.algorithms import Algorithm

log = logging.getLogger(__name__)

_OUTPUT_CHANNELS = {"rgb": 3, "rgba": 4, "scalar": None}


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


def resolve_params(alg: Algorithm, values: dict[str, Any], scale: float) -> dict[str, Any]:
    """Coerce values (falling back to defaults) and scale spatial parameters."""
    resolved = {}
    for name, spec in alg.params.items():
        v = spec.coerce(values.get(name, spec.default))
        if spec.spatial:
            v = v * scale if spec.type == "float" else int(round(v * scale))
        resolved[name] = v
    return resolved


def validate_output(result: Any, alg: Algorithm, first_input: np.ndarray) -> np.ndarray:
    """Check `result` against OUTPUT. The canvas is the first input's size."""
    height, width = first_input.shape[:2]
    where = f"{alg.name} ({alg.path.name})"
    if not isinstance(result, np.ndarray):
        raise AlgorithmError(f"{where}: run returned {type(result).__name__}, expected a NumPy array")
    if not np.issubdtype(result.dtype, np.floating):
        raise AlgorithmError(f"{where}: run returned dtype {result.dtype}, expected float32")
    if alg.output == "same":
        expected = (height, width, *first_input.shape[2:])
    else:
        channels = _OUTPUT_CHANNELS[alg.output]
        expected = (height, width) if channels is None else (height, width, channels)
    if result.shape != expected:
        raise AlgorithmError(f"{where}: OUTPUT is {alg.output!r}, so expected shape {expected}, got {result.shape}")
    if result.dtype != np.float32:
        log.debug("%s returned %s; converting to float32", where, result.dtype)
        result = result.astype(np.float32)
    bad = np.count_nonzero(~np.isfinite(result))
    if bad:
        log.warning("%s: result has %d NaN or infinite values", where, bad)
    return result


def evaluate(
    alg: Algorithm,
    inputs: list[np.ndarray],
    values: dict[str, Any],
    scale: float,
    sources: list[SourceInfo] | None = None,
) -> np.ndarray:
    """Run `alg` on `inputs`. The canvas is the size of the first input.

    `sources` describes the inputs (see SourceInfo) and reaches the algorithm as ctx.sources.
    """
    if len(inputs) != len(alg.inputs):
        raise AlgorithmError(f"{alg.name} needs {len(alg.inputs)} input(s), got {len(inputs)}")
    if not inputs:
        raise AlgorithmError(f"{alg.name} is a generator; generators arrive in milestone 5")
    height, width = inputs[0].shape[:2]
    ctx = Context(scale=scale, width=width, height=height, sources=tuple(sources or ()))

    kwargs: dict[str, Any] = {}
    for name, arr in zip(alg.inputs, inputs):
        view = arr.view()
        view.flags.writeable = False  # inputs may be cached proxies shared with the GUI
        kwargs[name] = view
    kwargs.update(resolve_params(alg, values, scale))
    kwargs["ctx"] = ctx

    try:
        result = alg.run(**kwargs)
    except Exception as e:
        raise AlgorithmError(f"{alg.name}: {type(e).__name__}: {e}", traceback.format_exc()) from e
    return validate_output(result, alg, inputs[0])
