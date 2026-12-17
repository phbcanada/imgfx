"""Algorithm loader and validation.

Each file in `algorithms/` declares NAME, INPUTS, OUTPUT, PARAMS and `run`, and
optionally DESCRIPTION, CATEGORY, ANALYSIS_SIZE, LIVE and ALIGNS (see CLAUDE.md). `load_file` returns either a validated `Algorithm` or a
`LoadError`; it never raises, so one broken file can't take down the app.
"""

from __future__ import annotations

import hashlib
import inspect
import logging
import os
import sys
import traceback
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger(__name__)

# Array types that flow between stages (see CLAUDE.md, "Data types").
DATA_TYPES = ("rgb", "rgba", "scalar", "vector", "labels")
# What an input accepts: a data type, "image" (rgb or rgba) or "any".
INPUT_TYPES = (*DATA_TYPES, "image", "any")
# "same": the result has the same layout as the first input.
OUTPUT_TYPES = (*DATA_TYPES, "same")
MAX_INPUTS = 3
# Separates the choices when an input accepts several types, or OUTPUT may be one of
# several (written as lists in algorithm files): "image|scalar".
TYPE_SEP = "|"
DEFAULT_CATEGORY = "Other"
# Menu order of CATEGORY: these first, in this order, then the rest alphabetically, then LAST.
FIRST_CATEGORIES = ("Generate", "Extract", "Field", "Distort")
LAST_CATEGORIES = ("Finishing", DEFAULT_CATEGORY)


def category_order(categories) -> list[str]:
    """Categories in menu order: FIRST_CATEGORIES, the others alphabetically, LAST_CATEGORIES."""
    def key(c: str):
        if c in FIRST_CATEGORIES:
            return (0, FIRST_CATEGORIES.index(c), "")
        if c in LAST_CATEGORIES:
            return (2, LAST_CATEGORIES.index(c), "")
        return (1, 0, c.lower())
    return sorted(set(categories), key=key)
PARAM_TYPES = ("float", "int", "bool", "enum", "seed", "color", "range", "point", "angle")
# Bounds when a point or angle declares none: points may lie a little off the canvas
# (fractions of its width and height), angles go once round (degrees).
POINT_BOUNDS = (-0.5, 1.5)
ANGLE_BOUNDS = (-180.0, 180.0)
# In the contract but not implemented until an algorithm needs them.
DEFERRED_PARAM_TYPES: tuple[str, ...] = ()
# A seed is a whole number in this range (fits NumPy's and OpenCV's seeds).
SEED_MAX = 2**31 - 1
_PARAM_KEYS = {"type", "default", "default_for", "min", "max", "step", "options", "spatial", "label"}
# Kinds of first input a parameter can have its own default for (see ParamSpec.default_for).
SOURCE_KINDS = ("display", "scene")


@dataclass(frozen=True)
class ParamSpec:
    name: str
    type: str
    default: Any
    min: float | None = None
    max: float | None = None
    step: float | None = None
    options: tuple[str, ...] = ()
    spatial: bool = False
    label: str = ""
    # Defaults that depend on the first input: ((kind, value), ...) with kind "display"
    # (an already-rendered image such as a JPEG) or "scene" (raw or linear float data).
    default_for: tuple[tuple[str, Any], ...] = ()

    def default_given(self, referred: str | None) -> Any:
        """The default for a first input of this kind (`default` if none is declared)."""
        return dict(self.default_for).get(referred, self.default)

    @property
    def full_turn(self) -> bool:
        """An angle whose bounds span a whole turn (so it wraps rather than clamps)."""
        return self.type == "angle" and self.max - self.min >= 360.0 - 1e-9

    @property
    def display_label(self) -> str:
        return self.label or self.name.replace("_", " ").capitalize()

    def coerce(self, value: Any) -> Any:
        """Convert a value to this parameter's type, clamping numbers to min/max."""
        if self.type == "bool":
            return bool(value)
        if self.type == "enum":
            if value not in self.options:
                raise ValueError(f"{self.name}: {value!r} is not one of {list(self.options)}")
            return value
        if self.type == "seed":
            return min(max(int(round(value)), 0), SEED_MAX)
        if self.type == "color":
            # sRGB-encoded r, g, b in 0..1, as a colour picker shows them (a tuple, so JSON
            # lists and GUI values compare and hash alike).
            if len(value) != 3:
                raise ValueError(f"{self.name}: a color needs 3 numbers, got {value!r}")
            return tuple(min(max(float(c), 0.0), 1.0) for c in value)
        if self.type == "point":
            # (x, y) as fractions of the canvas, x right, y down (a tuple, like color).
            if isinstance(value, (str, bytes)) or len(value) != 2:
                raise ValueError(f"{self.name}: a point needs 2 numbers, got {value!r}")
            return tuple(min(max(float(v), float(self.min)), float(self.max)) for v in value)
        if self.type == "angle":
            # Degrees. Outside a full turn's bounds a value wraps round (190 becomes -170
            # in -180..180; both ends are kept as they are); a part of one is clamped.
            v = float(value)
            if self.full_turn and not self.min <= v <= self.max:
                return float(self.min + (v - self.min) % 360.0)
            return min(max(v, float(self.min)), float(self.max))
        if self.type == "range":
            # (low, high) floats within min..max, low never above high (a tuple, like color).
            if isinstance(value, (str, bytes)) or len(value) != 2:
                raise ValueError(f"{self.name}: a range needs 2 numbers, got {value!r}")
            lo, hi = sorted(min(max(float(v), float(self.min)), float(self.max)) for v in value)
            return (lo, hi)
        v = float(value) if self.type == "float" else int(round(value))
        if self.min is not None:
            v = max(v, type(v)(self.min))
        if self.max is not None:
            v = min(v, type(v)(self.max))
        return v


@dataclass(frozen=True)
class Algorithm:
    id: str                      # file stem, stable across reloads
    path: Path
    name: str
    description: str
    inputs: tuple[str, ...]      # input names, in order
    output: str
    params: dict[str, ParamSpec] = field(hash=False)
    run: Callable = field(hash=False, compare=False)
    file_hash: str = ""          # sha256 of the source that was executed
    input_types: tuple[str, ...] = ()  # one per input (see INPUT_TYPES); empty means all "image"
    category: str = DEFAULT_CATEGORY   # group in the "add stage" menu
    analysis_size: int | None = None   # run at most this long side, then resize to the canvas
    live: bool = True                  # False: too slow to re-run on every change; run on demand
    aligns: bool = False               # True: receives inputs at their own size and fits them itself
    # Optional pick(colour, values, extend) -> {param: value}: what a colour picked on the
    # viewer (from the first input) does to the parameters; see CLAUDE.md.
    pick: Callable | None = field(default=None, hash=False, compare=False)

    @property
    def types(self) -> tuple[str, ...]:
        """The accepted type of each input."""
        return self.input_types or ("image",) * len(self.inputs)

    @property
    def is_generator(self) -> bool:
        return not self.inputs

    def defaults(self, referred: str | None = None) -> dict[str, Any]:
        """Default values; `referred` (the first input's kind) selects any `default_for`."""
        return {name: p.default_given(referred) for name, p in self.params.items()}


@dataclass(frozen=True)
class LoadError:
    id: str
    path: Path
    message: str
    details: str = ""            # traceback, if the file raised


# --- validation --------------------------------------------------------------

def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _parse_param(name: str, spec: Any, errors: list[str]) -> ParamSpec | None:
    where = f"PARAMS[{name!r}]"
    if not isinstance(spec, dict):
        errors.append(f"{where} must be a dict")
        return None
    unknown = set(spec) - _PARAM_KEYS
    if unknown:
        errors.append(f"{where} has unknown keys {sorted(unknown)} (allowed: {sorted(_PARAM_KEYS)})")
    ptype = spec.get("type")
    if ptype in DEFERRED_PARAM_TYPES:
        errors.append(f"{where}: type {ptype!r} is not supported yet")
        return None
    if ptype not in PARAM_TYPES:
        errors.append(f"{where}: type must be one of {list(PARAM_TYPES)}, got {ptype!r}")
        return None
    if "default" not in spec:
        errors.append(f"{where} has no default")
        return None

    n_before = len(errors)
    default = spec["default"]
    lo, hi, step = spec.get("min"), spec.get("max"), spec.get("step")
    options: tuple[str, ...] = ()
    spatial = spec.get("spatial", False)
    label = spec.get("label", "")

    if ptype == "range":
        if not (isinstance(default, (list, tuple)) and len(default) == 2 and all(_is_number(v) for v in default)):
            errors.append(f"{where}: default must be 2 numbers [low, high]")
        for key, v in (("min", lo), ("max", hi), ("step", step)):
            if v is not None and not _is_number(v):
                errors.append(f"{where}: {key} must be a number")
        if lo is None or hi is None:
            errors.append(f"{where}: a range needs min and max")
        if len(errors) == n_before:
            if lo >= hi:
                errors.append(f"{where}: min must be less than max")
            elif not lo <= default[0] <= default[1] <= hi:
                errors.append(f"{where}: default {list(default)} must be low <= high within [{lo}, {hi}]")
            if step is not None and step <= 0:
                errors.append(f"{where}: step must be positive")
        if len(errors) == n_before:
            default = (float(default[0]), float(default[1]))
    elif ptype in ("point", "angle"):
        if ptype == "point" and not (isinstance(default, (list, tuple)) and len(default) == 2
                                     and all(_is_number(v) for v in default)):
            errors.append(f"{where}: default must be 2 numbers [x, y] (fractions of the canvas)")
        if ptype == "angle" and not _is_number(default):
            errors.append(f"{where}: default must be a number (degrees)")
        for key, v in (("min", lo), ("max", hi), ("step", step)):
            if v is not None and not _is_number(v):
                errors.append(f"{where}: {key} must be a number")
        if spatial:
            errors.append(f"{where}: spatial only applies to float, int and range")
        if len(errors) == n_before:
            dlo, dhi = POINT_BOUNDS if ptype == "point" else ANGLE_BOUNDS
            lo = float(dlo if lo is None else lo)
            hi = float(dhi if hi is None else hi)
            if lo >= hi:
                errors.append(f"{where}: min must be less than max")
            elif ptype == "angle" and hi - lo > 360:
                errors.append(f"{where}: an angle's min and max span at most 360 degrees")
            elif ptype == "point" and not all(lo <= v <= hi for v in default):
                errors.append(f"{where}: default {list(default)} is outside [{lo}, {hi}]")
            elif ptype == "angle" and not lo <= default <= hi:
                errors.append(f"{where}: default {default} is outside [{lo}, {hi}]")
            if step is not None and step <= 0:
                errors.append(f"{where}: step must be positive")
        if len(errors) == n_before:
            default = (float(default[0]), float(default[1])) if ptype == "point" else float(default)
    elif ptype in ("float", "int"):
        if ptype == "float" and not _is_number(default):
            errors.append(f"{where}: default must be a number")
        if ptype == "int" and not (isinstance(default, int) and not isinstance(default, bool)):
            errors.append(f"{where}: default must be an int")
        for key, v in (("min", lo), ("max", hi), ("step", step)):
            if v is not None and not _is_number(v):
                errors.append(f"{where}: {key} must be a number")
        if len(errors) == n_before:
            if lo is not None and hi is not None and lo >= hi:
                errors.append(f"{where}: min must be less than max")
            if lo is not None and default < lo or hi is not None and default > hi:
                errors.append(f"{where}: default {default} is outside [{lo}, {hi}]")
            if step is not None and step <= 0:
                errors.append(f"{where}: step must be positive")
    else:
        for key in ("min", "max", "step"):
            if key in spec:
                errors.append(f"{where}: {key} only applies to float, int, range, point and angle")
        if spatial:
            errors.append(f"{where}: spatial only applies to float, int and range")

    if ptype == "seed" and not (isinstance(default, int) and not isinstance(default, bool) and 0 <= default <= SEED_MAX):
        errors.append(f"{where}: default must be a whole number from 0 to {SEED_MAX}")
    if ptype == "color" and not (isinstance(default, (list, tuple)) and len(default) == 3
                                 and all(_is_number(c) and 0 <= c <= 1 for c in default)):
        errors.append(f"{where}: default must be 3 numbers from 0 to 1 (sRGB-encoded r, g, b)")
    elif ptype == "color":
        default = tuple(float(c) for c in default)
    if ptype == "bool" and not isinstance(default, bool):
        errors.append(f"{where}: default must be True or False")
    if ptype == "enum":
        raw = spec.get("options")
        if not isinstance(raw, (list, tuple)) or not raw or not all(isinstance(o, str) for o in raw):
            errors.append(f"{where}: options must be a non-empty list of strings")
        elif len(set(raw)) != len(raw):
            errors.append(f"{where}: options contain duplicates")
        else:
            options = tuple(raw)
            if default not in options:
                errors.append(f"{where}: default {default!r} is not in options")
    elif "options" in spec:
        errors.append(f"{where}: options only applies to enum")
    if not isinstance(spatial, bool):
        errors.append(f"{where}: spatial must be True or False")
    if not isinstance(label, str):
        errors.append(f"{where}: label must be a string")

    default_for = ()
    raw_for = spec.get("default_for", {})
    if not isinstance(raw_for, dict):
        errors.append(f"{where}: default_for must be a dict like {{\"display\": ..., \"scene\": ...}}")
    else:
        for kind, value in raw_for.items():
            if kind not in SOURCE_KINDS:
                errors.append(f"{where}: default_for keys must be in {list(SOURCE_KINDS)}, got {kind!r}")
                continue
            # Check each value exactly as a default would be checked.
            sub = {k: v for k, v in spec.items() if k != "default_for"} | {"default": value}
            sub_errors: list[str] = []
            _parse_param(name, sub, sub_errors)
            errors.extend(e.replace(where, f"{where}.default_for[{kind!r}]", 1) for e in sub_errors)
        default_for = tuple(sorted((k, tuple(float(x) for x in v) if ptype in ("color", "range", "point") and isinstance(v, (list, tuple)) else v) for k, v in raw_for.items()))

    if len(errors) != n_before:
        return None
    return ParamSpec(name, ptype, default, lo, hi, step, options, spatial, label, default_for)


def _parse_types(where: str, raw: Any, allowed: tuple[str, ...], errors: list[str]) -> str:
    """One type, or a list of two or more (stored joined by TYPE_SEP)."""
    if isinstance(raw, str):
        if raw not in allowed:
            errors.append(f"{where} must be one of {list(allowed)}, got {raw!r}")
        return raw
    if isinstance(raw, (list, tuple)):
        if len(raw) < 2 or not all(isinstance(t, str) for t in raw) or len(set(raw)) != len(raw):
            errors.append(f"{where}: a list of types needs two or more different type names, got {raw!r}")
            return ""
        bad = [t for t in raw if t not in allowed or t == "any"]
        if bad:
            errors.append(f"{where}: {bad} can't be in a list of types (allowed: {[t for t in allowed if t != 'any']})")
        return TYPE_SEP.join(raw)
    errors.append(f"{where} must be a type name or a list of them, got {raw!r}")
    return ""


def _validate(module: types.ModuleType, errors: list[str]) -> dict[str, Any]:
    ns = vars(module)
    name = ns.get("NAME")
    if not isinstance(name, str) or not name.strip():
        errors.append("NAME must be a non-empty string")
    description = ns.get("DESCRIPTION", "")
    if not isinstance(description, str):
        errors.append("DESCRIPTION must be a string")

    raw_inputs = ns.get("INPUTS")
    inputs: list[str] = []
    input_types: list[str] = []
    if isinstance(raw_inputs, dict):
        inputs = list(raw_inputs)
        for n, t in raw_inputs.items():
            input_types.append(_parse_types(f"INPUTS[{n!r}]", t, INPUT_TYPES, errors))
    elif isinstance(raw_inputs, (list, tuple)):
        inputs, input_types = list(raw_inputs), ["image"] * len(raw_inputs)
    else:
        errors.append("INPUTS must be a list of names or a dict of name: type")
    if not all(isinstance(i, str) for i in inputs):
        errors.append("INPUTS names must be strings")
        inputs, input_types = [], []
    elif len(inputs) > MAX_INPUTS:
        errors.append(f"INPUTS can have at most {MAX_INPUTS} names, got {len(inputs)}")
    elif len(set(inputs)) != len(inputs):
        errors.append("INPUTS names must be distinct")

    raw_output = ns.get("OUTPUT")
    output = raw_output
    if isinstance(raw_output, (list, tuple)):
        output = _parse_types("OUTPUT", raw_output, DATA_TYPES, errors)
    elif raw_output not in OUTPUT_TYPES:
        errors.append(f"OUTPUT must be one of {list(OUTPUT_TYPES)}, or a list of data types, got {raw_output!r}")
    elif output == "same" and not inputs:
        errors.append(f'OUTPUT "same" needs at least one input; generators must declare one of {list(DATA_TYPES)}')
    elif output == "same" and input_types and "any" in input_types[0].split(TYPE_SEP):
        errors.append('OUTPUT "same" needs a typed first input, not "any"')

    category = ns.get("CATEGORY", DEFAULT_CATEGORY)
    if not isinstance(category, str) or not category.strip():
        errors.append("CATEGORY must be a non-empty string")
    analysis_size = ns.get("ANALYSIS_SIZE")
    if analysis_size is not None and (not isinstance(analysis_size, int) or isinstance(analysis_size, bool) or analysis_size < 16):
        errors.append(f"ANALYSIS_SIZE must be a whole number of pixels, at least 16, got {analysis_size!r}")
    live = ns.get("LIVE", True)
    if not isinstance(live, bool):
        errors.append(f"LIVE must be True or False, got {live!r}")
    aligns = ns.get("ALIGNS", False)
    if not isinstance(aligns, bool):
        errors.append(f"ALIGNS must be True or False, got {aligns!r}")

    raw_params = ns.get("PARAMS", {})
    params: dict[str, ParamSpec] = {}
    if not isinstance(raw_params, dict):
        errors.append("PARAMS must be a dict")
    else:
        for pname, spec in raw_params.items():
            p = _parse_param(pname, spec, errors)
            if p is not None:
                params[pname] = p

    for n in [*inputs, *(raw_params if isinstance(raw_params, dict) else {})]:
        if not isinstance(n, str) or not n.isidentifier():
            errors.append(f"{n!r} is not a valid Python identifier")
        elif n == "ctx":
            errors.append("'ctx' is reserved and cannot be an input or parameter name")
    clash = set(inputs) & set(raw_params if isinstance(raw_params, dict) else {})
    if clash:
        errors.append(f"names used as both input and parameter: {sorted(clash)}")

    run = ns.get("run")
    if not callable(run):
        errors.append("run(...) function is missing")
    else:
        sig = inspect.signature(run)
        kinds = {p.kind for p in sig.parameters.values()}
        if inspect.Parameter.VAR_POSITIONAL in kinds or inspect.Parameter.VAR_KEYWORD in kinds:
            errors.append("run must list its arguments explicitly (no *args or **kwargs)")
        expected = {*inputs, *(raw_params if isinstance(raw_params, dict) else {}), "ctx"}
        actual = set(sig.parameters)
        if actual != expected:
            missing, extra = sorted(expected - actual), sorted(actual - expected)
            parts = [f"missing {missing}" if missing else "", f"unexpected {extra}" if extra else ""]
            errors.append("run arguments must be the INPUTS, the PARAMS and ctx: " + "; ".join(p for p in parts if p))

    pick = ns.get("pick")
    if pick is not None:
        if not callable(pick):
            errors.append("pick must be a function pick(colour, values, extend)")
        else:
            names = list(inspect.signature(pick).parameters)
            if names != ["colour", "values", "extend"]:
                errors.append(f"pick must take exactly (colour, values, extend), got ({', '.join(names)})")
        first = input_types[0].split(TYPE_SEP) if input_types else []
        if not any(t in ("image", "rgb", "rgba", "any") for t in first):
            errors.append("pick needs a first input that takes an image (the colour is picked from it)")

    return dict(
        name=name, description=description, inputs=tuple(inputs), output=output, params=params, run=run,
        input_types=tuple(input_types), category=category, analysis_size=analysis_size, live=live,
        aligns=aligns, pick=pick,
    )


# --- loading -----------------------------------------------------------------

def load_file(path: str | Path) -> Algorithm | LoadError:
    path = Path(path)
    algo_id = path.stem
    try:
        source = path.read_bytes()
    except OSError as e:
        return LoadError(algo_id, path, f"Cannot read file: {e.strerror}")
    file_hash = hashlib.sha256(source).hexdigest()

    # Execute exactly the bytes we hashed. Registering in sys.modules lets
    # dataclasses, pickling etc. work inside algorithm files.
    module_name = f"imgfx_algorithm_{algo_id}"
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    sys.modules[module_name] = module
    try:
        exec(compile(source, str(path), "exec"), module.__dict__)
    except Exception as e:
        sys.modules.pop(module_name, None)
        return LoadError(algo_id, path, f"{type(e).__name__}: {e}", traceback.format_exc())

    errors: list[str] = []
    fields = _validate(module, errors)
    if errors:
        return LoadError(algo_id, path, "\n".join(errors))
    return Algorithm(id=algo_id, path=path, file_hash=file_hash, **fields)


def default_algorithms_dir() -> Path:
    env = os.environ.get("IMGFX_ALGORITHMS_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "algorithms"


def discover(directory: Path | None = None) -> list[Algorithm | LoadError]:
    """Load every algorithm file in the directory, sorted by display name."""
    directory = directory or default_algorithms_dir()
    results = [load_file(p) for p in sorted(directory.glob("*.py")) if not p.name.startswith("_")]
    for r in results:
        if isinstance(r, LoadError):
            log.error("Algorithm %s failed to load:\n%s", r.path.name, r.details or r.message)
    return sorted(results, key=lambda r: (r.name if isinstance(r, Algorithm) else r.id).lower())
