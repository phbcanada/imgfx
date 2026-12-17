import hashlib
import textwrap

import pytest

from imgfx import algorithms
from imgfx.algorithms import Algorithm, LoadError

GOOD = """
NAME = "Soft Screen"
DESCRIPTION = "Screen blend."
INPUTS = ["base", "overlay"]
OUTPUT = "rgba"
PARAMS = {
    "radius":   {"type": "float", "default": 20.0, "min": 0, "max": 500, "spatial": True},
    "count":    {"type": "int",   "default": 3,    "min": 1, "max": 10},
    "enabled":  {"type": "bool",  "default": True},
    "mode":     {"type": "enum",  "default": "a", "options": ["a", "b"]},
}

def run(base, overlay, radius, count, enabled, mode, ctx):
    return base
"""


def write_algo(tmp_path, source, name="algo.py"):
    path = tmp_path / name
    path.write_text(textwrap.dedent(source))
    return path


def load(tmp_path, source):
    return algorithms.load_file(write_algo(tmp_path, source))


def test_good_file_loads(tmp_path):
    path = write_algo(tmp_path, GOOD, "soft_screen.py")
    a = algorithms.load_file(path)
    assert isinstance(a, Algorithm), a
    assert a.id == "soft_screen" and a.name == "Soft Screen" and not a.is_generator
    assert a.inputs == ("base", "overlay") and a.types == ("image", "image") and a.output == "rgba"
    assert a.category == "Other" and a.analysis_size is None and a.live
    assert list(a.params) == ["radius", "count", "enabled", "mode"]
    assert a.params["radius"].spatial and a.params["mode"].options == ("a", "b")
    assert a.defaults() == {"radius": 20.0, "count": 3, "enabled": True, "mode": "a"}
    assert a.file_hash == hashlib.sha256(path.read_bytes()).hexdigest()


def test_generator_with_no_params(tmp_path):
    a = load(tmp_path, 'NAME = "G"\nINPUTS = []\nOUTPUT = "scalar"\ndef run(ctx):\n    pass\n')
    assert isinstance(a, Algorithm) and a.is_generator and a.params == {}


@pytest.mark.parametrize(
    "replace, fragment",
    [
        (('NAME = "Soft Screen"', "NAME = 3"), "NAME must be"),
        (('INPUTS = ["base", "overlay"]', 'INPUTS = ["a", "b", "c", "d"]'), "at most 3"),
        (('INPUTS = ["base", "overlay"]', 'INPUTS = {"base": "image", "overlay": "mask"}'), "INPUTS['overlay'] must be one of"),
        (('INPUTS = ["base", "overlay"]', 'INPUTS = "base"'), "INPUTS must be a list"),
        (('OUTPUT = "rgba"', 'OUTPUT = "rgba"\nCATEGORY = ""'), "CATEGORY must be"),
        (('OUTPUT = "rgba"', 'OUTPUT = "rgba"\nANALYSIS_SIZE = 8'), "ANALYSIS_SIZE must be"),
        (('OUTPUT = "rgba"', 'OUTPUT = "rgba"\nANALYSIS_SIZE = 512.0'), "ANALYSIS_SIZE must be"),
        (('OUTPUT = "rgba"', 'OUTPUT = "rgba"\nLIVE = 0'), "LIVE must be"),
        (('OUTPUT = "rgba"', 'OUTPUT = "rgba"\nALIGNS = "yes"'), "ALIGNS must be"),
        (('INPUTS = ["base", "overlay"]', 'INPUTS = ["base", "base"]'), "distinct"),
        (('OUTPUT = "rgba"', 'OUTPUT = "rgbx"'), "OUTPUT must be"),
        (('"type": "float", "default": 20.0', '"type": "flaot", "default": 20.0'), "type must be"),
        (('"default": 20.0, "min": 0', '"defualt": 20.0, "min": 0'), "unknown keys"),
        (('"default": 20.0, "min": 0', '"default": 600.0, "min": 0'), "outside"),
        (('"default": 3,', '"default": 3.5,'), "must be an int"),
        (('"default": True}', '"default": 1}'), "True or False"),
        (('"default": "a"', '"default": "z"'), "not in options"),
        (('"min": 1, "max": 10', '"min": 10, "max": 1'), "min must be less"),
        (('"type": "bool",  "default": True', '"type": "bool", "default": True, "spatial": True'), "spatial only"),
        (("def run(base, overlay, radius, count, enabled, mode, ctx)", "def run(base, overlay, radius, ctx)"), "missing ['count', 'enabled', 'mode']"),
        (("def run(base, overlay, radius, count, enabled, mode, ctx)", "def run(base, overlay, ctx, **kw)"), "explicitly"),
        (("def run(", "def walk("), "run(...) function is missing"),
    ],
)
def test_validation_errors(tmp_path, replace, fragment):
    old, new = replace
    assert old in GOOD
    result = load(tmp_path, GOOD.replace(old, new))
    assert isinstance(result, LoadError)
    assert fragment in result.message


def test_multiple_errors_reported_together(tmp_path):
    result = load(tmp_path, GOOD.replace('NAME = "Soft Screen"', "NAME = 3").replace('OUTPUT = "rgba"', 'OUTPUT = "x"'))
    assert "NAME" in result.message and "OUTPUT" in result.message


def test_output_same_needs_an_input(tmp_path):
    src = 'NAME = "G"\nINPUTS = []\nOUTPUT = "same"\ndef run(ctx):\n    pass\n'
    assert "needs at least one input" in load(tmp_path, src).message
    assert isinstance(load(tmp_path, src.replace("INPUTS = []", 'INPUTS = ["x"]').replace("run(ctx)", "run(x, ctx)")), Algorithm)


def test_reserved_ctx_name(tmp_path):
    src = 'NAME = "X"\nINPUTS = ["ctx"]\nOUTPUT = "rgb"\ndef run(ctx):\n    pass\n'
    assert "reserved" in load(tmp_path, src).message


def test_syntax_error_is_a_load_error(tmp_path):
    result = load(tmp_path, GOOD + "\ndef broken(:\n")
    assert isinstance(result, LoadError) and "SyntaxError" in result.message


def test_exception_at_import_is_a_load_error_with_traceback(tmp_path):
    result = load(tmp_path, "raise RuntimeError('boom')\n")
    assert isinstance(result, LoadError) and "boom" in result.message
    assert "Traceback" in result.details


def test_discover_sorts_and_skips_private_files(tmp_path):
    write_algo(tmp_path, GOOD.replace("Soft Screen", "Zeta"), "z.py")
    write_algo(tmp_path, GOOD.replace("Soft Screen", "alpha"), "y.py")
    write_algo(tmp_path, "raise ImportError('nope')", "broken.py")
    write_algo(tmp_path, "this is not python", "_helper.py")
    found = algorithms.discover(tmp_path)
    assert [r.name if isinstance(r, Algorithm) else r.id for r in found] == ["alpha", "broken", "Zeta"]


def test_reload_picks_up_changes(tmp_path):
    path = write_algo(tmp_path, GOOD, "s.py")
    first = algorithms.load_file(path)
    path.write_text(textwrap.dedent(GOOD).replace("Soft Screen", "Changed"))
    second = algorithms.load_file(path)
    assert second.name == "Changed" and second.file_hash != first.file_hash


@pytest.mark.parametrize(
    "spec, value, expected",
    [
        ({"type": "float", "default": 0.0, "min": -1, "max": 1}, 5, 1.0),
        ({"type": "int", "default": 0, "min": -100, "max": 100}, 12.6, 13),
        ({"type": "int", "default": 0}, -1e6, -1000000),
        ({"type": "bool", "default": False}, 1, True),
        ({"type": "enum", "default": "a", "options": ["a", "b"]}, "b", "b"),
    ],
)
def test_param_coerce(spec, value, expected):
    p = algorithms._parse_param("p", spec, errors := [])
    assert not errors
    result = p.coerce(value)
    assert result == expected and type(result) is type(expected)


def test_enum_coerce_rejects_unknown():
    p = algorithms._parse_param("p", {"type": "enum", "default": "a", "options": ["a"]}, [])
    with pytest.raises(ValueError):
        p.coerce("b")


def test_repo_algorithms_all_load():
    for r in algorithms.discover():
        assert isinstance(r, Algorithm), f"{r.path.name}: {r.message}"


def test_default_for_selects_a_default_by_source_kind(tmp_path):
    src = GOOD.replace('"mode":     {"type": "enum",  "default": "a", "options": ["a", "b"]},',
                       '"mode":     {"type": "enum",  "default": "a", "options": ["a", "b"], "default_for": {"display": "b"}},')
    alg = load(tmp_path, src)
    assert isinstance(alg, Algorithm), getattr(alg, "message", alg)
    assert alg.defaults()["mode"] == "a"
    assert alg.defaults("scene")["mode"] == "a"
    assert alg.defaults("display")["mode"] == "b"


@pytest.mark.parametrize(
    "default_for, fragment",
    [
        ('{"jpeg": "b"}', "keys must be in"),
        ('{"display": "z"}', "default_for['display']: default 'z' is not in options"),
        ('["b"]', "default_for must be a dict"),
    ],
)
def test_default_for_is_validated(tmp_path, default_for, fragment):
    src = GOOD.replace('"options": ["a", "b"]},', f'"options": ["a", "b"], "default_for": {default_for}}},')
    result = load(tmp_path, src)
    assert isinstance(result, LoadError) and fragment in result.message, getattr(result, "message", result)


def test_typed_inputs_and_new_declarations(tmp_path):
    a = load(tmp_path, """
NAME = "Displace"
CATEGORY = "Distort"
ANALYSIS_SIZE = 1024
LIVE = False
INPUTS = {"image": "image", "field": "vector", "mask": "scalar"}
OUTPUT = "same"
def run(image, field, mask, ctx):
    return image
""")
    assert isinstance(a, Algorithm), a
    assert a.inputs == ("image", "field", "mask") and a.types == ("image", "vector", "scalar")
    assert a.category == "Distort" and a.analysis_size == 1024 and a.live is False


@pytest.mark.parametrize("output", ["vector", "labels"])
def test_field_outputs_are_accepted(tmp_path, output):
    a = load(tmp_path, f'NAME = "F"\nINPUTS = {{"x": "any"}}\nOUTPUT = "{output}"\ndef run(x, ctx):\n    pass\n')
    assert isinstance(a, Algorithm) and a.output == output


def test_output_same_needs_a_typed_first_input(tmp_path):
    a = load(tmp_path, 'NAME = "F"\nINPUTS = {"x": "any"}\nOUTPUT = "same"\ndef run(x, ctx):\n    pass\n')
    assert isinstance(a, LoadError) and "typed first input" in a.message


def test_seed_params(tmp_path):
    src = GOOD.replace('"type": "bool",  "default": True', '"type": "seed", "default": 7')
    a = load(tmp_path, src)
    assert isinstance(a, Algorithm), a
    spec = a.params["enabled"]
    assert spec.type == "seed" and spec.default == 7
    assert spec.coerce(12.4) == 12 and spec.coerce(-5) == 0 and spec.coerce(2**40) == algorithms.SEED_MAX


@pytest.mark.parametrize("spec", [
    '"type": "seed", "default": -1',
    '"type": "seed", "default": 1.5',
    '"type": "seed", "default": 1, "min": 0',
    '"type": "seed", "default": 1, "spatial": True',
])
def test_bad_seed_params(tmp_path, spec):
    result = load(tmp_path, GOOD.replace('"type": "bool",  "default": True', spec))
    assert isinstance(result, LoadError)


def test_color_params(tmp_path):
    src = GOOD.replace('"type": "bool",  "default": True',
                       '"type": "color", "default": [1, 0.5, 0], "default_for": {"display": [0, 0, 1]}')
    a = load(tmp_path, src)
    assert isinstance(a, Algorithm), a
    spec = a.params["enabled"]
    assert spec.type == "color" and spec.default == (1.0, 0.5, 0.0)
    assert spec.default_given("display") == (0.0, 0.0, 1.0)
    # JSON brings values back as lists; coerce makes them tuples and clamps to 0..1.
    assert spec.coerce([2, -1, 0.25]) == (1.0, 0.0, 0.25)
    with pytest.raises(ValueError):
        spec.coerce([1, 1])
    hash(spec)


@pytest.mark.parametrize("spec", [
    '"type": "color", "default": [1, 1]',
    '"type": "color", "default": [1, 1, 2]',
    '"type": "color", "default": "#ff8000"',
    '"type": "color", "default": [1, 1, 1], "min": 0',
    '"type": "color", "default": [1, 1, 1], "spatial": True',
    '"type": "color", "default": [1, 1, 1], "default_for": {"scene": 5}',
])
def test_bad_color_params(tmp_path, spec):
    result = load(tmp_path, GOOD.replace('"type": "bool",  "default": True', spec))
    assert isinstance(result, LoadError)


def test_range_params(tmp_path):
    src = GOOD.replace('"type": "bool",  "default": True',
                       '"type": "range", "default": [0.2, 0.8], "min": 0, "max": 1, "step": 0.01')
    a = load(tmp_path, src)
    assert isinstance(a, Algorithm), a
    spec = a.params["enabled"]
    assert spec.type == "range" and spec.default == (0.2, 0.8)
    # JSON brings values back as lists; coerce makes them tuples, clamps and orders them.
    assert spec.coerce([0.3, 0.6]) == (0.3, 0.6)
    assert spec.coerce([1.5, -1]) == (0.0, 1.0)
    assert spec.coerce((0.7, 0.4)) == (0.4, 0.7)
    with pytest.raises(ValueError):
        spec.coerce([0.5])
    hash(spec)


@pytest.mark.parametrize("spec", [
    '"type": "range", "default": [0, 1]',                              # no min/max
    '"type": "range", "default": [0.5], "min": 0, "max": 1',
    '"type": "range", "default": [0.8, 0.2], "min": 0, "max": 1',      # low above high
    '"type": "range", "default": [0, 2], "min": 0, "max": 1',          # outside min..max
    '"type": "range", "default": 0.5, "min": 0, "max": 1',
    '"type": "range", "default": [0, 1], "min": 1, "max": 0',
    '"type": "range", "default": [0, 1], "min": 0, "max": 1, "options": ["a"]',
])
def test_bad_range_params(tmp_path, spec):
    result = load(tmp_path, GOOD.replace('"type": "bool",  "default": True', spec))
    assert isinstance(result, LoadError)


def test_pick_hook(tmp_path):
    a = load(tmp_path, GOOD + "\ndef pick(colour, values, extend):\n    return {}\n")
    assert isinstance(a, Algorithm), a
    assert callable(a.pick)
    assert load(tmp_path, GOOD).pick is None


@pytest.mark.parametrize("extra", [
    "pick = 3\n",
    "def pick(colour, values):\n    return {}\n",
    "def pick(values, colour, extend):\n    return {}\n",
])
def test_bad_pick_hooks(tmp_path, extra):
    assert isinstance(load(tmp_path, GOOD + "\n" + extra), LoadError)


def test_pick_needs_an_image_first_input(tmp_path):
    src = ('NAME = "M"\nINPUTS = {"mask": "scalar"}\nOUTPUT = "scalar"\n'
           "def run(mask, ctx):\n    return mask\ndef pick(colour, values, extend):\n    return {}\n")
    result = load(tmp_path, src)
    assert isinstance(result, LoadError) and "pick needs a first input" in result.message


TYPED = 'NAME = "T"\nINPUTS = {{"a": {inputs}}}\nOUTPUT = {output}\ndef run(a, ctx):\n    pass\n'


def test_lists_of_types(tmp_path):
    a = load(tmp_path, TYPED.format(inputs='["image", "scalar"]', output='["rgba", "scalar"]'))
    assert isinstance(a, Algorithm), a
    assert a.types == ("image|scalar",) and a.output == "rgba|scalar"


@pytest.mark.parametrize("inputs, output, fragment", [
    ('["image"]', '"rgb"', "two or more"),
    ('["image", "image"]', '"rgb"', "two or more"),
    ('["image", "any"]', '"rgb"', "can't be in a list"),
    ('["image", "nope"]', '"rgb"', "can't be in a list"),
    ('"image"', '["rgb", "same"]', "can't be in a list"),
    ('"image"', '["rgb", "image"]', "can't be in a list"),
    ('"image"', '42', "OUTPUT must be"),
])
def test_bad_lists_of_types(tmp_path, inputs, output, fragment):
    result = load(tmp_path, TYPED.format(inputs=inputs, output=output))
    assert isinstance(result, LoadError) and fragment in result.message, getattr(result, "message", result)


def test_point_params(tmp_path):
    a = load(tmp_path, GOOD.replace('"type": "bool",  "default": True', '"type": "point", "default": [0.5, 0.25]'))
    assert isinstance(a, Algorithm), a
    spec = a.params["enabled"]
    assert spec.type == "point" and spec.default == (0.5, 0.25)
    assert (spec.min, spec.max) == (-0.5, 1.5)            # a little off the canvas by default
    assert spec.coerce([0.1, 0.9]) == (0.1, 0.9) and spec.coerce((-3, 9)) == (-0.5, 1.5)
    with pytest.raises(ValueError):
        spec.coerce([0.5])
    hash(spec)


def test_angle_params_wrap_a_full_turn_and_clamp_part_of_one(tmp_path):
    a = load(tmp_path, GOOD.replace('"type": "bool",  "default": True', '"type": "angle", "default": 30'))
    assert isinstance(a, Algorithm), a
    spec = a.params["enabled"]
    assert (spec.min, spec.max, spec.default) == (-180.0, 180.0, 30.0) and spec.full_turn
    assert spec.coerce(190) == pytest.approx(-170) and spec.coerce(-540) == pytest.approx(-180)
    assert spec.coerce(180) == 180 and spec.coerce(-180) == -180   # both ends kept as they are
    half = load(tmp_path, GOOD.replace('"type": "bool",  "default": True',
                                       '"type": "angle", "default": 0, "min": -90, "max": 90')).params["enabled"]
    assert not half.full_turn and half.coerce(120) == 90 and half.coerce(-100) == -90


@pytest.mark.parametrize("spec", [
    '"type": "point", "default": 0.5',
    '"type": "point", "default": [0.5, 2]',                            # outside the default bounds
    '"type": "point", "default": [0.5, 0.5], "spatial": True',
    '"type": "angle", "default": [0]',
    '"type": "angle", "default": 0, "min": 0, "max": 720',             # more than a turn
    '"type": "angle", "default": 200',                                 # outside -180..180
    '"type": "angle", "default": 0, "options": ["a"]',
])
def test_bad_point_and_angle_params(tmp_path, spec):
    result = load(tmp_path, GOOD.replace('"type": "bool",  "default": True', spec))
    assert isinstance(result, LoadError)


def test_category_order_puts_generate_extract_field_distort_first():
    from imgfx.algorithms import category_order
    got = category_order(["Other", "Mask", "Distort", "Finishing", "Segments", "Field", "Merge", "Extract",
                          "Generate", "Zebra", "Mask"])
    assert got == ["Generate", "Extract", "Field", "Distort", "Mask", "Merge", "Segments", "Zebra", "Finishing",
                   "Other"]
