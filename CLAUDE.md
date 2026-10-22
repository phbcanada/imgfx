# CLAUDE.md

## Project summary

An experimental image manipulation and compositing tool. The user loads or generates one or two source images, applies one experimental algorithm, and previews the result at medium resolution. When the result looks promising, they run a full-resolution render. Full-resolution images can be up to roughly 10k × 10k pixels.

The priority is a fast experiment loop: edit an algorithm file, save, see the result. Everything else comes second.

## Scope

### In scope (MVP)
- One or two **sources**, each either a **file** (image on disk) or a **generator** (code that creates an image or an alpha/mask).
- One **operator** applied to the sources: unary (one input) or binary (two inputs).
- Medium-resolution proxy preview that updates automatically when parameters change.
- Full-resolution render on demand, written to disk.
- Algorithms are plain Python files in `algorithms/`, discovered at startup and hot-reloaded when saved.

### Explicitly out of scope for now
Do not build these unless asked. Do avoid designs that would make them impossible later.
- Node-graph editor and chaining multiple operators
- Tiled or streaming evaluation
- GPU backends
- Video or image sequences

## Core concepts

### Algorithm files
Each algorithm is one Python file in `algorithms/`. Generators, unary operators and binary operators share one contract, distinguished by how many image inputs they declare:

```python
NAME = "Soft Screen"
DESCRIPTION = "Screen blend with a blurred overlay."
INPUTS = ["base", "overlay"]      # [] = generator, 1 name = unary, 2 = binary
OUTPUT = "rgba"                    # "rgb" | "rgba" | "scalar" | "same"
PARAMS = {
    "radius":   {"type": "float", "default": 20.0, "min": 0, "max": 500, "spatial": True},
    "strength": {"type": "float", "default": 0.5,  "min": 0, "max": 1},
    "mode":     {"type": "enum",  "default": "a", "options": ["a", "b"]},
}

def run(base, overlay, radius, strength, mode, ctx):
    ...
    return result
```

Contract rules:
- Inputs and outputs are NumPy `float32` arrays: `H×W×3` (rgb), `H×W×4` (rgba, **premultiplied alpha**), or `H×W` (scalar, used for alpha and masks).
- `OUTPUT = "same"` means the result has the same layout as the first input. Use it for adjustments that should work on rgb and rgba alike. **Alpha must be preserved**: such an operator carries the input's alpha through unchanged unless altering it is the point of the algorithm. Generators can't use `"same"`.
- Alpha-aware algorithms should measure colour on unpremultiplied values (premultiplied colour is dimmed by transparency) and keep fully transparent pixels from influencing their neighbours, e.g. by weighting neighbourhood averages by alpha. `algorithms/lighting.py` shows both.
- Pixel values are **linear light**, nominally 0–1 but not clamped. Values above 1 are allowed.
- Parameter types: `float`, `int`, `bool`, `enum`, `color`, `seed`. The GUI builds its parameter panel automatically from `PARAMS`. **`color` and `seed` are deferred**: the loader rejects them as "not supported yet" until an algorithm needs them (open questions: what a color default's numbers mean, and how `seed` params relate to `ctx.seed`).
- Parameter keys: `type`, `default`, and optionally `min`, `max`, `step` (float/int; slider and spin-box increment), `options` (enum), `spatial` (float/int), `label` (display name; defaults to the key, capitalized), `default_for` (a different default depending on the first input: `{"display": ..., "scene": ...}`, e.g. Light's tone curve is `none` for JPEGs). Unknown keys are an error, which catches typos. Numbers outside `min`/`max` are clamped.
- **Loading a new input image resets every operator's parameters** to their defaults for that kind of input (`default_for`), so a setting chosen for one image never carries over silently. The panel always shows the actual value, never an "auto".
- `"spatial": True` marks a parameter measured in full-resolution pixels. The framework multiplies it by the current scale before calling `run`, so previews match full renders.
- `ctx` provides `ctx.scale` (1.0 for full res, less than 1 for proxies), `ctx.width` and `ctx.height` (the canvas size at the current scale), `ctx.working_space`, `ctx.luminance(rgb)`, and `ctx.sources`: one `SourceInfo` per input with `referred` = `"display"` (already rendered: decoded from sRGB, e.g. JPEG/PNG/8-16-bit TIFF), `"scene"` (raw or linear float, not yet tone mapped) or `"unknown"`; empty when the caller gives no information. `ctx.seed` is deferred with the `seed` type.
- `run` is called with keyword arguments: one per input name, one per parameter, and `ctx`. Its signature must list exactly those names.
- Input arrays are read-only (they may be cached proxies); allocate a new array for the result.
- `run` must return an array of the declared `OUTPUT` type at canvas size. The framework validates this and reports clear errors. float64 results are converted to float32.
- An algorithm must not do file I/O or touch GUI state.

### Sources
- **File source**: a built-in. Loads an image, converts it to linear float32 (premultiplying any alpha), and serves cached proxies.
- **Generator source**: an algorithm with `INPUTS = []`. It must be resolution-independent: work in normalized coordinates or in `spatial` parameters, so a proxy and the full render look the same. Exactly matching per-pixel noise across scales is a known limitation. Where it matters, generate at full resolution and downsample for the preview.

### Canvas
The pipeline has a defined output canvas (full-resolution width × height). By default it comes from the first file source. If every source is a generator, the user sets it by hand. Proxies render the same canvas at a reduced scale.

When two inputs differ in size, the algorithm receives both unchanged and decides how to align them. Both proxies always use the same scale factor so their relative sizes are preserved.

### Color pipeline
Decode to linear float on load, process in linear, and convert to sRGB only for display and for 8-bit export. Keep this boundary even in early milestones.

The **working space is linear ProPhoto RGB** (ROMM primaries, D50 white). Every source is converted into it on load. All color math lives in `color.py`.

- Integer files (8/16-bit PNG, JPEG, TIFF) are decoded with the sRGB curve unless tagged linear, then converted from sRGB primaries to ProPhoto (Bradford adaptation D65 → D50).
- Float files (EXR, float TIFF) are treated as already linear and **assumed to use Rec.709/sRGB primaries**; they are converted to ProPhoto the same way.
- Camera raw files (NEF and other LibRaw formats) are decoded with `rawpy`, since the PyPI OpenImageIO has no raw reader: as-shot white balance, ProPhoto output, linear 16-bit, no auto-brightening, highlight mode Clip (blown areas become neutral white at 1.0). LibRaw's default crop and the camera orientation are applied.
- Embedded ICC profiles are not applied yet; they are logged. Full ICC handling is a later addition.
- Unassociated alpha (PNG, most TIFF) is linearized first, then premultiplied.
- Display converts ProPhoto → linear sRGB → sRGB curve. Out-of-gamut colors are clipped on screen only.
- **Scene-referred vs display-referred.** Sources are scene-referred (values above 1 allowed). An operator that includes a tone map, like Lighting, outputs **display-referred linear** values in 0–1 (still linear ProPhoto, still premultiplied). Anything placed after such an operator, once chaining exists, must expect that.
- Lighting follows LightCraft's structure (open source, MIT/Apache-2.0, tuned against Lightroom), not old Lightroom behaviour reports. Its slider ranges are our own: Highlights/Shadows masks are bumps on the display tone scale (zero at black and white, so Shadows keeps the black point), and Contrast is a monotone S-curve on that scale (slope 2^(±1.25) at grey, as RapidRAW). Credit the source in any algorithm adapted from other code.
- Lighting's default tone map is **"adobe"**: Adobe's default raw rendering from the DNG SDK reference renderer (`src/imgfx/acr3.py`: exposure ramp with a 0.5 % black clip, the ACR3 tone curve, applied with Adobe's RGBTone method, which raises saturation where the curve is steep). Keep Adobe's copyright notice in that file (DNG SDK licence). Not included: Adobe's per-camera baseline exposure and profile look tables. Its `tone_map` defaults to `display` for JPEGs and other rendered sources.
- **Light** (`algorithms/light.py`) is the successor being evaluated alongside Lighting. All tonal changes act on OKLab lightness only and hue is never changed. Colours too bright for the gamut are scaled down as a whole (keeping saturation, so overexposed primaries stay pure, as a clipped channel would); colours too saturated get soft chroma compression at constant lightness and hue. With tone curve `none` and positive Exposure, a highlight shoulder rolls lightness above 0.75 into white. Ramps stay smooth at every setting (checked against the `samples/6291c.jpg` test chart). Adjustments that reverse tones are not allowed: opposite settings are exact inverses, and combined Shadows/Highlights are scaled to keep a minimum slope. Its **Tone curve** setting is `adobe raw` (the default for raw and linear files: lightness from ACR3, chroma from Adobe's RGBTone result) or `none` (the default for already-rendered images). OKLab conversions are in `color.py`; the edge-aware base filter shared by algorithms is `imgfx.filters.edge_aware_base`.
- Colour-handling rules learned the hard way: judge brightness by perceptual lightness, not luminance (saturated blue has luminance 0.06); never multiply RGB and clip per channel; compress chroma smoothly rather than clipping it at the gamut edge.
- Export: 16-bit TIFF and EXR stay in ProPhoto (TIFF tagged with a ProPhoto ICC profile); 8-bit PNG/JPEG are converted to sRGB.
- Algorithms must not hard-code Rec.709 luminance weights. `ctx` will expose `ctx.working_space` and `ctx.luminance(rgb)`.

## GUI layout

One main window with three columns in a splitter, reading left to right like the pipeline:

- **Left: sources.** Two slots, labelled with the operator's `INPUTS` names once an operator is chosen. Each slot is empty, a file, or a generator, and shows a small thumbnail. The second slot is greyed out for unary operators.
- **Center: settings.** An RGB histogram of the result as displayed (sRGB 8-bit; R, G, B drawn additively; corner triangles light up on clipping to black or white), then the operator picker and the auto-generated parameter panel. A bounded numeric parameter is a label and value line over a full-width slider; double-clicking the slider resets it to its default. The value isn't editable as text for now, and there is no Reset All button (may return). Unbounded numbers fall back to a spin box. Clicking a source thumbnail or the operator shows that item's parameters here (so generator parameters live here too). The full-render button goes at the bottom.
- **Right: result.** The largest pane: the zoomable result viewer, with the canvas size shown above it (editable when every source is a generator).
- **Bottom: console.** Spans the full width below the columns, with no header of its own: its controls are in the View menu (Show Console Ctrl+J, Clear Console Ctrl+K, Console Level ▸ Debug/Info/Warning). It shows Python `logging` output, so debug and progress messages come from plain `log.info(...)` / `log.debug(...)` calls anywhere, including worker threads. `imgfx` debug messages appear here but not in the terminal.
- **Persisted layout.** Window position and size, both splitters, and the console's visibility and level are saved with `QSettings` on quit and restored at startup (macOS: `~/Library/Preferences/com.imgfx.imgfx.plist`).

## Architecture

1. **Algorithm loader**: scans `algorithms/` (files starting with `_` are skipped, for shared helpers), validates each file's declarations, and reloads a file when it changes on disk. A broken file shows an error in the GUI and must not crash the app. Until automatic reload lands (milestone 6), File → Reload Algorithms (Ctrl+R) re-scans the folder and keeps current parameter values.
2. **Proxy cache**: downsamples with an area or Lanczos filter, in linear light, to about 2000 px on the long side (configurable). Caches proxies on disk, keyed by file path and modification time, as uncompressed `.npz` files in `.cache/proxies/` (override with `IMGFX_CACHE_DIR`). The cache directory is git-ignored.
3. **Preview loop**: when a parameter changes, waits briefly (around 150 ms) and then re-renders the proxy on a worker thread. Results made from outdated parameters are dropped.
4. **Viewer**: zoom, pan, and a quick comparison between input and output (toggle key or split slider).
5. **Full render**: runs in a **separate process** so the GUI stays responsive and a crash or memory blowup in experimental code doesn't take down the session. Supports cancellation and shows progress where possible. Writes EXR or 16-bit TIFF, with optional 8-bit PNG/JPEG.
6. **Sidecar JSON**: every full render writes `<output>.json` next to the image, recording input paths, algorithm name, a hash of the algorithm file, all parameter values, the seed, canvas size, and a timestamp.
7. **Crop preview** (later milestone): renders a user-selected region at full resolution by cropping inputs with a margin, running the algorithm, and trimming the result.

Memory note: at 10k × 10k, one RGBA float32 image is about 1.6 GB. Avoid unnecessary full-resolution copies. Tiling is deferred until memory becomes a real problem.

## Tech stack

- Python 3.11 or newer, in a virtual environment at `.venv/` (currently built with Homebrew `python3.13`; the system `python3` is 3.9 and too old)
- NumPy and SciPy for core array work. scikit-image and OpenCV are allowed inside algorithms.
- PySide6 (Qt) for the GUI
- OpenImageIO for image I/O (EXR, TIFF, PNG, JPEG, ICC handling). imageio or tifffile only if OpenImageIO is unavailable.
- pytest for tests

## Suggested layout

```
CLAUDE.md
pyproject.toml
src/imgfx/
    app.py            # entry point
    algorithms.py     # loader, validation, hot reload
    io.py             # load/save, color conversion
    proxy.py          # proxy generation and cache
    pipeline.py       # sources + operator + canvas, evaluation
    render.py         # full-res render subprocess, sidecar JSON
    gui/              # main window, viewer, param panel
algorithms/           # user algorithm files (examples included)
tests/
samples/              # small low-res test images only
```

## Milestones

Implement one at a time. Each one should leave the app runnable.

1. View a proxy of a single image file (load, linearize, downsample, cache, display).
2. Algorithm loader, auto-generated parameter panel, and one unary operator (Lighting: Lightroom-style exposure, contrast, highlights, shadows, whites, blacks, with a filmic tone map).
3. Binary operators with a second file input (e.g. screen, multiply, Porter-Duff "over").
4. Generators and the canvas rule (e.g. linear gradient, radial alpha mask, seeded noise).
5. Full-resolution render in a subprocess, with sidecar JSON.
6. Hot reload of algorithm files, then the full-resolution crop preview.

### Possible later milestones

Not committed to. Each needs a plan and approval like any other milestone.

7. **Prompt-to-operator panel.** A panel where the user describes an operator in plain language and Claude writes it into `algorithms/`, where it is loaded at run time. Likely approach: the Claude Agent SDK (`claude-agent-sdk`) started in the project directory, so it reads this file and the existing algorithms, running on a worker thread like the preview. After the file is written, the app validates it with the loader and test-runs it on the current proxy, sends any error back for a retry (a few attempts at most), then reloads and selects the new operator. The agent's tools are limited to reading the project and writing in `algorithms/`. Open questions: authentication (an API key is the supported route) and whether generated operators should preview in a subprocess for isolation. Builds on milestone 6's reload.

## Working conventions for Claude Code

- Propose a plan before writing code for each milestone, and wait for approval.
- Keep changes small and focused. Commit after each working step with a clear message.
- Never commit large images, renders, or the proxy cache. Keep `.gitignore` current.
- Add tests for non-GUI logic (algorithm validation, color conversion, spatial-parameter scaling, sidecar contents).
- When something in this file is ambiguous or seems wrong, ask rather than guess. Update this file when a design decision changes.
