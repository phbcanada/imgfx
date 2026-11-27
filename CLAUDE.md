# CLAUDE.md

## Project summary

An experimental tool for **feature-driven image manipulation**: extract structure from an image (edges, distance fields, depth, segments, subject mattes, flow), turn it into masks and vector fields, and use those to distort, merge and recombine images. Standard layer-and-blend-mode work is what Photoshop already does well and is not the goal here.

The user loads or generates sources, builds a short list of **stages** (each one an algorithm applied to earlier stages), and previews any stage at medium resolution. When the result looks promising, they run a full-resolution render. Full-resolution images can be up to roughly 10k × 10k pixels.

The priority is a fast experiment loop: edit an algorithm file, save, see the result. Everything else comes second.

## Scope

### In scope
- **Stages**: files, generators, and algorithms applied to earlier stages, so that a feature extracted from A can feed a later stage as its mask or field (e.g. *Edges(A) → Distance field → Displace A*).
- Image and **field** data: rgb, rgba, scalar (masks, depth, distances), vector (displacements, orientation), labels (segments).
- Classic extractors (NumPy, SciPy, scikit-image, OpenCV) and **ML extractors** (PyTorch: depth, subject mattes, segmentation, learned edges, flow).
- Medium-resolution proxy preview that updates automatically when parameters change, for any stage.
- Full-resolution render on demand, written to disk.
- Algorithms are plain Python files in `algorithms/`, discovered at startup and hot-reloaded when saved.

### Explicitly out of scope for now
Do not build these unless asked. Do avoid designs that would make them impossible later.
- A node-graph *editor*. Stages form a small graph internally, but the GUI shows them as a list.
- Tiled or streaming evaluation
- A GPU pipeline. Arrays between stages are NumPy; an algorithm may use PyTorch (MPS or CPU) internally.
- Video or image sequences

### Dependencies and licences
Any package or model may be used if its licence allows it. Prefer permissive licences (MIT, BSD, Apache). Code or weights under GPL or non-commercial licences may be used, but say so in the algorithm file's docstring and in the model registry, since they limit how results or code can be shared. Credit the source in any algorithm adapted from other code. Ideas from GPL or non-commercial code (G'MIC, darktable, Shadertoy) are free to reimplement; copying their code is not.

## Core concepts

### Algorithm files
Each algorithm is one Python file in `algorithms/`. Generators, extractors, mask makers and operators share one contract, distinguished by the inputs they declare:

```python
NAME = "Displace"
CATEGORY = "Distort"                               # group in the + Algorithm menu
DESCRIPTION = "Move pixels of the image along a vector field."
INPUTS = {"image": "image", "field": "vector"}   # {} = generator
OUTPUT = "same"                                    # see data types below
PARAMS = {
    "amount": {"type": "float", "default": 1.0, "min": 0, "max": 10},
    "edges":  {"type": "enum",  "default": "clamp", "options": ["clamp", "wrap", "mirror"]},
}

def run(image, field, amount, edges, ctx):
    ...
    return result
```

Data types (all NumPy, canvas-sized unless noted):

| Type | Array | Meaning |
|---|---|---|
| `rgb` | H×W×3 float32 | colour, linear light |
| `rgba` | H×W×4 float32 | colour with **premultiplied** alpha |
| `scalar` | H×W float32 | masks, alpha, depth, distances; masks are nominally 0–1 |
| `vector` | H×W×2 float32 | (dx, dy) offsets **in pixels at the current scale**, x right, y down |
| `labels` | H×W int32 | segment ids; 0 = no segment |

Contract rules:
- `INPUTS` maps each input name to the type it accepts: one of the types above, `"image"` (rgb or rgba) or `"any"`, or a list of two or more of these (not `"any"`) when it accepts a choice, e.g. `["image", "scalar"]`. Up to 3 inputs. A list of names (`["image"]`) is shorthand for all `"image"`. The GUI only offers compatible stages for each input.
- **Conversions between stages** (for creative flexibility): an input that doesn't take a type as it is still takes it in two cases, converted by `evaluate` before `run` (`fields.conversion`/`convert`). An **rgba** image connected to a **scalar** input gives its **alpha** (coverage); rgb has no alpha, so it never becomes a scalar. A **scalar** connected to an **image** input becomes an **opaque grey** image, the value sRGB-decoded as the viewer shows it (so lightness roughly follows the value). An input that declares both types (e.g. `["image", "scalar"]`) gets the array as it is. The input drop-downs mark converted sources "(alpha)" or "(as grey)". A `"same"` output follows the converted first input (Kuwahara of a scalar is rgb).
- `OUTPUT` is one of the data types, or `"same"`: the same layout as the first input, or a list of two or more data types when the result depends on the inputs (e.g. Composite's `["rgba", "scalar"]`): `run` returns one of them, and a later stage's input is offered this stage if any listed type fits. Internally a list is stored as one string joined by `|` (`"rgba|scalar"`). Use `"same"` for adjustments that should work on rgb and rgba alike. **Alpha must be preserved**: such an operator carries the input's alpha through unchanged unless altering it is the point of the algorithm. Generators can't use `"same"`.
- Alpha-aware algorithms should measure colour on unpremultiplied values (premultiplied colour is dimmed by transparency) and keep fully transparent pixels from influencing their neighbours, e.g. by weighting neighbourhood averages by alpha. `algorithms/lighting.py` shows both.
- Pixel values are **linear light**, nominally 0–1 but not clamped. Values above 1 are allowed.
- **Vector fields scale with the image.** A vector is measured in pixels of the array it is in, so the framework multiplies vector values by the resize factor whenever it resizes a field (and, like `spatial` parameters, the same field means the same displacement at every scale). Labels are resized with nearest-neighbour, never interpolated. Absolute-coordinate maps (Nuke-style STMaps) may be added later as a separate type.
- Parameter types: `float`, `int`, `bool`, `enum`, `seed`, `color`, `range`. The GUI builds its parameter panel automatically from `PARAMS`. A **`seed`** is a whole number from 0 to 2³¹−1 (`default` required; no `min`/`max`/`step`/`spatial`), shown as a spin box with a 🎲 button that picks a new random value, and saved with the pipeline like any value; there is no `ctx.seed`, so an algorithm that needs randomness declares its own seed parameter. A **`color`** is three **sRGB-encoded** numbers in 0–1, `[r, g, b]` (`default` required, e.g. `[1, 0.5, 0]` for `#ff8000`; no `min`/`max`/`step`/`spatial`; values clamped to 0–1). That is what is stored and shown, as a colour picker shows it; `run` receives a tuple of **linear** working-space floats. Colours brighter than 1 can't be entered; an algorithm that needs them adds its own intensity parameter. The panel shows a swatch that opens a colour dialog, the hex code, and a ↺ reset button. A **`range`** is a pair of floats `[low, high]` (`default`, `min` and `max` required; `step` and `spatial` optional, `spatial` scaling both ends), shown as one slider with two thumbs that can't cross; `run` receives a tuple `(low, high)`, low never above high. When a saved stage has `x_min` and `x_max` but its algorithm now has a range `x`, loading merges them (noted in the console). A `points` type (clicks or a box on the viewer, for SAM-style segmentation) is a later addition.
- Parameter keys: `type`, `default`, and optionally `min`, `max`, `step` (float/int/range; slider and spin-box increment), `options` (enum), `spatial` (float/int), `label` (display name; defaults to the key, capitalized), `default_for` (a different default depending on the first input: `{"display": ..., "scene": ...}`, e.g. Light's tone curve is `none` for JPEGs). Unknown keys are an error, which catches typos. Numbers outside `min`/`max` are clamped.
- `default_for` picks a stage's starting values when it is added, from the kind of its first input (if already evaluated). Loading or replacing a file never resets values. The panel always shows the actual value, never an "auto".
- `"spatial": True` marks a parameter measured in full-resolution pixels. The framework multiplies it by the current scale before calling `run`, so previews match full renders. Sizes that should look the same on any image size use relative units instead: the longest offset of Gradient Field and Edge Flow (Amount) and Swirl Field's Min size are a percentage of the canvas's long side ("% of long side" in the label), and Radial Field's Strength is a fraction of its Radius. Blur, smoothing and other spatial parameters are still in pixels.
- Optional `ANALYSIS_SIZE = <pixels>`: the algorithm works at a fixed resolution. The framework downsamples its inputs so the long side is at most this many pixels, runs it, and resizes the result back to the canvas (scaling vectors, nearest-neighbour for labels). Proxy and full render then see the same structure. ML extractors use this; so can classic extractors whose result should not change with resolution.
- Optional `LIVE = False`: the algorithm is too slow to re-run on every parameter change (e.g. optimisation-based effects). The preview shows a Run button for it instead.
- Optional `pick(colour, values, extend)`: what a colour picked on the viewer does to the parameters. `colour` is the first input's linear, unpremultiplied rgb at the click (averaged over 5 × 5 proxy pixels, alpha-weighted; `pipeline.sample_colour`), `values` the stage's current values as stored, `extend` True for a Shift-click; it returns a dict of the parameters to change, which are coerced like any value (`pipeline.apply_pick`). The first input must take an image. Range Mask's click selects colours like the one clicked, Shift-click widens its ranges to take in another.
- Optional `ALIGNS = True`: the algorithm receives inputs of another size than the canvas unchanged and fits them itself (Composite, Mask Merge and Seamless Merge, through their Align setting). Without it, the framework fits such inputs to the canvas first (see Canvas).
- Optional `CATEGORY`: its group in the + Algorithm menu (Generate, Extract, Mask, Field, Distort, Merge, Segments, Finishing, ...); "Other" if missing.
- **Scalar fields are normalised.** A scalar an algorithm outputs should mean the same at every resolution: e.g. Distance divides by a `spatial` Range and clips to 0–1, and Edges scales gradients by the blur radius. Raw pixel distances or per-pixel slopes would change with the proxy scale.
- `ctx` provides `ctx.scale` (1.0 for full res, less than 1 for proxies), `ctx.width` and `ctx.height` (the canvas size at the current scale), `ctx.working_space`, `ctx.luminance(rgb)`, and `ctx.sources`: one `SourceInfo` per input with `referred` = `"display"` (already rendered: decoded from sRGB, e.g. JPEG/PNG/8-16-bit TIFF), `"scene"` (raw or linear float, not yet tone mapped) or `"unknown"`; empty when the caller gives no information. A stage's output inherits `referred` from its first input (`"unknown"` for generators); a declaration for operators that tone map may be added if it ever matters.
- `run` is called with keyword arguments: one per input name, one per parameter, and `ctx`. Its signature must list exactly those names.
- Input arrays are read-only (they may be cached proxies or cached stage results); allocate a new array for the result.
- `run` must return an array of the declared `OUTPUT` type at canvas size (or at the analysis size, with `ANALYSIS_SIZE`). The framework validates this and reports clear errors. float64 results are converted to float32.
- Shared helpers for algorithms: `imgfx.warp.sample` (bilinear lookup of any stage array at float pixel positions, with clamp/mirror/wrap edges; OpenCV `remap`, used by every distortion), `imgfx.align.place`, and in `imgfx.filters`: `unpremultiply`, `weighted_gaussian`, `edge_strength`, `structure_tensor`/`orientation`, `edge_aware_base`, and `label_means`/`label_geometry` (per-segment means, areas and centroids); `imgfx.noise` (seeded gradient noise in resolution-independent coordinates: Noise, Domain Warp) and `imgfx.sorting` (sorting runs of a mask along lines: Pixel Sort, Flow Sort). Algorithm files can't import each other, so code shared between them goes in `imgfx`. A distortion that produces offsets should prefer a `vector` output and leave the warp to Displace (as Swirl Field does), so fields can be combined and reused.
- An algorithm must not do file I/O or touch GUI state. The one exception is loading model weights through `imgfx.ml`.

### Stages
A pipeline is an ordered list of stages. Each stage is one of:
- **File**: a built-in. Loads an image, converts it to linear float32 (premultiplying any alpha), and serves cached proxies.
- **Generator**: an algorithm with no inputs. It must be resolution-independent: work in normalized coordinates or in `spatial` parameters, so a proxy and the full render look the same. Exactly matching per-pixel noise across scales is a known limitation. Where it matters, generate at full resolution and downsample for the preview, or use `ANALYSIS_SIZE`.
- **Algorithm stage**: an algorithm whose inputs are earlier stages. A stage can feed several later ones (A can be both the source of an edge map and the image it displaces).

Stages can only refer to earlier stages, so the graph has no cycles and evaluates in list order. The viewer shows the **output**: the stage marked as such (by default the last). Making a stage the output (★ or O) is how any stage is viewed.

**Disabling.** Any stage can be disabled (Stage → Disable Stage, X; again to enable). A disabled algorithm stage is a **bypass**: it passes its first input through unchanged, under that input's cache key, so toggling never re-runs anything, and its output type becomes its first input's. A disabled file or generator (or a disabled stage whose first input is unconnected) has nothing to pass, so any stage that uses it fails with an error naming it; a stage that gets a type it can't take through a bypass fails naming the disabled stage. A disabled canvas file still sets the canvas. The full render follows the same rules (a disabled stage needs only its first input). Saved as `"enabled": false` on the stage, only when disabled.

**Auto-wiring.** A new algorithm stage is inserted after the selected stage, and each input is connected to the nearest earlier stage of a compatible type that no other input already uses. Stages that fit as they are come before conversions, and a file is never connected to a scalar input automatically (it may be rgb, with no alpha); removing a stage and appending a template reconnect by the same rule. The first input passes over secondary files (any file but the canvas file) when something else fits, so "add a second file, then Mask Merge" merges the second file into the main chain. Inputs can be changed afterwards.

**Saving.** The pipeline (stage list, file paths, values, wiring) is autosaved as JSON in `QSettings` on every edit and restored at startup, together with the open file's path and whether it has unsaved changes, so a session survives a crash or a quit without saving.

### Pipeline files and templates
One JSON document (`imgfx.document`, built on `Pipeline.to_json`) serves the autosave, pipeline files, templates and render sidecars: `"format": "imgfx-pipeline"`, `"version": 2`, `"kind"` (`pipeline`, `template` or `render`), optional `name` and `description`, `canvas`, `output` (stage id or null for the last) and `stages`. Algorithm stages record their id (the file stem, which is what is loaded) and, for information, the algorithm's NAME and file hash; values are stored as saved. Version 1 (autosaves from before milestone 7) still loads; a newer version is refused. Algorithms renamed since a pipeline was saved are mapped by `graph._RENAMED`.

- **Pipeline files** use the extension `.imgfx`. File stages store `path` relative to the document's folder and `abs_path`; on open the relative one is used if it exists, else the absolute one, so a project folder or the document alone can move. Files are written atomically. Opening never fails on content: missing images are listed (fix them with Replace File…), a stage whose algorithm is missing is kept exactly as saved and shown as missing, and `Pipeline.update_algorithms` reports parameters that were dropped, clamped, reset or added, in the console.
- **Templates** are `.imgfx` documents with `kind: "template"`, a name and a description, whose file stages are **slots**: a name and a hint, no path. Built-in templates are in `templates/` in the repo, the user's own in `~/.imgfx/templates` (`IMGFX_TEMPLATES_DIR` overrides). File → New from Template opens one as a new untitled pipeline with its slots empty (an empty slot is a stage error naming the slot); Replace File…, + File… or dropping images fills them in order. A filled slot keeps its name, so the pipeline can be saved as a template again. File → Append Template adds a template's stages to the end of the current pipeline: its first slot is replaced by the output stage (★) wherever that fits, so the template is applied to the current result; any other slots are added empty, and the template's output becomes the output. A generator-only template is added unconnected. Template values are fixed: `default_for` doesn't apply, so built-ins avoid Light and Lighting. Thumbnails are deferred.
- **Starter templates** (spatial values tuned for photos of about 4000 px): Edge Ripples, Stained Glass, Flow Strokes, Glitch Sort, Rippled Glass, Whirlpools, Subject into Scene and Topographic Depth (both need the ml extra), the generator-only Marble and Coral Ink, and Starburst, Smoke, Maelstrom, Radial Sort and Kaleidoscope (built on Radial Field, Advect and Polar Remap), Liquid Marble (Domain Warp → Advect), Shattered Glass (Voronoi shards densest at an impact point → Segment Field → Displace), Liquid Sort (Flow Sort along Edge Flow), Texture Swap (Detail Transfer; two slots), Ink Drawing (Line Drawing over paper), Cartoon (Kuwahara twice with Line Drawing outlines) and Oil Paint (Kuwahara with noise smeared along Edge Flow as brush texture), Engraving (soft Contours of a Gradient as a triangle wave, plus darkness, thresholded into lines that swell in the shadows), Melting (a downward field from a Gradient, masked by highlights and noise, through Advect), Echoes (Contours of the Distance from Edges), Glass Tiles (Voronoi borders → Distance as a height field → Refract), Neon (Edge Colors with a glow smeared across Edge Flow, on black), Mosaic (Voronoi scattered densest at Edges → Segment Mean, with grout), Turing Shadows (Reaction-Diffusion confined to the shadows) and Sketch Background (ml: the subject in colour through a refined Subject Matte, the rest as an ink drawing). `tests/test_templates.py` checks that every built-in template is valid and evaluates.

**Stage cache.** Each stage's result is cached in memory, keyed by its algorithm (file hash), parameter values, scale and the keys of its inputs. Changing a parameter re-runs that stage and the stages after it that depend on it, never the ones before it, so a slow extractor runs once while its consumers are tuned.

### Canvas
The pipeline has a defined output canvas (full-resolution width × height). By default it comes from the first file stage. If there are no file stages, the user sets it above the viewer (default 2000 × 2000); it is saved with the pipeline JSON (`Pipeline.canvas_size`) and ignored while a file stage exists. Proxies render the same canvas at a reduced scale (without files, the scale that fits the proxy long side; never enlarged). Every algorithm stage returns a canvas-sized result.

When an input isn't canvas-sized (a secondary file of another size, or a stage on one), the framework fits it to the canvas with `imgfx.align.place(..., "fill")` (scaled to cover, overflow cropped; vectors scaled, labels nearest-neighbour) before calling `run`, and before the `ANALYSIS_SIZE` shrink, so any algorithm works on any file. An algorithm that declares `ALIGNS = True` receives such inputs unchanged and lines them up itself; `imgfx.align` provides the common modes (fill, fit, stretch, center). Every file stage's proxy uses the **same scale factor** (the canvas scale), so their relative sizes are preserved. A file much larger than the canvas file therefore gets a proxy larger than the usual ~2000 px; this is logged as a warning.

### Viewing fields
Non-image results are shown, in the viewer and in stage thumbnails, as: scalars in greyscale (optionally a false-colour map), vectors as HSV flow colours (hue = direction, brightness = length), labels as random colours. The histogram is shown for images only.

### Color pipeline
Decode to linear float on load, process in linear, and convert to sRGB only for display and for export. Keep this boundary.

The **working space is linear sRGB / Rec.709 primaries (D65 white)**, chosen so that ML models, OKLab and borrowed algorithms (OpenCV, scikit-image, G'MIC, Shadertoy, papers) work without conversions. Every source is converted into it on load. All color math lives in `color.py`.

- Integer files (8/16-bit PNG, JPEG, TIFF) are decoded with the sRGB curve unless tagged linear.
- Float files (EXR, float TIFF) are treated as already linear and **assumed to use Rec.709/sRGB primaries**.
- Camera raw files (NEF and other LibRaw formats) are a convenience path: their quirks never drive design decisions. They are decoded with `rawpy` (the PyPI OpenImageIO has no raw reader): as-shot white balance, linear 16-bit, no auto-brightening, highlight mode Clip (blown areas become neutral white at 1.0), LibRaw's default crop and the camera orientation. LibRaw outputs ProPhoto (its integer sRGB output would clip saturated colours); the loader converts that to linear sRGB with **soft gamut compression** (`color.compress_gamut`, a reimplementation of the ACES Reference Gamut Compression, limits set from the ProPhoto cube), so very saturated camera colours become slightly less saturated instead of negative. Colours well inside sRGB are untouched, and saturated colours may still exceed 1 (scene-referred).
- Embedded ICC profiles are not applied yet; they are logged. Until ICC conversion lands, 16-bit TIFFs should be exported in sRGB (Lightroom's 16-bit default is often ProPhoto, which would show washed out).
- Unassociated alpha (PNG, most TIFF) is linearized first, then premultiplied.
- Display applies the sRGB curve to linear sRGB. Out-of-range colors are clipped on screen only.
- **Scene-referred vs display-referred.** Values above 1 are allowed. An operator that includes a tone map, like Lighting, outputs **display-referred linear** values in 0–1 (still linear sRGB, still premultiplied). Stages after such an operator must expect that.
- Export: EXR is linear Rec.709; 16-bit TIFF and 8-bit PNG/JPEG are encoded with the sRGB curve and tagged sRGB.
- Colour-handling rules learned the hard way: judge brightness by perceptual lightness, not luminance (saturated blue has luminance 0.07); never multiply RGB and clip per channel; compress chroma smoothly rather than clipping it at the gamut edge.
- Algorithms must not hard-code Rec.709 luminance weights; use `ctx.luminance(rgb)`.
- **Saturation** means Okhsv saturation (`color.okhsv_saturation`, a reimplementation of Björn Ottosson's MIT code), the perceptual counterpart of HSV/HSB saturation: 0 for greys, 1 on the gamut edge between black and each hue's purest colour (so a dark red or navy can be fully saturated), and low for faint tints near white however bright. Okhsl's saturation was tried first and dropped: it counts any tint near white (255,250,240) as fully saturated, so highlights were selected as the most colourful pixels. Range Mask selects by lightness, saturation (0–100 %) and hue; raw OKLab chroma (at most about 0.32 in sRGB, and lower for dark colours) proved too hard to set.

### Finishing operators (Lighting and Light)
Tone tools from the project's first direction, kept as finishing stages. They appear under a "Finishing" group in the operator menu.

- Lighting follows LightCraft's structure (open source, MIT/Apache-2.0, tuned against Lightroom), not old Lightroom behaviour reports. Its slider ranges are our own: Highlights/Shadows masks are bumps on the display tone scale (zero at black and white, so Shadows keeps the black point), and Contrast is a monotone S-curve on that scale (slope 2^(±1.25) at grey, as RapidRAW).
- Lighting's default tone map is **"adobe"**: Adobe's default raw rendering from the DNG SDK reference renderer (`src/imgfx/acr3.py`: exposure ramp with a 0.5 % black clip, the ACR3 tone curve, applied with Adobe's RGBTone method, which raises saturation where the curve is steep). RGBTone is defined in ProPhoto RGB, so `acr3.py` converts to ProPhoto for that step and back. Keep Adobe's copyright notice in that file (DNG SDK licence). Not included: Adobe's per-camera baseline exposure and profile look tables. Its `tone_map` defaults to `display` for JPEGs and other rendered sources.
- **Light** (`algorithms/light.py`) is the successor to Lighting. All tonal changes act on OKLab lightness only and hue is never changed. Colours too bright for the gamut are scaled down as a whole (keeping saturation, so overexposed primaries stay pure, as a clipped channel would); colours too saturated get soft chroma compression at constant lightness and hue. With tone curve `none` and positive Exposure, a highlight shoulder rolls lightness above 0.75 into white. Ramps stay smooth at every setting (checked against the `samples/6291c.jpg` test chart). Adjustments that reverse tones are not allowed: opposite settings are exact inverses, and combined Shadows/Highlights are scaled to keep a minimum slope. Its **Tone curve** setting is `adobe raw` (the default for raw and linear files: lightness from ACR3, chroma from Adobe's RGBTone result) or `none` (the default for already-rendered images). OKLab conversions are in `color.py`; the edge-aware base filter shared by algorithms is `imgfx.filters.edge_aware_base`.

### ML models (`imgfx.ml`)
PyTorch, transformers, onnxruntime and huggingface_hub are an optional extra (`pip install -e .[ml]`). `imgfx.ml` imports none of them until a model is asked for, so algorithm files import it freely. Without the extra, ML algorithms show a clear "needs the ml extra" error in the GUI; nothing else is affected. `imgfx.ml` provides:
- **Device**: MPS when available, otherwise CPU. Results may differ slightly between runs on MPS; tests use tolerances.
- **Input conversion**: models expect display-referred sRGB in 0–1 (often with ImageNet normalisation), not our linear premultiplied data. `imgfx.ml` converts (unpremultiply, sRGB curve, normalise) and resizes to the model's input size, and resizes and converts outputs back.
- **Model registry** (`ml.REGISTRY`): `ml.model(name)` returns a loaded model, kept in memory for the session. Each entry is pinned to a commit of its Hugging Face repository and records its source, licence and the SHA-256 of its weights (`ml.describe(name)` gives what a sidecar needs). Weights are downloaded on first use to the Hugging Face cache (`~/.cache/huggingface`), never into the repo, and checked against the hash. Prefer `safetensors` or ONNX weights over pickled `.pth` files, and never load models with `trust_remote_code` (it runs Python from the model repository).
- Models so far: **Depth** uses Depth Anything V2 Small (Apache 2.0) through `transformers`, on MPS (about 0.2 s). **Subject Matte** uses BiRefNet-lite (MIT), the ONNX export from onnx-community, through onnxruntime on the CPU (about 10 s at 1024², so `LIVE = False`). `ml.memo` remembers the last few model outputs by a hash of their input, so a slow model's cheap parameters (Subject Matte's Invert) don't re-run the model. `rembg` was tried and dropped: its `pymatting` dependency loads a second OpenMP runtime that aborts the process when torch is also loaded, and it keeps weights outside the Hugging Face cache.
- **Speeding up Subject Matte** (tried 2026-10, nothing came close to 2 s): converting the ONNX graph to PyTorch with `onnx2torch` (after fixing its LayerNorm shapes, GatherND with `batch_dims` and single-output Splits) and running it on MPS gave the same matte in 7.6 s, 6.4 s after folding the fixed-size shape arithmetic with onnxruntime's basic optimiser; the fp16 ONNX on the CPU gave no real gain; the CoreML provider fails to compile one of the convolutions and supports only part of the graph; the export has its 1024² shapes built in, so a smaller input isn't possible. The cost is BiRefNet's deformable convolutions, which the export spells out as plain ops on tensors of about 800 MB each: memory-bound, so the GPU barely helps. A real speed-up would mean BiRefNet as a PyTorch model using torchvision's `deform_conv2d` (runs on MPS, about 0.2 s for the largest layer; vendoring the MIT model code with credit), or a lighter matte model.
- ML tests run only when the extra is installed and the weights are already cached; the suite never downloads.
- Candidates for later: SAM 2 (Apache 2.0), RAFT optical flow (torchvision, BSD), torchvision VGG/ResNet feature layers (BSD).

## GUI layout

One main window with three columns in a splitter, reading left to right like the pipeline:

- **Left: stages.** The stage list, top to bottom in evaluation order. Each row shows a thumbnail (or "error" / "needs Run"), the stage's number and name, for algorithm stages its category and which stage feeds each input, and along the right edge a strip as tall as the thumbnail for its output type (R, G, B bands from top to bottom; plus a grey alpha band for rgba; a white-to-black ramp for scalar; an arrow for vector; a patchwork for labels; tooltip names the type). The badge shows the declared type until the stage is evaluated, then the actual one; an `OUTPUT` list shows each possible type in its own section, dimmed, until then. Buttons: + File… (also File → Add File…, or drop files on the list or window; while a template's slots are empty, a file fills the first one), + Algorithm (a menu by `CATEGORY`; broken files listed, disabled), ▲ ▼ to reorder (a stage can't move above one it uses), ★ to mark the output stage, 🗑 (or Delete) to remove a stage; stages that used it are reconnected to its first input where the type fits, and otherwise left unconnected.
- **Center: settings.** An RGB histogram of the viewed result as displayed (sRGB 8-bit; R, G, B drawn additively; corner triangles light up on clipping to black or white), shown for image results only, then the selected stage: its description, one drop-down per input (offering compatible earlier stages), and the auto-generated parameter panel. For a file stage: its path, size, and Replace File…. A bounded numeric parameter is a label and value line over a full-width slider; double-clicking the slider resets it to its default. A range is one slider with two thumbs (drag either, or press the track to move the nearer one; arrow keys move the last one used), with "low – high" on the label line. The value isn't editable as text for now, and there is no Reset All button (may return). Unbounded numbers fall back to a spin box. Algorithms with a `pick` show a **Pick Colour** toggle (also Stage → Pick Colour, I; Esc ends): while it's on, the viewer shows the stage's first input ("stage 1, picking for stage 2") with a crosshair cursor, a click picks and a Shift-click adds to the selection, each pick is logged and re-evaluates the stage (its thumbnail updates), and selecting another stage ends it. Stages with `LIVE = False` show a Run button, which reads "Running…" and is disabled while the run is in progress. At the bottom, the **Render…** button (also File → Render…, Ctrl+Shift+R) renders the output stage (★) at full resolution: it first lists anything that would stop the render (empty slots, missing files or algorithms, unconnected inputs), then a dialog asks for the file (.exr or .tif), the EXR precision (half or float) and an optional 8-bit PNG or JPEG copy (choices remembered). While the render runs, the button becomes a progress bar ("Stage 3 · Edges (3/7)") with a ✕ to cancel; editing carries on (the render uses the pipeline as it was). One render at a time; quitting during one asks to cancel it.
Disabled stages are drawn faded, with "Disabled" before their details; their thumbnail and badge show what passes through.
- **Right: result.** The largest pane: the zoomable viewer, always showing the output stage (★); selecting a stage only shows its settings. Stage → Make Output Stage (O) makes the selected stage the output, like ★, so it is quick to view any stage. Running a slow stage the output doesn't use updates its thumbnail only. A small spinner next to the result heading turns while the preview is evaluating (only when that takes longer than about 250 ms, so quick updates don't flicker). The canvas size is shown above it, as width and height spin boxes when there are no file stages. When a stage fails, the viewer is cleared and the error names the stage.
- **Bottom: console.** Spans the full width below the columns, with no header of its own: its controls are in the View menu (Show Console Ctrl+J, Clear Console Ctrl+K, Console Level ▸ Debug/Info/Warning). It shows Python `logging` output, so debug and progress messages come from plain `log.info(...)` / `log.debug(...)` calls anywhere, including worker threads. `imgfx` debug messages appear here but not in the terminal.
- **File menu.** New Pipeline (Ctrl+N), New from Template ▸ (built-ins, then the user's; Show My Templates Folder), Append Template ▸ (the same list), Open… (Ctrl+O), Open Recent ▸, Save (Ctrl+S), Save As… (Ctrl+Shift+S), Save as Template… (name, description, and a slot name and hint per file stage), Add File…, Reload Algorithms (Ctrl+R), Render… (Ctrl+Shift+R). The title shows the file name with the edited marker. New, Open, New from Template and Quit ask Save / Don't Save / Cancel when there are unsaved changes (an edited file, or an untitled pipeline with stages). Dropping a `.imgfx` file opens it, and `imgfx file.imgfx` opens one from the command line. Open, dropping and the command line also take a render sidecar (`.json`), which opens as an untitled, edited copy of the rendered pipeline, so Save asks for a new `.imgfx` name.
- **Persisted layout.** Window position and size, both splitters, the console's visibility and level, and the pipeline are saved with `QSettings` on quit and restored at startup (macOS: `~/Library/Preferences/com.imgfx.imgfx.plist`).

## Architecture

1. **Algorithm loader**: scans `algorithms/` (files starting with `_` are skipped, for shared helpers), validates each file's declarations, and reloads a file when it changes on disk. A broken file shows an error in the GUI and must not crash the app. Until automatic reload lands, File → Reload Algorithms (Ctrl+R) re-scans the folder and keeps current parameter values.
2. **Proxy cache**: downsamples with an area or Lanczos filter, in linear light, to the canvas scale (about 2000 px on the long side of the canvas file, configurable). Caches proxies on disk, keyed by file path, modification time and scale, as uncompressed `.npz` files in `.cache/proxies/` (override with `IMGFX_CACHE_DIR`). The cache directory is git-ignored.
3. **Stage graph** (`graph.py`): the stage list and its edits, auto-wiring, JSON save/restore, evaluation of immutable snapshots (so the GUI can edit while a worker thread evaluates), and the in-memory stage cache (LRU, 3 GB). `ANALYSIS_SIZE` and field resizing (vectors scaled, labels nearest-neighbour) are in `pipeline.py` and `fields.py`.
4. **Preview loop**: when a parameter changes, waits briefly (around 150 ms) and then re-evaluates the affected stages at proxy scale on a worker thread. Results made from outdated parameters are dropped.
5. **Viewer**: zoom, pan, field visualisation, and a quick comparison between a stage and its first input (toggle key or split slider).
6. **Full render** (`render.py`): `render_snapshot` evaluates the stages the output stage needs, in list order, at scale 1.0: files are decoded at full size (the canvas file first, since it sets the canvas), `LIVE = False` stages always run, and there is no stage cache. It shares `graph.run_stage` with the preview. The GUI runs it in a **separate process** (`python -m imgfx.render job.json`, driven by `gui/render_panel.py` through `QProcess`), so the GUI stays responsive and a crash or memory blowup in experimental code doesn't take down the session. The job file (`RenderJob`) holds the pipeline document with absolute paths, the output file, the optional 8-bit copy and the EXR precision. The child reports one JSON event per line on stdout (progress, log, error with stage id and traceback, cancelled, done); anything algorithms print goes to stderr, which the GUI logs. Cancel sends SIGTERM (`RenderCancelled` is a `BaseException`, so the `except Exception` around an algorithm's run doesn't swallow it), and the process is killed if it hasn't stopped after 3 s. `imgfx render PIPELINE OUTPUT [--also COPY] [--float]` runs the same job without the GUI. Progress is per stage; there is no progress within one algorithm.
   **Export** (`io.save_image`, written under a temporary name and renamed, so a cancelled or failed render leaves no partial image): EXR stores the values themselves: images in linear Rec.709 with premultiplied alpha, half float (default) or float32, ZIP; scalars as one channel `Y`; vectors as float32 `u`, `v` (pixel offsets); labels as uint32 `id`. 16-bit TIFF and 8-bit PNG/JPEG store what the viewer shows, sRGB-encoded and tagged sRGB: images with straight alpha (JPEG: the premultiplied colour, i.e. over black), scalars as grey, vectors and labels as their flow-colour and segment-colour pictures. The main file is EXR or TIFF; the copy is PNG or JPEG.
7. **Sidecar JSON**: every full render writes `<image file name>.json` next to the image (`render.exr` → `render.exr.json`; one sidecar for the image and its 8-bit copy), after the images. It is a pipeline document with `kind: "render"` (see "Pipeline files and templates"), so opening it re-creates the pipeline: stage list, input paths (relative and absolute), algorithm names and the file hashes the render actually used, parameter values (seeds included: they are parameters), wiring. Its `render` block records: timestamp, seconds, the rendered stage, canvas size, outputs (paths, formats, EXR precision), each input file's size, modification time and SHA-256, the models requested during the render (`ml.describe`: repository, revision, licence, weights hash), the imgfx version and git commit with a dirty flag, Python and platform, peak memory, and warnings (e.g. an algorithm file that changed after Render was clicked; the version on disk is used).
8. **Crop preview** (later milestone): renders a user-selected region at full resolution by cropping inputs with a margin, running the stages, and trimming the result. Stages with `ANALYSIS_SIZE` are evaluated on the whole image at their analysis size, then cropped.

Memory note: at 10k × 10k, one RGBA float32 image is about 1.6 GB. Avoid unnecessary full-resolution copies; the full render frees each stage's result once no later stage needs it. Tiling is deferred until memory becomes a real problem.

## Tech stack

- Python 3.11 or newer, in a virtual environment at `.venv/` (currently built with Homebrew `python3.13`; the system `python3` is 3.9 and too old). The development machine is an Apple Silicon Mac.
- `./run.sh [args]` runs the app, passing its arguments on (`./run.sh render a.imgfx out.exr` renders without the GUI). It creates `.venv` if needed and reinstalls (`pip install -e .[algos,ml,dev]`; `IMGFX_EXTRAS` overrides the extras) when `pyproject.toml` changes, tracked by a hash in `.venv/.pyproject.sha256`. `IMGFX_SETUP_ONLY=1` sets up and exits.
- NumPy and SciPy for core array work. scikit-image and OpenCV (`opencv-contrib-python-headless`, for `ximgproc`, saliency and optical flow) for classic extractors.
- PyTorch (with torchvision, and Kornia where useful), transformers, onnxruntime and huggingface_hub as the optional `ml` extra.
- PySide6 (Qt) for the GUI
- OpenImageIO for image I/O (EXR, TIFF, PNG, JPEG). rawpy for camera raw.
- pytest for tests

## Layout

```
CLAUDE.md
pyproject.toml
src/imgfx/
    app.py            # entry point
    algorithms.py     # loader, validation, hot reload
    io.py             # load/save, color conversion on load
    color.py          # all colour math
    proxy.py          # proxy generation and cache
    pipeline.py       # evaluate one algorithm: ctx, params, output checks
    graph.py          # stage list, evaluation order, stage cache, pipeline JSON
    document.py       # .imgfx pipeline files and templates
    fields.py         # resizing and visualising scalar/vector/label fields
    align.py          # fitting inputs of different sizes to the canvas
    warp.py           # sampling arrays at arbitrary positions (distortions)
    noise.py          # seeded gradient noise shared by generators
    sorting.py        # sorting pixel runs along lines (Pixel Sort, Flow Sort)
    filters.py        # shared filters (edge-aware base, structure tensor, label stats, ...)
    ml.py             # PyTorch device, conversions, model registry
    render.py         # full-res render subprocess, sidecar JSON
    gui/              # main window, viewer, stage list, param panel
algorithms/           # user algorithm files (examples included)
templates/            # built-in templates (.imgfx)
tests/
samples/              # small low-res test images only
```

## Milestones

Implement one at a time. Each one should leave the app runnable. Done: (1) proxy of a single image file; (2) algorithm loader, auto-generated parameter panel, Lighting and Light; (3) linear sRGB working space, with raw gamut compression; (4) stages and fields: the stage graph and cache, typed inputs, vector and label fields, `ANALYSIS_SIZE`, `LIVE`, `CATEGORY`, the shared proxy scale, `imgfx.align`, the stage-list GUI, and Edges, Distance, Gradient Field, Displace and Mask Merge; (5) extractor and mask toolkit: `seed` parameters, the canvas for generator-only pipelines, Gradient and Noise generators, Mask Shape, Contours, Mask Combine, Range Mask, Edge Flow, Texture, Skeleton, Segments, Voronoi, Reaction-Diffusion, and `imgfx.ml` with Depth and Subject Matte; (6) consumers: `color` parameters, the Constant generator, Composite (Porter-Duff over, inside, outside, atop; foreground first; either input may be a scalar matte, counted as black coverage; two mattes give a matte, otherwise rgba; it replaced Over, and saved Over stages load as Composite with their inputs swapped), Threshold on Edges and Edge Colors, Invert on Subject Matte, `imgfx.warp`, Refract (Snell refraction through a height field, with dispersion), Smear (line integral convolution along a vector field, following directions as axes so Edge Flow's sign flips don't matter), Swirl Field (exact twirl/pinch offsets around mask regions or segments, for Displace), Seamless Merge (multiband blend through a mask), Pixel Sort (runs of a mask along lines at an angle; pixels moved whole), and the first label consumers, Segment Mean and Segment Mask; (7) pipeline files and templates: `.imgfx` files with relative and absolute paths, the File menu with recent files and unsaved-change prompts, templates with file slots, and ten starter templates. Since then (between milestones): Radial Field (burst, vortex and spiral offsets around a point, with random rays), Advect (carries an image or mask along a field in small midpoint steps, so curved fields turn content rather than smear it; 1 step ≈ Displace) and Polar Remap (to and from angle × distance, with Repeats for kaleidoscopes), and five templates using them. Edge Flow also takes a scalar (it follows the scalar's contours, so Edges with a Threshold, Range Mask, Depth or Distance choose its edges) and has a Threshold; Field Mask scales, turns and masks a vector field. (8) Full render in a subprocess (`imgfx.render`, export through `io.save_image`, the Render… button with progress and cancel, render sidecars that reopen as pipelines, and the `imgfx render` command line). Since then (between milestones): disabling stages (bypass), Domain Warp (offsets of fractal noise warped by itself, computed on a coarse grid and resized up), Segment Field (each segment shifted, turned and scaled as a rigid piece; random, outward or inward shifts), Flow Sort (Pixel Sort along evenly spaced streamlines, traced in batches where earlier lines win, each pixel taking its nearest streamline point) and Detail Transfer (OKLab lightness detail of one image on another; colour scaled as a whole), with four templates. Then Line Drawing (Kang et al.'s flow-based difference of Gaussians along structure-tensor directions; rgba ink of a chosen Color, usable as a mask through its alpha; Threshold is a lightness contrast), Kuwahara (Finishing; anisotropic, 8 smooth sectors over an ellipse sampled at fixed points from a pre-blurred copy, averaged in OKLab; about 3 s on a 2000 px proxy) and Refine Mask (the fast colour guided filter, coefficients on a grid Radius / 4 apart), with Ink Drawing, Cartoon and Oil Paint templates.
9. **Hot reload** of algorithm files, then the full-resolution crop preview.

### Possible later milestones

Not committed to. Each needs a plan and approval like any other milestone.

- **More consumers**: a Poisson (membrane) method for Seamless Merge (a harmonic colour correction solved on a fixed ~512 px grid).
- **Click-to-segment**: a `points` parameter type entered on the viewer, and SAM 2.
- **More ML**: RAFT optical flow between two images (warp one toward the other), feature layers of VGG/ResNet as fields, optimisation-based transfer (style/texture/image analogies, `LIVE = False`).
- **ICC conversion on load** (e.g. LittleCMS), so TIFFs in ProPhoto or Adobe RGB load correctly.
- **Seeing type connections; eventually a network view.** With conversions between stages (alpha as scalar, scalar as grey), wiring is looser and harder to follow in a list. The GUI will need a clearer way to show what feeds each input and through which conversion (perhaps marks on the stage rows, or highlighting a selected stage's sources), and eventually a network (node-graph) view of the stages, which is out of scope for now.
- **Prompt-to-operator panel.** A panel where the user describes an operator in plain language and Claude writes it into `algorithms/`, where it is loaded at run time. Likely approach: the Claude Agent SDK (`claude-agent-sdk`) started in the project directory, so it reads this file and the existing algorithms, running on a worker thread like the preview. After the file is written, the app validates it with the loader and test-runs it on the current proxy, sends any error back for a retry (a few attempts at most), then reloads and selects the new operator. The agent's tools are limited to reading the project and writing in `algorithms/`. Open questions: authentication (an API key is the supported route) and whether generated operators should preview in a subprocess for isolation. Builds on milestone 9's reload.

### Sources of ideas
- **G'MIC** (CeCILL): the largest catalogue of structure-tensor, flow and segmentation-driven filters. Ideas only.
- **darktable** (GPL): parametric masks (luminance/hue/chroma ranges with soft feathering), guided-filter mask refinement, boolean mask combination. Ideas only.
- **Material Maker** (MIT): node catalogue of SDF, warp, flood-fill and mask primitives; its GLSL may be ported with credit.
- **Nuke / Natron** STMap and IDistort conventions; **Houdini Copernicus** for SDF and flow layers as first-class data.
- **controlnet_aux** (Apache 2.0): a checklist of extractors (Canny, HED/PiDiNet, depth, normals, line art, segmentation).
- **satyarth/pixelsort**: interval functions (threshold, edges, random, waves) for pixel sorting.
- Papers: Kang et al. *Coherent Line Drawing* (flow-based DoG), Kyprianidis's anisotropic Kuwahara, line integral convolution, Hertzmann's *Image Analogies*, PatchMatch, Gray-Scott reaction-diffusion; Inigo Quilez's articles on SDFs and domain warping.

## Working conventions for Claude Code

- Propose a plan before writing code for each milestone, and wait for approval.
- Keep changes small and focused. Commit after each working step with a clear message.
- Never commit large images, renders, model weights, or the proxy cache. Keep `.gitignore` current.
- Add tests for non-GUI logic (algorithm validation, color conversion, spatial-parameter and vector-field scaling, stage evaluation and caching, sidecar contents).
- When something in this file is ambiguous or seems wrong, ask rather than guess. Update this file when a design decision changes.
