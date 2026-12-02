# imgfx

An experimental desktop tool for **feature-driven image manipulation**. It extracts structure from an image (edges, distance fields, depth, segments, subject mattes, flow), turns it into masks and vector fields, and uses those to distort, merge and recombine images.

Layers and blend modes are what Photoshop already does well. imgfx is for effects like *Edges(A) → Distance field → Displace A*, where a feature taken from one image drives what happens to another.

It is a personal experiment, so expect things to change.

## How it works

- You build a **network** of stages. Each stage is an image file, a generator, or an algorithm applied to earlier stages.
- Any stage can be previewed at medium resolution. The preview updates as you change parameters.
- When a result looks good, **Render…** writes it at full resolution (up to about 10k × 10k) to EXR or TIFF, with an optional PNG or JPEG copy. Each render also saves a JSON sidecar that re-opens the exact network that made it.
- Images are processed in linear light (linear sRGB / Rec.709 primaries). Camera raw files are supported through rawpy.
- Built-in templates (File → New from Template) give you a starting point: Cartoon, Oil Paint, Ink Drawing, Stained Glass, Mosaic, Liquid Marble, Glitch Sort, Photo Sphere and more.

### Algorithms

| Category | Algorithms |
|---|---|
| Generate | Constant, Gradient, Noise, Reaction-Diffusion |
| Extract | Depth, Edge Colors, Edges, Line Drawing, Range Mask, Segments, Subject Matte, Texture, Voronoi |
| Mask | Contours, Mask Combine, Mask Shape, Refine Mask, Skeleton |
| Field | Distance, Domain Warp, Edge Flow, Field Mask, Gradient Field, Radial Field, Segment Field, Swirl Field |
| Distort | Advect, Displace, Flow Sort, Pixel Sort, Polar Remap, Refract, Smear, Transform, Wrap Revolved, Wrap Solid |
| Merge | Composite, Detail Transfer, Mask Merge, Seamless Merge |
| Segments | Segment Height, Segment Mask, Segment Mean |
| Finishing | Kuwahara, Light, Lighting |

Each algorithm is a plain Python file in [`algorithms/`](algorithms/) that declares its inputs, output type and parameters. The app builds the parameter panel from those declarations, so you can add an effect by dropping a new file in that folder. [`CLAUDE.md`](CLAUDE.md) has the full design notes and the algorithm contract.

## Getting started

You need Python 3.11 or newer. imgfx is developed on an Apple Silicon Mac, and it should work wherever PySide6 and OpenImageIO install.

```bash
./run.sh
```

The first run creates a virtual environment in `.venv` and installs everything, including the optional ML extra (PyTorch, transformers, onnxruntime). To skip the ML extra, which Depth and Subject Matte need, run:

```bash
IMGFX_EXTRAS=algos,dev ./run.sh
```

You can also open a saved network directly, or render one without the GUI:

```bash
./run.sh my-network.imgfx
```

```bash
./run.sh render my-network.imgfx out.exr --also out.jpg
```

To get an `imgfx` command in `~/.local/bin`:

```bash
make install
```

To run the tests:

```bash
make test
```

## ML models

The Depth and Subject Matte stages download their model weights from Hugging Face the first time you use them. The weights go to the Hugging Face cache, not into this repository, and each download is checked against a pinned hash.

- **Depth Anything V2 Small**: Apache-2.0
- **BiRefNet-lite**: MIT

## Licence

imgfx is released under the [MIT licence](LICENSE).

Some code is adapted from other projects, each credited in the file that uses it:

- Adobe's DNG SDK tone curve, in `src/imgfx/acr3.py` (DNG SDK licence; Adobe's notice is kept)
- LightCraft (MIT/Apache-2.0)
- Björn Ottosson's Okhsv (MIT)
- Inigo Quilez's distance functions (MIT)
