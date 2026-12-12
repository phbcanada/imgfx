"""`imgfx batch`: render one network once per input image.

    imgfx batch NETWORK IMAGE_OR_FOLDER... [--list FILE] [--stage WHICH]
                [--out FOLDER] [--also png|jpg] [--float] [--skip-existing]

For each input, the chosen file stage (by default the canvas file) is pointed at that
image and the network is rendered at full resolution, as `imgfx render` does, to
FOLDER/<image name>-<network name>.exr, with a sidecar next to each result. Everything else in the network (other files, values,
wiring) stays as saved. Renders run one after another in this process, so algorithms
and ML models are loaded once; a failing input is reported and the batch goes on.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from imgfx import document, io
from imgfx.graph import FileStage, Pipeline, PipelineError, StageError
from imgfx.render import RenderJob, load_algorithms, render_job

log = logging.getLogger(__name__)

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".exr", ".hdr", ".bmp", ".webp"}) \
    | io.RAW_EXTENSIONS



def find_stage(pipeline: Pipeline, which: str | None) -> FileStage:
    """The file stage to replace: the canvas file by default, else by its number on the
    card (1-based position in the list), its slot name or its current file name."""
    files = [s for s in pipeline.stages if isinstance(s, FileStage)]
    if not files:
        raise PipelineError("the network has no file stage to replace")
    if which is None:
        return pipeline.snapshot().canvas_file()
    if which.isdigit():
        n = int(which)
        if 1 <= n <= len(pipeline.stages) and isinstance(pipeline.stages[n - 1], FileStage):
            return pipeline.stages[n - 1]
        raise PipelineError(f"stage {n} is not a file stage")
    matches = [s for s in files
               if (s.slot and s.slot.casefold() == which.casefold())
               or (s.path is not None and s.path.name.casefold() == which.casefold())]
    if len(matches) == 1:
        return matches[0]
    names = ", ".join(f"{pipeline.stages.index(s) + 1}: {s.title}" for s in files)
    problem = "matches several file stages" if matches else "matches no file stage"
    raise PipelineError(f"--stage {which!r} {problem} (file stages are {names})")


def collect_inputs(items: list[str], list_files: list[str]) -> list[Path]:
    """Files as given, folders expanded to the images in them (sorted, not recursive),
    and list files read one path per line (blank lines and # comments skipped; relative
    paths are relative to the list file, `-` reads standard input). Duplicates dropped."""
    entries: list[Path] = [Path(i) for i in items]
    for lf in list_files:
        text = sys.stdin.read() if lf == "-" else Path(lf).read_text(encoding="utf-8")
        base = Path.cwd() if lf == "-" else Path(lf).parent
        for line in text.splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                p = Path(line).expanduser()
                entries.append(p if p.is_absolute() else base / p)
    found: list[Path] = []
    for e in entries:
        if e.is_dir():
            found += sorted(p for p in e.iterdir()
                            if p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith("."))
        else:
            found.append(e)
    seen, unique = set(), []
    for p in found:
        key = p.absolute()
        if key not in seen:
            seen.add(key)
            unique.append(key)
    return unique


def output_path(folder: Path, image: Path, network: Path) -> Path:
    """FOLDER/<image name without extension>-<network name without extension>.exr"""
    return folder / f"{image.stem}-{network.stem}.exr"


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="imgfx batch",
        description="Render a network once per input image, replacing one of its file stages. "
                    "Each result is written as <image>-<network>.exr in the output folder.")
    parser.add_argument("network", metavar="NETWORK", help="a network file (.imgfx) or render sidecar (.json)")
    parser.add_argument("inputs", nargs="*", metavar="IMAGE", help="images, or folders of images")
    parser.add_argument("--list", action="append", default=[], metavar="FILE",
                        help="a text file with one image path per line (- for standard input); repeatable")
    parser.add_argument("--stage", metavar="WHICH",
                        help="the file stage to replace: its number, slot name or current file name "
                             "(default: the canvas file)")
    parser.add_argument("--out", default=".", metavar="FOLDER",
                        help="the folder to write to, created if needed (default: the current folder)")
    parser.add_argument("--also", choices=["png", "jpg"], help="also write an 8-bit copy beside each render")
    parser.add_argument("--float", action="store_true", help="write EXR as float32 instead of half")
    parser.add_argument("--skip-existing", action="store_true", help="skip inputs whose output already exists")
    parser.add_argument("--dry-run", action="store_true", help="list what would be rendered and stop")
    return parser


def cli(argv: list[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    network = Path(args.network)
    try:
        inputs = collect_inputs(args.inputs, args.list)
        if not inputs:
            parser.error("no input images (give images, folders or --list)")
        algorithms = load_algorithms()
        doc = document.load(network, algorithms)
        for note in doc.notes:
            log.info("%s", note)
        stage = find_stage(doc.pipeline, args.stage)
        stage_id = stage.id
    except (PipelineError, OSError, ValueError) as e:
        print(f"imgfx batch: {e}", file=sys.stderr)
        return 1

    plan = []
    folder = Path(args.out).expanduser()
    for image in inputs:
        out = output_path(folder, image, network)
        extra = out.with_suffix("." + args.also) if args.also else None
        plan.append((image, out, extra))
    outs = [o for _, o, _ in plan]
    if len(set(outs)) < len(outs):
        dupes = sorted({o.name for o in outs if outs.count(o) > 1})
        print(f"imgfx batch: inputs with the same name would overwrite each other: {', '.join(dupes)}",
              file=sys.stderr)
        return 1
    print(f"Replacing stage {doc.pipeline.index(stage_id) + 1} ({stage.title}) in {network.name}; "
          f"{len(plan)} input(s)", file=sys.stderr)
    if args.dry_run:
        for image, out, extra in plan:
            print(f"{image} -> {out}" + (f" (+ {extra.name})" if extra else ""))
        return 0

    failed, skipped, t0 = [], 0, time.perf_counter()
    for n, (image, out, extra) in enumerate(plan, 1):
        head = f"[{n}/{len(plan)}] {image.name}"
        if args.skip_existing and out.exists():
            print(f"{head}: {out.name} exists, skipped", file=sys.stderr)
            skipped += 1
            continue
        if not image.is_file():
            print(f"{head}: not found", file=sys.stderr)
            failed.append(image)
            continue
        print(f"{head} -> {out}", file=sys.stderr)
        try:
            doc.pipeline.set_path(stage_id, image)
            job = RenderJob.make(doc.pipeline, algorithms, out, extra, not args.float)
            done = render_job(job, algorithms, progress=lambda d, t, label: print(
                f"    [{d}/{t}] {label}", file=sys.stderr))
        except KeyboardInterrupt:
            print("Interrupted", file=sys.stderr)
            return 130
        except (StageError, PipelineError, io.ImageSaveError, io.ImageLoadError, OSError, ValueError) as e:
            print(f"{head}: failed: {e}", file=sys.stderr)
            if isinstance(e, StageError) and e.details:
                print(e.details, file=sys.stderr)
            failed.append(image)
            continue
        print(done["sidecar"])
    seconds = time.perf_counter() - t0
    rendered = len(plan) - len(failed) - skipped
    print(f"Done in {seconds:.0f} s: {rendered} rendered, {skipped} skipped, {len(failed)} failed", file=sys.stderr)
    for image in failed:
        print(f"  failed: {image}", file=sys.stderr)
    return 1 if failed else 0
