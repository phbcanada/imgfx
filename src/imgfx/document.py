"""Pipeline files (.imgfx) and templates.

A pipeline file is the pipeline document (`Pipeline.to_json`) plus a `kind`
("pipeline", "template", or "render" for render sidecars), an optional `name` and
`description`, and for sidecars a `render` block (see `imgfx.render`). File paths are stored twice: relative to the document's folder
(`path`, so a project folder can move) and absolute (`abs_path`, so the document
alone can move). A template's file stages are slots without paths (see CLAUDE.md,
"Pipeline files and templates").
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from imgfx.algorithms import Algorithm
from imgfx.graph import FileStage, Pipeline, PipelineError

log = logging.getLogger(__name__)

EXTENSION = ".imgfx"
KINDS = ("pipeline", "template", "render")


@dataclass
class Document:
    pipeline: Pipeline
    kind: str = "pipeline"
    name: str = ""
    description: str = ""
    category: str = ""  # templates: the submenu of New from Template it is listed in
    missing_files: list[Path] = field(default_factory=list)  # file stages whose file wasn't found
    render: dict = field(default_factory=dict)  # sidecars: what was rendered, when, with what


def to_json(doc: Document, base_dir: Path | None, algorithms: dict[str, Algorithm] | None = None) -> dict:
    """The document as JSON, with file paths relative to `base_dir` (if given) and absolute."""
    if doc.kind not in KINDS:
        raise PipelineError(f"unknown document kind {doc.kind!r}")
    data = doc.pipeline.to_json(algorithms)
    head = {"format": data.pop("format"), "version": data.pop("version"), "kind": doc.kind}
    if doc.name:
        head["name"] = doc.name
    if doc.description:
        head["description"] = doc.description
    if doc.category:
        head["category"] = doc.category
    for d in data["stages"]:
        if d["kind"] == "file" and d["path"] is not None:
            absolute = Path(d["path"]).absolute()
            d["path"] = _relative(absolute, base_dir) if base_dir is not None else str(absolute)
            d["abs_path"] = str(absolute)
    tail = {"render": doc.render} if doc.render else {}
    return {**head, **data, **tail}


def from_json(data: dict, base_dir: Path | None) -> Document:
    """A document from JSON; relative paths are resolved against `base_dir`."""
    kind = data.get("kind", "pipeline")
    if kind not in KINDS:
        raise PipelineError(f"unknown document kind {kind!r}")
    data = json.loads(json.dumps(data))  # a copy whose paths can be resolved in place
    missing = []
    for d in data.get("stages", []):
        if d.get("kind") == "file" and d.get("path") is not None:
            d["path"] = str(_find(d["path"], d.pop("abs_path", None), base_dir))
            if not Path(d["path"]).exists():
                missing.append(Path(d["path"]))
    pipeline = Pipeline.from_json(data)
    return Document(pipeline, kind, str(data.get("name", "")), str(data.get("description", "")),
                    str(data.get("category", "")).strip(), missing, dict(data.get("render") or {}))


def save(path: str | Path, doc: Document, algorithms: dict[str, Algorithm] | None = None) -> None:
    """Write the document atomically (a partly written file never replaces a good one)."""
    path = Path(path).absolute()
    text = json.dumps(to_json(doc, path.parent, algorithms), indent=1) + "\n"
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load(path: str | Path) -> Document:
    """Read a document. Raises PipelineError (or OSError) if it can't be used at all;
    missing image files are only reported (`Document.missing_files`)."""
    path = Path(path).absolute()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise PipelineError(f"{path.name} is not a pipeline file: {e}") from e
    return from_json(data, path.parent)


def _relative(path: Path, base_dir: Path) -> str:
    try:
        return Path(os.path.relpath(path, base_dir.absolute())).as_posix()
    except ValueError:  # another drive (Windows)
        return str(path)


def _find(saved: str, absolute: str | None, base_dir: Path | None) -> Path:
    """The saved file: relative to the document if it is there, else the absolute path;
    if neither exists, the relative one (so the error names where it was expected)."""
    relative = Path(saved)
    if not relative.is_absolute() and base_dir is not None:
        relative = Path(os.path.normpath(base_dir / relative))
    candidates = [relative] + ([Path(absolute)] if absolute else [])
    return next((c for c in candidates if c.exists()), relative)


# --- templates ---------------------------------------------------------------------

@dataclass(frozen=True)
class TemplateInfo:
    path: Path
    name: str
    description: str
    builtin: bool
    category: str = ""


# Template categories, in menu order; others (the user's own) follow alphabetically,
# then OTHER for templates without one.
CATEGORIES = ("Paint & Draw", "Warp", "Tiles & Shards", "Pixel Sort", "3D Objects", "Combine", "Patterns")
OTHER = "Other"


def template_menu(templates: list[TemplateInfo]) -> list[tuple[str, list[TemplateInfo]]]:
    """Templates grouped by category in menu order, each group built-ins first (as
    `list_templates` orders them) then the user's."""
    groups: dict[str, list[TemplateInfo]] = {}
    for t in templates:
        groups.setdefault(t.category or OTHER, []).append(t)
    extra = sorted((c for c in groups if c not in CATEGORIES and c != OTHER), key=str.lower)
    order = [c for c in CATEGORIES if c in groups] + extra + ([OTHER] if OTHER in groups else [])
    return [(c, sorted(groups[c], key=lambda t: not t.builtin)) for c in order]


def builtin_templates_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "templates"


def user_templates_dir() -> Path:
    env = os.environ.get("IMGFX_TEMPLATES_DIR")
    return Path(env) if env else Path.home() / ".imgfx" / "templates"


def make_template(pipeline: Pipeline, name: str, description: str = "",
                  slots: dict[int, tuple[str, str]] | None = None, category: str = "") -> Document:
    """A template of the pipeline: its file stages become empty slots, named by `slots`
    ({stage id: (slot name, hint)}), else by their current slot name, else Image 1, 2, ..."""
    if not name.strip():
        raise PipelineError("a template needs a name")
    slots = slots or {}
    t = Pipeline.from_json(pipeline.to_json())
    n = 0
    for s in list(t.stages):
        if isinstance(s, FileStage):
            n += 1
            slot, hint = slots.get(s.id, (s.slot or f"Image {n}", s.hint))
            t.stages[t.index(s.id)] = dataclasses.replace(s, path=None, slot=slot, hint=hint)
    return Document(t, "template", name.strip(), description.strip(), category.strip())


def save_template(doc: Document, directory: Path | None = None,
                  algorithms: dict[str, Algorithm] | None = None) -> Path:
    """Save a template as <name>.imgfx in the user templates folder (created if needed)."""
    directory = directory or user_templates_dir()
    directory.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in " -_" else "_" for c in doc.name).strip() or "Template"
    path = directory / f"{safe}{EXTENSION}"
    save(path, doc, algorithms)
    return path


def list_templates(directories: list[tuple[Path, bool]] | None = None) -> list[TemplateInfo]:
    """Templates in (directory, builtin) pairs (default: built-in, then the user's), sorted by
    name within each directory. Unreadable files are logged and skipped."""
    if directories is None:
        directories = [(builtin_templates_dir(), True), (user_templates_dir(), False)]
    found = []
    for directory, builtin in directories:
        infos = []
        for path in sorted(directory.glob(f"*{EXTENSION}")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as e:
                log.warning("Skipping template %s: %s", path.name, e)
                continue
            if data.get("kind") != "template":
                continue
            infos.append(TemplateInfo(path, str(data.get("name") or path.stem),
                                      str(data.get("description", "")), builtin,
                                      str(data.get("category", "")).strip()))
        found += sorted(infos, key=lambda t: t.name.lower())
    return found


def apply_template(doc: Document) -> Pipeline:
    """A new pipeline from a template, with its slots still empty (the user fills them)."""
    if doc.kind != "template":
        raise PipelineError("not a template")
    return Pipeline.from_json(doc.pipeline.to_json())


def append_template(pipeline: Pipeline, doc: Document, algorithms: dict[str, Algorithm]) -> list[int]:
    """Add a template's stages to the end of `pipeline`, fed by its output stage (see
    `Pipeline.append`): the template's first slot becomes the current result, other slots
    are added empty. Returns the ids of the added stages."""
    if doc.kind != "template":
        raise PipelineError("not a template")
    return pipeline.append(doc.pipeline, algorithms, feed=pipeline.output_id())
