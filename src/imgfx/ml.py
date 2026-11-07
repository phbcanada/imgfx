"""Machine-learning models for algorithms: device, input conversion, model registry.

PyTorch and the other ML packages are an optional extra (`pip install -e .[ml]`).
Nothing here imports them until a model is asked for, so algorithm files can import
this module freely; without the extra, `model()` raises `MLUnavailable` with a clear
message, which the GUI shows as the stage's error.

Models are listed in `REGISTRY`, each pinned to a commit of its Hugging Face
repository with the SHA-256 of its weights file and its licence. Weights are
downloaded on first use into the Hugging Face cache (~/.cache/huggingface), never
into the repository, checked against the recorded hash, and kept loaded for the session.

Models expect display-referred sRGB in 0..1, not our linear premultiplied data:
`to_display` and `normalize` convert, and `resize` moves between the canvas and a
model's input size.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from imgfx import fields
from imgfx.color import linear_to_srgb
from imgfx.filters import unpremultiply

log = logging.getLogger(__name__)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


class MLUnavailable(Exception):
    """The ml extra (or one of its packages) is not installed."""


class ModelError(Exception):
    """A model could not be downloaded, verified or loaded."""


@dataclass(frozen=True)
class ModelInfo:
    name: str
    repo: str                 # Hugging Face repository
    revision: str             # commit, so the weights never change under us
    weights: str              # weights file in the repository
    sha256: str               # of the weights file
    licence: str
    source: str               # where the model comes from (paper / project)
    packages: tuple[str, ...]  # Python modules it needs (all in the ml extra)
    load: Callable[[ModelInfo, Path], Any]


def _load_depth_anything(info: ModelInfo, weights: Path) -> Any:
    import torch
    from transformers import AutoModelForDepthEstimation

    net = AutoModelForDepthEstimation.from_pretrained(info.repo, revision=info.revision, use_safetensors=True)
    return net.to(device()).eval().requires_grad_(False), torch


def _load_onnx(info: ModelInfo, weights: Path) -> Any:
    import onnxruntime as ort

    # CPU: CoreML doesn't support every op these models use, and falling back per op is slow.
    return ort.InferenceSession(str(weights), providers=["CPUExecutionProvider"])


REGISTRY: dict[str, ModelInfo] = {
    m.name: m
    for m in (
        ModelInfo(
            name="depth-anything-v2-small",
            repo="depth-anything/Depth-Anything-V2-Small-hf",
            revision="5426e4f0f36572d16453bbda7a8389317b1bef99",
            weights="model.safetensors",
            sha256="3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70",
            licence="Apache-2.0",
            source="Depth Anything V2 (Yang et al. 2024), github.com/DepthAnything/Depth-Anything-V2",
            packages=("torch", "transformers", "huggingface_hub"),
            load=_load_depth_anything,
        ),
        ModelInfo(
            name="birefnet-lite",
            repo="onnx-community/BiRefNet_lite-ONNX",
            revision="de15b22ba131738a16dff04aab8bdf8dc32e3ac1",
            weights="onnx/model.onnx",
            sha256="5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333",
            licence="MIT",
            source="BiRefNet (Zheng et al. 2024), github.com/ZhengPeng7/BiRefNet; ONNX export by onnx-community",
            packages=("onnxruntime", "huggingface_hub"),
            load=_load_onnx,
        ),
    )
}

_loaded: dict[str, Any] = {}
_hashes: dict[str, str] = {}
_requested: list[str] = []  # every model() call's name, in order
_lock = threading.Lock()
_memo: OrderedDict[tuple, np.ndarray] = OrderedDict()
MEMO_SIZE = 4  # model outputs kept by `memo`


def require(*modules: str) -> None:
    """Raise MLUnavailable unless every module can be imported."""
    for name in modules:
        try:
            importlib.import_module(name)
        except ImportError as e:
            raise MLUnavailable(f"needs the ml extra ({name} is missing): pip install -e '.[ml]'") from e


def device() -> Any:
    """torch.device: MPS when available, otherwise CPU."""
    require("torch")
    import torch

    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def weights_path(name: str) -> Path:
    """The model's weights in the Hugging Face cache, downloaded and verified if needed."""
    info = REGISTRY[name]
    require("huggingface_hub")
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    cached = try_to_load_from_cache(info.repo, info.weights, revision=info.revision)
    if not isinstance(cached, str):
        log.info("Downloading %s weights from %s (first use; %s licence) ...", name, info.repo, info.licence)
    try:
        path = Path(hf_hub_download(info.repo, info.weights, revision=info.revision))
    except Exception as e:
        raise ModelError(f"could not download {name} from {info.repo}: {e}") from e
    if name not in _hashes:
        _hashes[name] = _sha256(path)
        if _hashes[name] != info.sha256:
            raise ModelError(f"{name}: weights hash {_hashes[name]} does not match the registry ({info.sha256})")
    return path


def model(name: str) -> Any:
    """The loaded model `name` (see REGISTRY), kept in memory for the session."""
    if name not in REGISTRY:
        raise ModelError(f"unknown model {name!r}; known: {sorted(REGISTRY)}")
    info = REGISTRY[name]
    require(*info.packages)
    with _lock:
        _requested.append(name)
        if name not in _loaded:
            path = weights_path(name)
            log.info("Loading model %s", name)
            try:
                _loaded[name] = info.load(info, path)
            except Exception as e:
                raise ModelError(f"could not load {name}: {type(e).__name__}: {e}") from e
        return _loaded[name]


def requests() -> int:
    """How many times `model()` has been called; with `requested_since`, a render sidecar
    records which models the render used."""
    with _lock:
        return len(_requested)


def requested_since(count: int) -> list[str]:
    """The models asked for since `requests()` returned `count`, sorted."""
    with _lock:
        return sorted(set(_requested[count:]))


def memo(name: str, x: np.ndarray, compute: Callable[[], np.ndarray]) -> np.ndarray:
    """`compute()` (a model's output for input `x`), remembered for the last MEMO_SIZE
    inputs. A slow model's stage can then offer cheap parameters (e.g. invert) without
    re-running the model when only they change. Keyed by the model and a hash of `x`'s
    bytes; returns a read-only array."""
    key = (name, x.shape, x.dtype.str, hashlib.sha1(np.ascontiguousarray(x).data).hexdigest())
    with _lock:
        if key in _memo:
            _memo.move_to_end(key)
            return _memo[key]
    out = np.asarray(compute())
    out.flags.writeable = False
    with _lock:
        _memo[key] = out
        while len(_memo) > MEMO_SIZE:
            _memo.popitem(last=False)
    return out


def describe(name: str) -> dict[str, str]:
    """What a sidecar records about a model: name, source, revision, licence, weights hash."""
    info = REGISTRY[name]
    return {"name": name, "repo": info.repo, "revision": info.revision, "licence": info.licence,
            "weights_sha256": info.sha256, "source": info.source}


# --- conversions ------------------------------------------------------------------

def to_display(image: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Linear premultiplied rgb/rgba -> (display sRGB rgb in 0..1, alpha or None).

    Colour is unpremultiplied, clipped to 0..1 and encoded with the sRGB curve, as
    a model trained on ordinary photos expects. Transparent pixels become black."""
    rgb, alpha = unpremultiply(image)
    return linear_to_srgb(np.clip(rgb, 0, 1)).astype(np.float32), alpha


def normalize(rgb: np.ndarray, mean: np.ndarray = IMAGENET_MEAN, std: np.ndarray = IMAGENET_STD) -> np.ndarray:
    """H×W×3 display rgb -> 1×3×H×W float32, normalised (ImageNet statistics by default)."""
    x = (rgb - mean) / std
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


def resize(arr: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize an image or scalar map between the canvas and a model's size (imgfx.fields.resize)."""
    return fields.resize(np.ascontiguousarray(arr, np.float32), width, height)
