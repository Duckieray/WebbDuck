"""Optional face swap applied to finished images, for any checkpoint.

The generation keeps its prompt, LoRAs and composition. After the backend returns
its images, the largest face in each image is replaced with the face of the
reference photo (InsightFace ``inswapper_128``). Because the face comes from the
reference and not from the prompt, prompts that would otherwise pull the
likeness away can stay as they are.

The swap model is not bundled. Download ``inswapper_128.onnx`` and place it in
``~/.insightface/models/`` or point ``WEBBDUCK_FACE_SWAP_MODEL`` at it. Check the
model's license before enabling this for public or commercial use.

The pass is best-effort: an image with no detectable face, a missing model, or a
failure inside one image returns that image unchanged and records a note in the
generation metadata. It never fails the generation.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

MODEL_ENV = "WEBBDUCK_FACE_SWAP_MODEL"
DEFAULT_MODEL_NAME = "inswapper_128.onnx"
INSIGHTFACE_ROOT = Path.home() / ".insightface"

_lock = threading.Lock()
_analyzer: Any = None
_swapper: Any = None


class FaceSwapUnavailable(RuntimeError):
    """The swap model or the face detector cannot be loaded."""


def normalize_face_swap_request(raw: Any) -> dict[str, Any] | None:
    """Return the normalized face swap request, or None when it is off."""
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"face_swap must be JSON: {exc}") from exc
    if not isinstance(raw, dict) or not raw.get("enabled"):
        return None
    reference = str(raw.get("reference_image") or "").strip()
    if not reference:
        raise ValueError("face_swap.reference_image is required when face swap is enabled")
    path = Path(reference).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"face swap reference image does not exist: {reference}")
    return {"enabled": True, "reference_image": str(path.resolve())}


def _model_path() -> Path:
    explicit = os.getenv(MODEL_ENV, "").strip()
    path = Path(explicit).expanduser() if explicit else INSIGHTFACE_ROOT / "models" / DEFAULT_MODEL_NAME
    if not path.is_file():
        raise FaceSwapUnavailable(
            f"face swap model not found at {path}. Download {DEFAULT_MODEL_NAME} into "
            f"{INSIGHTFACE_ROOT / 'models'} or set {MODEL_ENV}."
        )
    return path


def _load_models() -> tuple[Any, Any]:
    global _analyzer, _swapper
    with _lock:
        if _analyzer is None or _swapper is None:
            model_path = _model_path()
            from insightface.app import FaceAnalysis
            from insightface.model_zoo import get_model

            analyzer = FaceAnalysis(
                name="buffalo_l",
                root=str(INSIGHTFACE_ROOT),
                providers=["CPUExecutionProvider"],
            )
            analyzer.prepare(ctx_id=-1, det_size=(640, 640))
            _swapper = get_model(str(model_path), providers=["CPUExecutionProvider"])
            _analyzer = analyzer
        return _analyzer, _swapper


def _largest_face(faces: list[Any]) -> Any:
    return max(faces, key=lambda face: (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]))


def apply_face_swap(images: list[Any], request: dict[str, Any]) -> tuple[list[Any], dict[str, Any]]:
    """Swap the largest face of each PIL image for the reference face."""
    notes: dict[str, Any] = {
        "reference_image": request["reference_image"],
        "swapped": 0,
        "skipped": 0,
    }
    try:
        analyzer, swapper = _load_models()
    except Exception as exc:
        notes["error"] = str(exc)
        return images, notes

    import cv2
    import numpy as np
    from PIL import Image

    reference = cv2.imread(request["reference_image"])
    if reference is None:
        notes["error"] = "face swap reference image cannot be decoded"
        return images, notes
    reference_faces = analyzer.get(reference)
    if not reference_faces:
        notes["error"] = "no face detected in the face swap reference image"
        return images, notes
    source = _largest_face(reference_faces)

    output = []
    for image in images:
        try:
            bgr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
            faces = analyzer.get(bgr)
            if not faces:
                output.append(image)
                notes["skipped"] += 1
                continue
            swapped = swapper.get(bgr, _largest_face(faces), source, paste_back=True)
            output.append(Image.fromarray(cv2.cvtColor(swapped, cv2.COLOR_BGR2RGB)))
            notes["swapped"] += 1
        except Exception as exc:
            output.append(image)
            notes.setdefault("errors", []).append(str(exc))
            notes["skipped"] += 1
    return output, notes
