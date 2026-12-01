from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from core import face_swap


class _Face:
    def __init__(self, box):
        self.bbox = np.array(box, dtype=np.float32)


class _FakeAnalyzer:
    def __init__(self, faces_by_shape):
        self.faces_by_shape = faces_by_shape

    def get(self, bgr):
        return list(self.faces_by_shape.get(bgr.shape[:2], []))


class _FakeSwapper:
    def __init__(self):
        self.calls = 0

    def get(self, bgr, target, source, paste_back=True):
        self.calls += 1
        out = bgr.copy()
        out[:] = (10, 200, 30)
        return out


def _reference(tmp_path, size=(64, 48)):
    path = tmp_path / "persona.png"
    Image.new("RGB", size, "white").save(path)
    return path


def test_normalize_returns_none_when_disabled(tmp_path):
    assert face_swap.normalize_face_swap_request("") is None
    assert face_swap.normalize_face_swap_request({"enabled": False}) is None


def test_normalize_requires_an_existing_reference(tmp_path):
    with pytest.raises(ValueError, match="reference_image is required"):
        face_swap.normalize_face_swap_request({"enabled": True})
    with pytest.raises(FileNotFoundError):
        face_swap.normalize_face_swap_request(
            {"enabled": True, "reference_image": str(tmp_path / "missing.png")}
        )


def test_normalize_parses_json_and_resolves_path(tmp_path):
    ref = _reference(tmp_path)
    parsed = face_swap.normalize_face_swap_request(
        f'{{"enabled": true, "reference_image": "{ref}"}}'
    )
    assert parsed == {"enabled": True, "reference_image": str(ref.resolve())}


def test_normalize_rejects_invalid_json():
    with pytest.raises(ValueError, match="must be JSON"):
        face_swap.normalize_face_swap_request("{not json")


def test_swap_replaces_the_face_when_one_is_detected(tmp_path, monkeypatch):
    ref = _reference(tmp_path)
    request = face_swap.normalize_face_swap_request(
        {"enabled": True, "reference_image": str(ref)}
    )
    target = Image.new("RGB", (32, 24), "black")
    swapper = _FakeSwapper()
    analyzer = _FakeAnalyzer({
        (48, 64): [_Face((0, 0, 60, 40))],
        (24, 32): [_Face((4, 4, 20, 20)), _Face((0, 0, 8, 8))],
    })
    monkeypatch.setattr(face_swap, "_load_models", lambda: (analyzer, swapper))

    out, notes = face_swap.apply_face_swap([target], request)

    assert notes["swapped"] == 1
    assert notes["skipped"] == 0
    assert swapper.calls == 1
    # The fake swapper writes BGR (10, 200, 30); the output is RGB again.
    assert out[0].getpixel((0, 0)) == (30, 200, 10)


def test_swap_keeps_images_without_a_face(tmp_path, monkeypatch):
    ref = _reference(tmp_path)
    request = face_swap.normalize_face_swap_request(
        {"enabled": True, "reference_image": str(ref)}
    )
    target = Image.new("RGB", (32, 24), "black")
    swapper = _FakeSwapper()
    analyzer = _FakeAnalyzer({(48, 64): [_Face((0, 0, 60, 40))]})
    monkeypatch.setattr(face_swap, "_load_models", lambda: (analyzer, swapper))

    out, notes = face_swap.apply_face_swap([target], request)

    assert notes["swapped"] == 0
    assert notes["skipped"] == 1
    assert swapper.calls == 0
    assert out[0] is target


def test_missing_model_returns_images_unchanged_with_a_note(tmp_path, monkeypatch):
    ref = _reference(tmp_path)
    request = face_swap.normalize_face_swap_request(
        {"enabled": True, "reference_image": str(ref)}
    )
    target = Image.new("RGB", (32, 24), "black")
    monkeypatch.setenv(face_swap.MODEL_ENV, str(tmp_path / "absent.onnx"))
    face_swap._analyzer = None
    face_swap._swapper = None

    out, notes = face_swap.apply_face_swap([target], request)

    assert out[0] is target
    assert "face swap model not found" in notes["error"]


def test_reference_without_a_face_is_reported(tmp_path, monkeypatch):
    ref = _reference(tmp_path)
    request = face_swap.normalize_face_swap_request(
        {"enabled": True, "reference_image": str(ref)}
    )
    target = Image.new("RGB", (32, 24), "black")
    analyzer = _FakeAnalyzer({})
    monkeypatch.setattr(face_swap, "_load_models", lambda: (analyzer, _FakeSwapper()))

    out, notes = face_swap.apply_face_swap([target], request)

    assert out[0] is target
    assert "no face detected in the face swap reference" in notes["error"]
