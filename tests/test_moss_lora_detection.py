from __future__ import annotations

from pathlib import Path

from models import registry as asset_registry


class _FakeSafeOpen:
    def __init__(self, keys):
        self._keys = keys

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def keys(self):
        return self._keys

    def metadata(self):
        return {}


def _detect_in_moss_folder(monkeypatch, keys):
    monkeypatch.setattr(asset_registry, "_lora_namespace_arch", lambda _p: "moss_image")
    monkeypatch.setattr(
        asset_registry, "safe_open", lambda *_a, **_k: _FakeSafeOpen(keys)
    )
    return asset_registry.detect_lora_arch(Path("MOSS_age_slider.safetensors"))


def test_moss_folder_lora_with_dotted_dit_keys_stays_moss(monkeypatch):
    keys = [
        "diffusion_model.layers.0.proj.q.lora_A.weight",
        "diffusion_model.layers.0.proj.q.lora_B.weight",
        "diffusion_model.layers.12.proj.ffn_down.lora_A.weight",
    ]
    assert _detect_in_moss_folder(monkeypatch, keys) == "moss_image"


def test_moss_folder_kohya_slider_is_marked_unsupported(monkeypatch):
    keys = [
        "lora_unet_layers_0_proj_ffn_down.alpha",
        "lora_unet_layers_0_proj_ffn_up_gate.alpha",
        "lora_unet_layers_0_proj_qkv.alpha",
    ]
    arch = _detect_in_moss_folder(monkeypatch, keys)
    assert arch == asset_registry.MOSS_UNSUPPORTED_LORA_ARCH


def test_unsupported_moss_lora_matches_no_checkpoint():
    from server.app import _lora_matches_arch

    unsupported = asset_registry.MOSS_UNSUPPORTED_LORA_ARCH
    for checkpoint_arch in ("moss_image", "sdxl", "flux", "krea2"):
        assert not _lora_matches_arch(unsupported, checkpoint_arch, {"flux"})


def test_moss_folder_read_failure_keeps_namespace_arch(monkeypatch):
    monkeypatch.setattr(asset_registry, "_lora_namespace_arch", lambda _p: "moss_image")

    def boom(*_a, **_k):
        raise OSError("unreadable")

    monkeypatch.setattr(asset_registry, "safe_open", boom)
    assert asset_registry.detect_lora_arch(Path("x.safetensors")) == "moss_image"
