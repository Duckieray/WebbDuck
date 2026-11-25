"""Model, LoRA, and embedding registries with auto-discovery."""

from safetensors.torch import safe_open
from pathlib import Path
import json
import os
import re
import threading

# Paths
ROOT = Path(__file__).resolve().parent.parent
MODELS_ROOT = Path(os.getenv("WEBBDUCK_MODELS_DIR", str(ROOT))).expanduser()


def _first_existing(candidates: list[Path]) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _resolve_hf_cache_root() -> Path:
    explicit = os.getenv("WEBBDUCK_HF_CACHE_DIR")
    if explicit:
        value = Path(explicit).expanduser()
        if value.name.lower() == "hub":
            return value
        return value / "hub"

    for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        raw = os.getenv(key)
        if raw:
            value = Path(raw).expanduser()
            if value.name.lower() == "hub":
                return value
            return value / "hub"

    hf_home = os.getenv("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"

    return Path.home() / ".cache" / "huggingface" / "hub"


def _resolve_checkpoint_root() -> Path:
    explicit = os.getenv("WEBBDUCK_CHECKPOINT_DIR")
    if explicit:
        return Path(explicit).expanduser()

    models_root = MODELS_ROOT
    candidates = [
        models_root / "checkpoint" / "sdxl",
        models_root / "checkpoints" / "sdxl",
        models_root / "checkpoint",
        models_root / "checkpoints",
        models_root / "sdxl",
    ]
    return _first_existing(candidates)


def _resolve_lora_root() -> Path:
    explicit = os.getenv("WEBBDUCK_LORA_DIR")
    if explicit:
        return Path(explicit).expanduser()
    models_root = MODELS_ROOT
    candidates = [models_root / "lora", models_root / "loras"]
    return _first_existing(candidates)


def _resolve_embedding_root() -> Path:
    explicit = os.getenv("WEBBDUCK_EMBEDDING_DIR")
    if explicit:
        return Path(explicit).expanduser()
    models_root = MODELS_ROOT
    candidates = [models_root / "embeddings", models_root / "embedding"]
    return _first_existing(candidates)


HF_CACHE = _resolve_hf_cache_root()
CHECKPOINT_ROOT = _resolve_checkpoint_root()
LORA_ROOT = _resolve_lora_root()
LORA_FILE = LORA_ROOT / "loras.json"
EMBEDDING_ROOT = _resolve_embedding_root()
EMBEDDING_FILE = EMBEDDING_ROOT / "embeddings.json"
CHECKPOINTS_FILE = CHECKPOINT_ROOT / "checkpoints.json"

KNOWN_DEFAULTS = {
    "RealVisXL_V5.0": {"steps": 30, "cfg": 6.0},
    "Juggernaut-XI-v11": {"steps": 30, "cfg": 5.0},
    "biglustydonutmixNSFW_v12": {"steps": 30, "cfg": 7.5},
    "stable-diffusion-xl-refiner-1.0": {"steps": 20, "cfg": 5.0},
    "stable-diffusion-xl-base-1.0": {"steps": 30, "cfg": 7.0},
}

_registry_lock = threading.Lock()


def detect_arch(path: Path) -> str | None:
    """Detect model architecture from directory structure."""
    if (path / "text_encoder_2").exists():
        return "sdxl"

    if (path / "model_index.json").exists():
        data = json.loads((path / "model_index.json").read_text())
        cls = data.get("_class_name", "").lower()
        if "xl" in cls:
            return "sdxl"
        if "flux" in cls:
            return "flux"
        return "sd15"

    return None


MOSS_UNSUPPORTED_LORA_ARCH = "moss_image_unsupported"
# The MOSS LoRA loader maps dotted DiT names such as
# ``layers.0.proj.q.lora_A.weight``. Kohya/LyCORIS sliders use underscore names
# such as ``lora_unet_layers_0_proj_qkv``, which it cannot apply.
_MOSS_LORA_KEY = re.compile(r"layers\.\d+\.proj\.(?:q|k|v|o|qkv|ffn_down|ffn_up_gate)\.")


def _moss_lora_keys_supported(keys: list[str]) -> bool:
    return any(_MOSS_LORA_KEY.search(key) for key in keys)


def _lora_namespace_arch(lora_path: Path) -> str | None:
    """Reserve explicit LoRA subdirectories for non-image model families.

    Subdirectory names win over safetensors-key heuristics for adapters whose
    key layout is ambiguous (e.g. Krea and LTX LoRAs). The relative path is
    computed against the *unresolved* path first so that arch namespaces that
    are symlinked outside ``LORA_ROOT`` (e.g. a shared ``ltx`` drive) are still
    recognized; ``resolve()`` is used only as a fallback for callers that pass
    paths that are not literally under the root.
    """
    root = LORA_ROOT.resolve()
    relative = None
    for candidate in (lora_path, lora_path.resolve()):
        try:
            relative = candidate.relative_to(root)
            break
        except (OSError, ValueError):
            continue
    if relative is None or not relative.parts:
        return None
    return {
        "krea": "krea2",
        "ltx": "ltx25",
        "moss": "moss_image",
    }.get(relative.parts[0].lower())


_FLUX2_KLEIN_SINGLE_BLOCKS = 24
_FLUX2_KLEIN_DOUBLE_BLOCKS = 8


def _detect_flux_lora_version(lora_path: Path, keys: list[str]) -> str:
    """Distinguish FLUX.1 from FLUX.2 LoRA by key patterns and tensor shapes.

    ``lora_unet_*`` / ``diffusion_model.*`` prefixes are Kohya/Comfy exports and
    do NOT pin the version — FLUX.1-dev and FLUX.2 Klein both use them, so a
    prefix alone must never decide the architecture.

    Structural module names are authoritative:

    * ``to_qkv_mlp_proj`` (fused single-block attention) and
      ``time_guidance_embed`` (the dedicated Klein time+guidance embedder) only
      exist in FLUX.2.
    * ``guidance_in`` (older exports) and ``time_text_embed`` (current exports)
      carry FLUX.1-dev's guidance embeddings inside the text+time embedder —
      they are FLUX.1 signals, NOT FLUX.2 markers. This is the key guard so a
      FLUX.1-dev LoRA can never register as FLUX.2.

    Block geometry disambiguates Kohya exports: FLUX.1 has 38 single + 19 double
    blocks, FLUX.2 Klein only 24 single + 8 double, so block indexes above the
    Klein counts prove the LoRA targets FLUX.1.

    Same-geometry names finally fall back to tensor shapes: FLUX.1 dev/schnell
    uses hidden_size 3072 while FLUX.2 Klein 9B uses 4096.
    """
    joined = " ".join(keys).lower()

    # --- FLUX.2 exclusive structural module names ---
    if "to_qkv_mlp_proj" in joined or "time_guidance_embed" in joined:
        return "flux2"

    # --- FLUX.1 guidance module names (guidance is embedded inside FLUX.1's
    #     time/text embedder; absent from FLUX.2 which has a dedicated module) ---
    if "guidance_in" in joined or "time_text_embed" in joined:
        return "flux1"

    # --- Block geometry: indexes beyond Klein's 24 single / 8 double blocks
    #     can only fit a FLUX.1 architecture ---
    max_single = max_double = -1
    for key in keys:
        m = re.search(r"single_transformer_blocks[._](\d+)", key)
        if not m:
            m = re.search(r"single_blocks[._](\d+)", key)
        if m:
            max_single = max(max_single, int(m.group(1)))
            continue
        m = re.search(r"(?:transformer_blocks|double_blocks)[._](\d+)", key)
        if m:
            max_double = max(max_double, int(m.group(1)))
    if (
        max_single >= _FLUX2_KLEIN_SINGLE_BLOCKS
        or max_double >= _FLUX2_KLEIN_DOUBLE_BLOCKS
    ):
        return "flux1"

    # --- Generic names — disambiguate by hidden_size tensor shapes ---
    try:
        with safe_open(str(lora_path), framework="pt", device="cpu") as sf:
            for key in keys:
                lowered = key.lower()
                if not (
                    lowered.endswith("lora_a.weight")
                    or lowered.endswith("lora_down.weight")
                ):
                    continue
                # Hidden-size sources only: qkv/fused proj/MLP-gate keys carry
                # 3x/expanded dims and must not feed the classifier. Both the
                # dot naming (img_mlp.0, img_attn.proj) and the lora_unet
                # underscore naming (img_mlp_0) are covered.
                if not any(
                    marker in lowered
                    for marker in (
                        ".to_q.",
                        "proj_in.",
                        ".proj.",
                        "mlp_0.",
                        "mlp.0.",
                        ".to_out.0.",
                    )
                ):
                    continue
                tensor = sf.get_tensor(key)
                if tensor.ndim != 2:
                    continue
                hidden = max(int(tensor.shape[0]), int(tensor.shape[1]))
                if hidden > 3072:
                    return "flux2"
                return "flux1"
    except Exception:
        pass

    # Default: treat unclassifiable transformer-keyed LoRA as generic flux.
    return "flux"


def detect_lora_arch(lora_path: Path) -> str | None:
    """Detect LoRA architecture from namespace first, then safetensors keys.

    Explicit shared-root namespaces are authoritative for non-image adapters.
    Otherwise FLUX exporters use several naming conventions (Diffusers/PEFT,
    Kohya, Comfy-style transformer paths, and model-difference exports), so
    recognize structural FLUX block names without depending on a literal
    ``flux`` token.

    Returns ``"flux1"`` or ``"flux2"`` when the version can be determined, or
    plain ``"flux"`` for unclassifiable FLUX-family LoRAs.
    """
    namespace_arch = _lora_namespace_arch(lora_path)
    if namespace_arch and namespace_arch != "moss_image":
        return namespace_arch

    try:
        with safe_open(lora_path, framework="pt", device="cpu") as f:
            keys = list(f.keys())
            metadata = f.metadata() or {}
    except Exception:
        return namespace_arch

    if namespace_arch == "moss_image":
        return "moss_image" if _moss_lora_keys_supported(keys) else MOSS_UNSUPPORTED_LORA_ARCH

    # Check safetensors metadata first
    base_version = metadata.get("ss_base_model_version", "").lower()
    if "sdxl" in base_version:
        return "sdxl"
    if "sd_1_5" in base_version or "sd15" in base_version or "sd_1.5" in base_version:
        return "sd15"
    if "moss" in base_version:
        return "moss_image"
    if "flux" in base_version or "klein" in base_version:
        # Kohya/ai-toolkit record the base model explicitly (flux1-dev,
        # flux1-schnell, flux2_klein_9b, flux_2_klein_9b). Favor the declared
        # version — it is authoritative — and only fall back to the shape/key
        # detector for a bare "flux" token.
        if any(v in base_version for v in ("flux2", "flux_2", "flux.2", "klein")):
            return "flux2"
        if any(v in base_version for v in ("flux1", "flux_1", "flux.1")):
            return "flux1"
        return _detect_flux_lora_version(lora_path, keys)

    joined = " ".join(keys).lower()
    # MOSS-Image's DiT uses ``layers.N.proj.{q,k,v,o,ffn_down,ffn_up_gate}``.
    # ``proj.ffn_up_gate`` is distinctive enough to separate it from SDXL/FLUX
    # adapters, which name their feed-forwards differently.
    moss_markers = ("proj.ffn_up_gate", "proj.ffn_down", "proj.qkv")
    if "layers." in joined and any(marker in joined for marker in moss_markers):
        return "moss_image"

    flux_markers = (
        "flux",
        "lora_unet_double_blocks",
        "lora_unet_single_blocks",
        "diffusion_model.double_blocks",
        "diffusion_model.single_blocks",
        "transformer.double_blocks",
        "transformer.single_blocks",
        "transformer.transformer_blocks",
        "transformer.single_transformer_blocks",
        # FLUX text/time/guidance embedders — route them into the version
        # detector even when no block-attention keys are present.
        "time_guidance_embed",
        "time_text_embed",
        "guidance_in",
    )
    if any(marker in joined for marker in flux_markers):
        return _detect_flux_lora_version(lora_path, keys)

    # Some Diffusers/PEFT FLUX exports prefix adapter parameters with the module
    # path rather than the architecture name. Require the transformer namespace
    # plus FLUX's block naming to avoid classifying arbitrary transformer LoRAs.
    if "transformer." in joined and (
        "transformer_blocks" in joined or "single_transformer_blocks" in joined
    ):
        return _detect_flux_lora_version(lora_path, keys)

    if "lora_te2_" in joined:
        return "sdxl"

    if "lora_te_" in joined:
        return "sd15"

    # If it only modifies the UNet, try to distinguish SDXL vs SD1.5 by block names
    if "lora_unet_" in joined:
        if "down_blocks_3" in joined or "up_blocks_3" in joined:
            return "sd15"
        # SDXL has down_blocks_0, 1, 2 but not 3
        if "down_blocks_2" in joined or "up_blocks_2" in joined:
            return "sdxl"
        # If it's very shallow, we guess SDXL as it's the most common default
        return "sdxl"

    return None


def detect_lora_trigger(lora_path: Path) -> str | None:
    """Best-effort extraction of a trained trigger word from safetensors metadata.

    LoRAs trained with Kohya/ai-toolkit commonly store the trigger in the
    ``__metadata__`` header. This helper reads only the small header (never the
    tensors) and reports a trigger when a reliable signal is present.

    Sources, in priority order:

    * explicit ``trigger_word``/``ss_trigger_word`` metadata
    * ``ss_tag_frequency`` — a JSON mapping like
      ``{"1_CLASS": {"<token>": <count>, ...}}``; the highest-count non-empty
      inner token is returned
    * ``notes``/``ss_notes`` mentioning ``Trigger word: <token>``

    Returns ``None`` when nothing reliable is found.
    """
    try:
        with safe_open(str(lora_path), framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {}
    except Exception:
        return None

    for key in ("ss_trigger_word", "trigger_word", "trigger"):
        value = meta.get(key)
        if value and str(value).strip():
            return str(value).strip()

    raw = meta.get("ss_tag_frequency")
    if raw:
        try:
            tag_freq = json.loads(raw) if isinstance(raw, str) else raw
        except Exception:
            tag_freq = None
        if isinstance(tag_freq, dict):
            best_token: str | None = None
            best_count = -1.0
            for inner in tag_freq.values():
                if not isinstance(inner, dict):
                    continue
                for token, count in inner.items():
                    token = str(token).strip()
                    if not token:
                        continue
                    if isinstance(count, (int, float)):
                        if count > best_count:
                            best_token, best_count = token, float(count)
                    else:
                        return token if best_token is None else best_token
            if best_token:
                return best_token

    for key in ("notes", "ss_notes", "ss_training_comment"):
        notes = meta.get(key)
        if not notes or not str(notes).strip():
            continue
        match = re.search(
            r"[Tt]rigger\s*[Ww]ord[s]?[:\-]?\s*`?([a-zA-Z0-9_][a-zA-Z0-9_.,+-]*)`?",
            str(notes),
        )
        if match:
            return match.group(1).strip(".,-")

    return None


def detect_embedding_arch(embedding_path: Path) -> str | None:
    """Detect embedding architecture from tensor names.

    Falls back to SDXL when keys are inconclusive.
    """
    if embedding_path.suffix.lower() != ".safetensors":
        # Most modern embeddings in this app are SDXL-focused; allow non-safetensors
        # files to participate with SDXL default unless explicitly changed in JSON.
        return "sdxl"

    try:
        with safe_open(embedding_path, framework="pt", device="cpu") as f:
            keys = list(f.keys())
    except Exception:
        return "sdxl"

    joined = " ".join(keys).lower()

    # Common SD1.x style textual inversion key names.
    if "cond_stage_model" in joined:
        return "sd15"

    # SDXL textual inversion exports frequently include clip_l / clip_g style keys
    # or generic learned-embedding maps that are used with SDXL tokenizers.
    if "clip_g" in joined or "clip_l" in joined or "string_to_param" in joined:
        return "sdxl"

    return "sdxl"


def _is_embedding_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in {".safetensors", ".pt", ".bin"}


def _is_lora_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() == ".safetensors"


def scan_hf_cache():
    """Scan HuggingFace cache for models and LoRAs."""
    models = {}
    loras = {}

    if not HF_CACHE.exists():
        return models, loras

    for repo in HF_CACHE.glob("models--*"):
        snap_root = repo / "snapshots"
        try:
            has_snapshots = snap_root.exists()
        except OSError:
            continue
        if not has_snapshots:
            continue

        try:
            snapshots = list(snap_root.iterdir())
        except OSError:
            continue

        for snap in snapshots:
            # Diffusers checkpoint
            try:
                is_diffusers = (snap / "unet").exists()
            except OSError:
                is_diffusers = False
            if is_diffusers:
                arch = detect_arch(snap)
                if arch:
                    name = repo.name.replace("models--", "").replace("--", "/")
                    models[name] = {
                        "type": "diffusers",
                        "arch": arch,
                        "path": snap,
                        "source": "hf_cache",
                    }

            # LoRAs
            try:
                safetensors_files = list(snap.glob("*.safetensors"))
            except OSError:
                safetensors_files = []

            for f in safetensors_files:
                try:
                    size_ok = f.stat().st_size < 1.5 * 1024**3
                    is_unet_dir = (f.parent / "unet").exists()
                except OSError:
                    continue
                if size_ok and not is_unet_dir:
                    arch = detect_lora_arch(f)
                    if arch:
                        loras[f.stem] = {
                            "path": f,
                            "arch": arch,
                            "trigger": None,
                            "weight": 1.0,
                            "description": f"HF cache LoRA ({arch})",
                            "source": "hf_cache",
                        }

    return models, loras


def discover_local_models():
    """Discover locally stored models."""
    models = {}

    if not CHECKPOINT_ROOT.exists():
        return models

    def _walk_checkpoints(current_dir: Path):
        for item in current_dir.iterdir():
            # Single-file checkpoint
            if item.is_file() and item.suffix == ".safetensors":
                models[item.stem] = {
                    "type": "single",
                    "arch": "sdxl",
                    "path": item,
                    "source": "local",
                }

            # Diffusers folder
            elif item.is_dir():
                unet = item / "unet"
                if (unet / "config.json").exists():
                    models[item.name] = {
                        "type": "diffusers",
                        "arch": detect_arch(item),
                        "path": item,
                        "source": "local",
                    }
                else:
                    _walk_checkpoints(item)

    _walk_checkpoints(CHECKPOINT_ROOT)

    return models


def ensure_lora_registry():
    """Create initial LoRA registry if missing."""
    LORA_ROOT.mkdir(exist_ok=True, parents=True)

    if LORA_FILE.exists():
        return

    registry = {}

    for f in sorted(LORA_ROOT.rglob("*"), key=lambda p: p.name.lower()):
        if not _is_lora_file(f):
            continue
        key = f.stem
        if key in registry:
            continue
        registry[key] = {
            "file": f.relative_to(LORA_ROOT).as_posix(),
            "trigger": detect_lora_trigger(f),
            "weight": 1.0,
            "description": "",
        }

    if registry:
        LORA_FILE.write_text(json.dumps(registry, indent=2))


def ensure_embedding_registry():
    """Create initial embedding registry if missing."""
    EMBEDDING_ROOT.mkdir(exist_ok=True, parents=True)

    if EMBEDDING_FILE.exists():
        return

    registry = {}
    for f in sorted(EMBEDDING_ROOT.rglob("*"), key=lambda p: p.name.lower()):
        if not _is_embedding_file(f):
            continue
        arch = detect_embedding_arch(f)
        if not arch:
            continue
        registry[f.stem] = {
            "file": f.relative_to(EMBEDDING_ROOT).as_posix(),
            "token": f.stem,
            "description": "",
        }

    if registry:
        EMBEDDING_FILE.write_text(json.dumps(registry, indent=2))


def sync_lora_registry_file():
    """Ensure new local .safetensors files are reflected in loras.json.

    Newly discovered LoRAs (and any existing entries with an unset trigger) get
    a best-effort trigger auto-assigned from their trained metadata via
    :func:`detect_lora_trigger`. Only previously-unset triggers are filled in;
    manually-defined triggers are never overwritten.

    Entries whose stored ``file`` path no longer resolves are healed in place
    when a unique file with the same stem exists elsewhere under ``LORA_ROOT``
    (e.g. after lora files were reorganized into arch subdirectories). Dead
    entries are left untouched so a temporarily-unmounted volume never wipes
    curated metadata.
    """
    LORA_ROOT.mkdir(exist_ok=True, parents=True)
    if LORA_FILE.exists():
        try:
            data = json.loads(LORA_FILE.read_text())
        except Exception:
            data = {}
    else:
        data = {}

    by_stem = {f.stem: f for f in LORA_ROOT.rglob("*.safetensors")}

    changed = False
    for f in sorted(LORA_ROOT.rglob("*"), key=lambda p: p.name.lower()):
        if not _is_lora_file(f):
            continue
        key = f.stem
        if key not in data:
            data[key] = {
                "file": f.relative_to(LORA_ROOT).as_posix(),
                "trigger": detect_lora_trigger(f),
                "weight": 1.0,
                "description": "",
            }
            changed = True
            continue

        entry = data[key]
        stored = entry.get("file")
        if stored and not (LORA_ROOT / stored).exists():
            # Stale path: the file moved (or the registry was written under a
            # different root). Point the entry at the uniquely-matching file.
            real = by_stem.get(key)
            if real is not None:
                entry["file"] = real.relative_to(LORA_ROOT).as_posix()
                changed = True

        # Backfill an unset trigger from trained metadata (never overwrite a set one).
        if not entry.get("trigger"):
            detected = detect_lora_trigger(f)
            if detected:
                entry["trigger"] = detected
                changed = True

    if changed:
        LORA_FILE.write_text(json.dumps(data, indent=2))


def sync_embedding_registry_file():
    """Ensure new local embedding files are reflected in embeddings.json."""
    EMBEDDING_ROOT.mkdir(exist_ok=True, parents=True)
    if EMBEDDING_FILE.exists():
        try:
            data = json.loads(EMBEDDING_FILE.read_text())
        except Exception:
            data = {}
    else:
        data = {}

    changed = False
    for f in sorted(EMBEDDING_ROOT.rglob("*"), key=lambda p: p.name.lower()):
        if not _is_embedding_file(f):
            continue
        key = f.stem
        if key in data:
            continue
        arch = detect_embedding_arch(f)
        if not arch:
            continue
        data[key] = {
            "file": f.relative_to(EMBEDDING_ROOT).as_posix(),
            "token": key,
            "description": "",
        }
        changed = True

    if changed:
        EMBEDDING_FILE.write_text(json.dumps(data, indent=2))


def load_lora_registry():
    """Load local LoRA registry."""
    if not LORA_FILE.exists():
        return {}

    try:
        data = json.loads(LORA_FILE.read_text())
    except Exception:
        data = {}
    registry = {}

    for name, cfg in data.items():
        file_value = cfg.get("file")
        if not file_value:
            continue
        file_path = LORA_ROOT / file_value

        if not file_path.exists():
            continue

        registry[name] = {
            "path": file_path,
            "arch": cfg.get("arch") or detect_lora_arch(file_path) or "unknown",
            "trigger": cfg.get("trigger"),
            "weight": float(cfg.get("weight", 1.0)),
            "description": cfg.get("description", ""),
            "source": "local",
        }

    return registry


def load_embedding_registry():
    """Load local embedding registry."""
    if not EMBEDDING_FILE.exists():
        return {}

    data = json.loads(EMBEDDING_FILE.read_text())
    registry = {}

    for name, cfg in data.items():
        file_path = EMBEDDING_ROOT / cfg["file"]
        if not file_path.exists():
            raise FileNotFoundError(f"Embedding file not found for '{name}': {file_path}")

        registry[name] = {
            "path": file_path,
            "arch": cfg.get("arch") or detect_embedding_arch(file_path) or "sdxl",
            "token": cfg.get("token") or name,
            "description": cfg.get("description", ""),
            "source": "local",
        }

    return registry


ensure_lora_registry()
ensure_embedding_registry()

def ensure_model_registry():
    """Create initial model registry if missing and sync with disk."""
    CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)

    disk_models = discover_local_models()
    hf_models, _ = scan_hf_cache()
    return merge_model_registry(disk_models, hf_models, persist=True)


def merge_model_registry(disk_models: dict, hf_models: dict, persist: bool = True) -> dict:
    """Merge discovered models with persisted defaults."""
    all_discovered = {**disk_models, **hf_models}

    if CHECKPOINTS_FILE.exists():
        saved_data = json.loads(CHECKPOINTS_FILE.read_text())
    else:
        saved_data = {}

    final_registry = {}
    for name, info in all_discovered.items():
        merged = dict(info)
        if name in saved_data:
            merged["defaults"] = saved_data[name].get("defaults", {})
        else:
            defaults = {}
            for key, val in KNOWN_DEFAULTS.items():
                if key in name:
                    defaults = val
                    break
            merged["defaults"] = defaults
        final_registry[name] = merged

    if persist:
        to_save = {
            name: {"defaults": info.get("defaults", {})}
            for name, info in final_registry.items()
        }
        existing_save = {}
        if CHECKPOINTS_FILE.exists():
            try:
                existing_save = json.loads(CHECKPOINTS_FILE.read_text())
            except Exception:
                existing_save = {}
        if to_save != existing_save:
            CHECKPOINTS_FILE.write_text(json.dumps(to_save, indent=2))

    return final_registry


def refresh_registries() -> bool:
    """Refresh model/LoRA/embedding registries in place; returns True when changed."""
    with _registry_lock:
        ensure_lora_registry()
        ensure_embedding_registry()
        sync_lora_registry_file()
        sync_lora_meta_triggers()
        sync_embedding_registry_file()
        local_models = discover_local_models()
        new_models = merge_model_registry(local_models, _HF_MODELS, persist=True)
        new_loras = {**load_lora_registry(), **_HF_LORAS}
        new_embeddings = {**load_embedding_registry(), **_HF_EMBEDDINGS}

        models_changed = _registry_signature(MODEL_REGISTRY) != _registry_signature(new_models)
        loras_changed = _registry_signature(LORA_REGISTRY) != _registry_signature(new_loras)
        embeddings_changed = _registry_signature(EMBEDDING_REGISTRY) != _registry_signature(new_embeddings)
        changed = models_changed or loras_changed or embeddings_changed

        if changed:
            MODEL_REGISTRY.clear()
            MODEL_REGISTRY.update(new_models)
            LORA_REGISTRY.clear()
            LORA_REGISTRY.update(new_loras)
            EMBEDDING_REGISTRY.clear()
            EMBEDDING_REGISTRY.update(new_embeddings)

        return changed


def _registry_signature(data: dict):
    """Stable signature for change detection."""
    return tuple(
        sorted((k, repr(v)) for k, v in data.items())
    )


def sync_lora_meta_triggers():
    """Mirror registry trigger words into the rich metastore for LoRAs.

    Keeps ``webbduck_meta/loras.json`` in sync with the runtime registry's
    trigger words (whether manually set there or auto-detected). Only fills a
    metastore trigger when the metastore entry currently has none, so richer
    hand-edited metadata triggers are preserved.
    """
    try:
        from models.metastore import meta_store, reload_meta
    except Exception:
        return

    updated = False
    for name, entry in load_lora_registry().items():
        trigger = entry.get("trigger")
        if not trigger:
            continue
        try:
            meta = meta_store._loras.get(name)
        except Exception:
            meta = None
        if meta is not None and meta.trigger:
            continue
        try:
            if meta_store.update_lora_meta(name, trigger=trigger):
                updated = True
        except Exception:
            continue

    if updated:
        try:
            reload_meta()
        except Exception:
            pass


_HF_MODELS, _HF_LORAS = scan_hf_cache()
_HF_EMBEDDINGS = {}
MODEL_REGISTRY = merge_model_registry(discover_local_models(), _HF_MODELS, persist=True)
sync_lora_registry_file()
sync_lora_meta_triggers()
sync_embedding_registry_file()
LORA_REGISTRY = {**load_lora_registry(), **_HF_LORAS}
EMBEDDING_REGISTRY = {**load_embedding_registry(), **_HF_EMBEDDINGS}
