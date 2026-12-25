"""Sort stable, individually identifiable model files into configured roots."""

from ruinedfooocus.core.model_folders import path_fits
import errno
import os
from pathlib import Path
import re
import shutil
import stat
import struct
from tempfile import TemporaryDirectory
import time

from ruinedfooocus.core.model_formats import NATIVE_STATE_DICT_SUFFIXES, is_safetensors
from ruinedfooocus.features.models.model_identity import cached_file_sha256, file_signature
from ruinedfooocus.features.models.model_registry import RegistryError, load_registry


MODEL_SUFFIXES = (*NATIVE_STATE_DICT_SUFFIXES, ".gguf")
SIDECAR_SUFFIXES = (
    ".civitai.info",
    ".json",
    ".txt",
    ".jpeg",
    ".jpg",
    ".png",
    ".gif",
    ".webp",
    ".preview.jpeg",
    ".preview.jpg",
    ".preview.png",
    ".preview.gif",
    ".preview.webp",
)
PUBLISHER_CATEGORIES = {
    "Checkpoint": "checkpoints",
    "LORA": "loras",
    "DoRA": "loras",
    "LoCon": "loras",
    "TextualInversion": "embeddings",
    "Controlnet": "controlnet",
    "Hypernetwork": "hypernetworks",
    "Upscaler": "upscale_models",
}
# An upscaler is read with spandrel (as ComfyUI loads it) only up to this size.
UPSCALER_MAX_BYTES = 2 << 30
# Globals a hypernetwork's pickle may name; anything else is not inspected further.
_HYPERNETWORK_GLOBALS = {
    "collections OrderedDict",
    "torch._utils _rebuild_tensor_v2",
    "torch._utils _rebuild_parameter",
    "torch FloatStorage",
    "torch HalfStorage",
    "torch BFloat16Storage",
    "torch DoubleStorage",
    "builtins set",
    "__builtin__ set",
}
# Cross-attention widths of SD 1.x/2.x hypernetworks (their top-level keys).
_HYPERNETWORK_DIMS = {320, 640, 768, 1024, 1280}
LOCAL_UTILITY_CATEGORIES = {
    "DepthAnything3": "geometry_estimation",
    "RT_DETR_v4": "checkpoints",
    "SAM3": "checkpoints",
    "SAM31": "checkpoints",
}
FLAT_CATEGORIES = {"background_removal", "faceswap"}


JOURNAL_NAME = "model-inbox-journal.jsonl"
# GGUF drafters llama.cpp runs beside a chat model (--model-draft, --spec-type).
DRAFT_ARCHITECTURES = {"dflash", "dflash2", "dspark", "eagle3"}
# The live sorter, so Settings > Model Library can show why files stay.
ACTIVE = {"sorter": None}


def referrer_domain(path):
    """The site a file was downloaded from (Windows' Zone.Identifier): the host
    only, never the URL with its query or token."""
    from urllib.parse import urlsplit

    try:
        text = Path(str(path) + ":Zone.Identifier").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "ReferrerUrl" and value.strip():
            return urlsplit(value.strip()).hostname
    return None


def journal_path(manager):
    return Path(manager.model_paths["cache_path"]) / JOURNAL_NAME


def read_journal(manager, limit=5000):
    """The moves Autodetect made, oldest first (kept across restarts)."""
    import json

    try:
        lines = journal_path(manager).read_text(encoding="utf-8").splitlines()[-limit:]
    except OSError:
        return []
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("target"):
            rows.append(row)
    return rows


def _record_move(manager, source, target, category, media):
    import json

    row = {
        "time": time.time(),
        "source": str(source),
        "target": str(target),
        "bytes": target.stat().st_size,
        "category": category,
        "media": media,
        "referrer": referrer_domain(target),
    }
    try:
        path = journal_path(manager)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
    except OSError as error:  # The move stands; only its record is missing.
        print(f"Model Inbox could not record moving {target.name}: {error}")


def _signature(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError("not a regular local file")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _image_category(header, gguf_arch=None):
    from ruinedfooocus.features.models.model_architecture import inspect_tensor_model
    from ruinedfooocus.features.models.image_components import (
        ALIASES,
        GGUF_ARCHITECTURES,
        known_architecture,
    )

    from ruinedfooocus.features.models.model_architecture import native_detector_ready

    image = inspect_tensor_model(header, include_config=True) if native_detector_ready() else None
    if image:
        native_class = image["native_class"]
        if native_class == "MiniMaxH3Image":
            return "diffusion_models"
        if native_class in LOCAL_UTILITY_CATEGORIES:
            return LOCAL_UTILITY_CATEGORIES[native_class] if gguf_arch is None else None
        architecture = image["architecture"]
        family = ALIASES.get(architecture, architecture)
        if known_architecture(family):
            if family in {"HunyuanImage21Refiner"}:
                return "checkpoints"
            embedded = (*image["vae_prefixes"], *image["text_encoder_prefixes"])
            if any(prefix and name.startswith(prefix) for prefix in embedded for name in header):
                return "checkpoints"
            return "diffusion_models"
    if gguf_arch in GGUF_ARCHITECTURES:
        return "diffusion_models"
    return None


def _adapter_keys(keys):
    """A LoRA or LyCORIS adapter (LoRA, LoCon, LoHa, LoKr, full diff), as ComfyUI's
    LoRA loader reads them."""
    for name in keys:
        for first, second in (
            (".lora_down.weight", ".lora_up.weight"),
            (".lora_A.weight", ".lora_B.weight"),
            (".hada_w1_a", ".hada_w2_a"),  # LoHa
        ):
            if name.endswith(first) and name.removesuffix(first) + second in keys:
                return True
        if name.endswith((".lokr_w1", ".lokr_w1_a")):  # LoKr
            stem = name.rsplit(".", 1)[0]
            if f"{stem}.lokr_w2" in keys or f"{stem}.lokr_w2_a" in keys:
                return True
    return False


def _pickle_facts(path):
    """(globals named, strings, small ints) of a Torch zip archive's pickle, read as
    opcodes: nothing in it is executed. None for a file that is not such an archive."""
    import io
    import pickletools
    import zipfile

    try:
        with zipfile.ZipFile(path) as archive:
            name = next((n for n in archive.namelist() if n.endswith("/data.pkl")), None)
            if name is None or archive.getinfo(name).file_size > 16 << 20:
                return None
            data = archive.read(name)
    except (OSError, zipfile.BadZipFile):
        return None
    names, strings, ints = set(), set(), set()
    pending = []
    try:
        for op, arg, _ in pickletools.genops(io.BytesIO(data)):
            if op.name == "GLOBAL":
                names.add(str(arg).replace("\n", " ").strip())
            elif op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE"):
                strings.add(arg)
                pending = [*pending[-1:], arg]
            elif op.name == "STACK_GLOBAL" and len(pending) == 2:
                names.add(" ".join(pending))
            elif op.name in ("BININT", "BININT1", "BININT2"):
                ints.add(arg)
    except Exception:
        return None
    return names, strings, ints


def _legacy_category(path):
    """A legacy Torch file whose structure is read without unpickling it: only an
    SD hypernetwork is recognised; others stay with the reason (unknown_reason)."""
    facts = _pickle_facts(path)
    if facts is None:
        return None
    names, strings, ints = facts
    if (
        names <= _HYPERNETWORK_GLOBALS
        and "linear.0.weight" in strings
        and len(ints & _HYPERNETWORK_DIMS) >= 3
    ):
        return "hypernetworks"
    return None


def _upscaler_category(path):
    """An image upscaler spandrel (ComfyUI's upscale loader) can load."""
    if path.stat().st_size > UPSCALER_MAX_BYTES:
        return None
    try:
        from spandrel import ImageModelDescriptor, ModelLoader
        from safetensors.torch import load_file
    except ImportError:
        return None
    try:
        model = ModelLoader().load_from_state_dict(load_file(str(path), device="cpu"))
    except Exception:
        return None
    if isinstance(model, ImageModelDescriptor) and model.scale >= 1:
        return "upscale_models"
    return None


def unknown_reason(path):
    """Why a file stays in Autodetect, in words a user can act on."""
    from ruinedfooocus.features.models.model_identity import cached_safetensors_header

    try:
        if path.suffix.lower() in (".pt", ".pth", ".ckpt", ".bin") and not is_safetensors(path):
            facts = _pickle_facts(path)
            if facts and any(name.startswith("ultralytics") for name in facts[0]):
                return (
                    "an Ultralytics YOLO detector (for face/hand/hair detailers); "
                    "RF has no workflow that uses it"
                )
            return "a legacy Torch file RF can't identify without running its code"
        split = SPLIT_PART.search(path.name)
        if split and int(split.group(1)) != 1:
            first = split_parts(path)[0].name
            if path.suffix.lower() == ".gguf":
                return f"part {int(split.group(1))} of a split model; it moves with {first}"
            return "one part of a split model; RF sorts split GGUF chat models only"
        if path.suffix.lower() == ".gguf":
            from ruinedfooocus.features.models.gguf_metadata import read_gguf_header

            _, architecture = read_gguf_header(path)
            return f"a GGUF file of architecture {architecture or 'unknown'} RF can't place"
        keys = set(cached_safetensors_header(path)) - {"__metadata__"}
    except Exception as error:
        return f"its header can't be read ({type(error).__name__})"
    if {"candidate_selector.successor_codebook", "fc.weight"} <= keys:
        return (
            "a speculative-decoding drafter (DFlash) in Transformers format, for vLLM or "
            "SGLang; RF's chat (llama.cpp) uses the drafter's GGUF build (dflash-*.gguf)"
        )
    if any(".motion_modules." in key for key in keys):
        return (
            "an AnimateDiff motion module (or motion LoRA); the bundled ComfyUI has "
            "no AnimateDiff loader, so RF can't use it"
        )
    # An autoencoder: encoder and decoder halves near the top of its keys
    # ("encoder.", "decoder."; Yidhar's RGBA PSD-layer VAE: "m.enc.", "m.dec.").
    parts = {part for key in keys for part in key.split(".")[:3]}
    if {"encoder", "decoder"} <= parts or {"enc", "dec"} <= parts:
        return "a VAE in a layout the bundled ComfyUI can't load"
    return "the model category is unknown"


def _template_category(path):
    """The folder ComfyUI's templates keep a file of this name in (offline data)."""
    from ruinedfooocus.features.models.model_identity import template_source

    item = template_source(path.name)
    return item["folder"] if item else None


def _local_category(path):
    from ruinedfooocus.features.models.model_identity import cached_safetensors_header

    if path.suffix.lower() == ".gguf":
        from ruinedfooocus.features.models.gguf_metadata import (
            read_gguf_header,
            read_scalar_strings,
        )

        try:
            header, architecture = read_gguf_header(path)
            meta = read_scalar_strings(
                path,
                {"general.type", "adapter.type", "tokenizer.chat_template"},
                max_string_bytes=64 * 1024,
            )
        except (IndexError, OverflowError, struct.error) as error:
            raise ValueError("Invalid GGUF model header") from error
        if meta.get("general.type") == "mmproj" or architecture == "clip":
            return "vision"  # A chat model's vision projector (Chat > vision folder).
        from ruinedfooocus.features.chat.embedding_models import is_embedding_file

        if is_embedding_file(path):
            return "llm"  # Document search in Chat finds it beside the chat models.
        if architecture in DRAFT_ARCHITECTURES or (architecture or "").endswith("-assistant"):
            # A speculative-decoding drafter (or Gemma 4's separate MTP head): it runs
            # beside its chat model.
            return "llm"
        if meta.get("general.type") == "adapter":
            if meta.get("adapter.type") == "lora" and any(
                name.endswith(".lora_a") and name.removesuffix(".lora_a") + ".lora_b" in header
                for name in header
            ):
                return "loras"
            return None
        if (
            meta.get("general.type", "model") == "model"
            and meta.get("tokenizer.chat_template")
            and "token_embd.weight" in header
            and any(name.startswith("blk.0.") for name in header)
        ):
            return "llm"
        if (
            architecture
            and any(name != "__metadata__" for name in header)
            and meta.get("general.type", "model") == "model"
        ):
            return _image_category(header, gguf_arch=architecture)
        return None
    if not is_safetensors(path):
        # Legacy Torch files: a publisher identity, or a hypernetwork's structure.
        return _legacy_category(path)

    from safetensors import SafetensorError, safe_open

    # Validate the data extent as well as the header before moving a partial copy.
    try:
        with safe_open(path, framework="np"):
            pass
    except SafetensorError as error:
        raise ValueError("Invalid or incomplete safetensors file") from error
    header = cached_safetensors_header(path)
    keys = set(header) - {"__metadata__"}
    if not keys:
        return None
    if any(".motion_modules." in name for name in keys):
        return None  # AnimateDiff (its motion LoRAs too): no loader in this ComfyUI.
    if "candidate_selector.successor_codebook" in keys:
        return None  # A Transformers DFlash drafter, not a text encoder (unknown_reason).
    if _adapter_keys(keys):
        return "loras"
    if keys <= {"clip_l", "clip_g", "emb_params"} and all(
        len(header[key].get("shape", ())) in (1, 2) for key in keys
    ):
        return "embeddings"
    if {"controlnet_cond_embedding.conv_in.weight", "controlnet_down_blocks.0.weight"} <= keys or {
        "control_model.input_hint_block.0.weight",
        "control_model.zero_convs.0.0.weight",
    } <= keys:
        return "controlnet"
    if "bb.layers.1.blocks.0.attn.relative_position_index" in keys:
        from ruinedfooocus.features.image_processing.native_background import validate_model

        validate_model(path)
        return "background_removal"
    if category := _image_category(header):
        return category

    from ruinedfooocus.features.models.component_candidates import classify_shapes

    shapes = {name: tuple(header[name]["shape"]) for name in keys}
    components = classify_shapes(shapes)
    if components.get("vae_channels") and components.get("vae_contract_valid", True):
        return "vae"
    if components.get("text_type") and components.get("text_contract_valid", True):
        return "text_encoders"
    if "text_type" not in components:
        # ComfyUI's runtime is not loaded yet while the app starts: its detector,
        # read passively, still names every text encoder (Qwen3-VL 4B, Qwen3 0.6B).
        from ruinedfooocus.features.models.native_text_identity import (
            passive_native_text_type,
        )

        if passive_native_text_type(shapes, allowed_types=None):
            return "text_encoders"
    return _upscaler_category(path)


def _publish(source, target):
    try:
        os.link(source, target)
    except OSError as error:
        if error.errno not in (
            errno.EXDEV,
            errno.EPERM,
            errno.EACCES,
            errno.ENOSYS,
            errno.ENOTSUP,
            errno.EINVAL,
        ):
            raise
        # Copy across volumes to a hidden staging directory before publishing.
        with TemporaryDirectory(prefix=".rf-inbox-", dir=target.parent) as directory:
            temporary = Path(directory) / "payload"
            shutil.copy2(source, temporary)
            if os.name == "nt":
                os.rename(temporary, target)
            else:
                os.link(temporary, target)


# Any split model file (GGUF or not): ``name-00002-of-00003.ext``.
SPLIT_PART = re.compile(r"-(\d+)-of-(\d+)\.[^.]+$", re.IGNORECASE)


def split_parts(path):
    """Every part of a split GGUF, in order, in the folder of ``path``."""
    from ruinedfooocus.features.chat import gguf_split

    path = Path(path)
    return [path.with_name(name) for name in gguf_split.part_names(path.name)] or [path]


def _move_group(files, model_stamp=None):
    stamps = [(source, target, _signature(source)) for source, target in files]
    if model_stamp is not None and stamps[-1][2] != model_stamp:
        raise OSError("model changed before sorting")
    published = []
    try:
        for source, target, _ in stamps:
            _publish(source, target)
            published.append((target, _signature(target)))
        if any(_signature(source) != stamp for source, _, stamp in stamps):
            raise OSError("an inbox file changed during sorting")
    except (OSError, ValueError):
        for target, stamp in reversed(published):
            try:
                if _signature(target)[:2] == stamp[:2]:
                    target.unlink()
            except (OSError, ValueError):
                pass
        raise
    # Every destination is complete before removing any source. If cleanup
    # fails, preserve both copies so a later scan cannot lose data.
    for source, _, stamp in stamps:
        if _signature(source) != stamp:
            raise OSError("an inbox file changed before source cleanup")
        source.unlink()


def folders_in_use(manager) -> set:
    """The folders models are kept in, by their real paths: files there are in place, also
    when Autodetect's folder holds one of them."""
    from ruinedfooocus.core.model_folders import MEDIA, named_folders

    try:
        found = named_folders(manager.paths, manager.get_abspath)
        models = Path(manager.get_abspath("../models/"))
    except (AttributeError, TypeError):  # No profile (tests).
        return set()
    found |= {models / name for name in (*MEDIA, "chat")}
    return {Path(folder).resolve() for folder in found}


class InboxSorter:
    def __init__(self, manager, *, offline):
        self.manager = manager
        self.offline = offline
        self.seen = {}
        self.bases = {}
        self.kept = {}  # {path: why it stays}
        ACTIVE["sorter"] = self
        self.hash_cache = Path(manager.model_paths["cache_path"]) / "hashes"
        self.catalogue_by_size = {}
        try:
            registry = load_registry()
        except RegistryError as error:
            print(f"Model Inbox catalogue unavailable: {error}")
            return
        for key, download in manager.DOWNLOADABLE_FILES.items():
            # One entry that no longer matches its record must not disable the rest.
            try:
                row = registry.annotations_for(key, download)
            except RegistryError as error:
                print(f"Model Inbox skipped catalogue entry {key}: {error}")
                continue
            artifact = row["artifact"] if row else {}
            size = artifact.get("bytes") or download.get("size")
            digest = artifact.get("sha256") or download.get("sha256")
            if size and digest and Path(download["filename"]).suffix.lower() in MODEL_SUFFIXES:
                category = download["path"].removeprefix("path_")
                suffix = Path(download["filename"]).suffix.lower()
                self.catalogue_by_size.setdefault(size, {}).setdefault(digest.lower(), set()).add(
                    (category, suffix)
                )

    def _category(self, path, size):
        matches = self.catalogue_by_size.get(size)
        digest = cached_file_sha256(path, self.hash_cache).lower() if matches else None
        if matches and digest in matches:
            categories = {
                category
                for category, suffix in matches[digest]
                if path.suffix.lower() == suffix
                or (is_safetensors(path) and is_safetensors("model" + suffix))
            }
            return next(iter(categories)) if len(categories) == 1 else None
        category = _local_category(path) or _template_category(path)
        if category or self.offline:
            return category

        from ruinedfooocus.features.models.model_sources import civitai_metadata

        digest = digest or cached_file_sha256(path, self.hash_cache).lower()
        data = civitai_metadata(f"model-versions/by-hash/{digest}") or {}
        # Civitai's base model ("Wan Video 2.2", "Anima") decides the media folder.
        self.bases[str(path)] = data.get("baseModel")
        model, artifacts = data.get("model"), data.get("files")
        if isinstance(model, dict) and isinstance(artifacts, list):
            for artifact in artifacts:
                hashes = artifact.get("hashes") if isinstance(artifact, dict) else None
                if isinstance(hashes, dict) and str(hashes.get("SHA256", "")).lower() == digest:
                    return PUBLISHER_CATEGORIES.get(model.get("type"))
        return None

    def _base(self, path, category):
        """Civitai's base model for a LoRA or embedding (small enough to hash at once):
        user-made files have their own names and hashes, Civitai still knows the base."""
        key = str(path)
        if key not in self.bases and not self.offline and category in ("loras", "embeddings"):
            from ruinedfooocus.features.models.model_sources import civitai_metadata

            try:
                digest = cached_file_sha256(path, self.hash_cache).lower()
                data = civitai_metadata(f"model-versions/by-hash/{digest}") or {}
                self.bases[key] = data.get("baseModel")
            except Exception:
                self.bases[key] = None
        return self.bases.get(key)

    def scan(self, folders):
        moved, current = 0, {}
        now = time.monotonic()
        roots = list(dict.fromkeys(Path(folder).resolve() for folder in folders))
        named = folders_in_use(self.manager)
        for root in roots:
            for directory, subdirs, filenames in os.walk(root):
                parent = Path(directory)
                subdirs[:] = [
                    name
                    for name in subdirs
                    if not (parent / name).is_symlink()
                    and not getattr(parent / name, "is_junction", lambda: False)()
                    # A folder Settings names, inside Autodetect: its files are in place.
                    and (parent / name) not in named
                ]
                if any(
                    name.lower() == "model_index.json"
                    or name.lower().endswith((".safetensors.index.json", ".bin.index.json"))
                    for name in filenames
                ):
                    subdirs.clear()
                    continue
                for name in filenames:
                    path = parent / name
                    if path.suffix.lower() not in MODEL_SUFFIXES:
                        continue
                    # A split GGUF (big chat models) moves as one set, led by part 1;
                    # other split formats are not sorted (unknown_reason says why).
                    others = []
                    split = SPLIT_PART.search(name)
                    if split:
                        if path.suffix.lower() != ".gguf" or int(split.group(1)) != 1:
                            continue
                        others = split_parts(path)[1:]
                        absent = [part.name for part in others if not part.is_file()]
                        if absent:
                            self.kept[str(path)] = (
                                f"waiting for the other parts of this split model: "
                                f"{', '.join(absent)}"
                            )
                            continue
                    try:
                        stamp = _signature(path)
                        # Every part unchanged across two scans, not only the first.
                        seen_stamp = (stamp, *(_signature(part) for part in others))
                        previous, attempted = self.seen.get(path, (None, None))
                        if previous != seen_stamp:
                            current[path] = seen_stamp, None
                            continue
                        if attempted is not None and now - attempted < 300:
                            current[path] = seen_stamp, attempted
                            continue
                        current[path] = seen_stamp, now
                        if stamp[2] == 0:
                            continue
                        before = file_signature(path)
                        category = self._category(path, stamp[2])
                        if not category:
                            if attempted is None:
                                self.kept[str(path)] = unknown_reason(path)
                                print(f"Model Inbox kept {path.name}: {self.kept[str(path)]}")
                            continue
                        if _signature(path) != stamp or file_signature(path) != before:
                            continue
                        media = _inbox_media(path, self._base(path, category))
                        target_root = Path(
                            self.manager.get_model_download_folder(category, media=media)
                        ).resolve()
                        relative = (
                            path.name if category in FLAT_CATEGORIES else path.relative_to(root)
                        )
                        if category == "vision":
                            from ruinedfooocus.features.chat.llama_vision import (
                                projector_import_name,
                            )

                            relative = projector_import_name(path) or relative
                        target = target_root / relative
                        if not path_fits(target):
                            # Windows can't open it there (long paths off): a shorter
                            # folder of the same type, else the file stays put.
                            target = Path(
                                self.manager.download_destination(category, Path(relative).name)
                            ).resolve()
                            target_root = target.parent
                        resolved = target.parent.resolve()
                        if not resolved.is_relative_to(target_root) or any(
                            resolved.is_relative_to(inbox) for inbox in roots
                        ):
                            raise ValueError("destination is outside its category or inside Inbox")
                        sidecars = [
                            (path.with_suffix(suffix), target.with_suffix(suffix))
                            for suffix in SIDECAR_SUFFIXES
                            if os.path.lexists(path.with_suffix(suffix))
                        ]
                        if sidecars and any(
                            other != name
                            and Path(other).stem.casefold() == path.stem.casefold()
                            and Path(other).suffix.lower() in MODEL_SUFFIXES
                            for other in filenames
                        ):
                            raise ValueError("several models share these sidecar filenames")
                        exact_sidecars = [
                            (parent / (name + suffix), target.parent / (name + suffix))
                            for suffix in SIDECAR_SUFFIXES
                            if os.path.lexists(parent / (name + suffix))
                        ]
                        parts = [(part, target.parent / part.name) for part in others]
                        # The first part last: _move_group checks it against ``stamp``.
                        files = [*parts, *sidecars, *exact_sidecars, (path, target)]
                        if any(os.path.lexists(destination) for _, destination in files):
                            raise FileExistsError("a destination model or sidecar already exists")
                        target.parent.mkdir(parents=True, exist_ok=True)
                        _move_group(files, stamp)
                        for part, part_target in parts:
                            _record_move(self.manager, part, part_target, category, media)
                        _record_move(self.manager, path, target, category, media)
                        self.kept.pop(str(path), None)
                        moved += 1
                        current.pop(path, None)
                        print(f"Model Inbox moved {path.name} to {target}")
                    except (OSError, ValueError, TypeError, AttributeError, RuntimeError) as error:
                        self.kept[str(path)] = str(error)
                        print(f"Model Inbox kept {path.name}: {error}")
        self.seen = current
        return moved


def _inbox_media(path, base=None):
    """images, video, audio or 3d for a file dropped into Autodetect: by ComfyUI's
    template files, Civitai's base model, the file's own weights, then its name."""
    from ruinedfooocus.features.models.model_media import file_media, template_file_media

    try:
        return file_media(path, template_files=template_file_media(), read_weights=True, base=base)
    except Exception:  # Sorting still works with the default media.
        return "images"
