from concurrent.futures import ThreadPoolExecutor
import requests
import base64
import os
import cv2
import json
import threading
import time
import sys
from pathlib import Path
import numpy as np

from ruinedfooocus.app.state import translate as t
from ruinedfooocus.core.config_io import save_json
from ruinedfooocus.features.models.model_identity import file_signature
from ruinedfooocus.core.model_formats import (
    NATIVE_STATE_DICT_SUFFIXES,
    NATIVE_TORCH_SUFFIXES,
    SAFETENSORS_SUFFIXES,
)


class Models:
    def civit_update_worker(self, model_type, folder_paths):
        with self._metadata_lock:
            if (
                model_type in self.civit_workers
                or time.monotonic() - self._metadata_checked.get(model_type, float("-inf")) < 300
            ):
                return
            self.civit_workers.append(str(model_type))
        try:
            self.cache_paths[model_type].mkdir(parents=True, exist_ok=True)
            self._update_models(model_type, folder_paths)
        except Exception as error:
            print(f"Model update failed for {model_type}: {error}")
        finally:
            from ruinedfooocus.app.state import shared_cache

            for key in list(shared_cache):
                if isinstance(key, Path) and key.is_relative_to(self.cache_paths[model_type]):
                    shared_cache.pop(key, None)
            self.ready[model_type] = True
            with self._metadata_lock:
                self.civit_workers.remove(str(model_type))
                self._metadata_checked[model_type] = time.monotonic()
            self.revision += 1

    def _notify_preview_updated(self, model_type, cache_file=None):
        from ruinedfooocus.app.state import shared_cache

        if cache_file is not None:
            stem = cache_file.with_suffix("")
            for key in list(shared_cache):
                if isinstance(key, Path) and key.with_suffix("") == stem:
                    shared_cache.pop(key, None)
        else:
            for key in list(shared_cache):
                if isinstance(key, Path) and key.is_relative_to(self.cache_paths[model_type]):
                    shared_cache.pop(key, None)
        with self._metadata_lock:
            self.revision += 1

    def _update_models(self, model_type, folder_paths):
        if model_type == "embeddings":
            return self._update_embeddings(folder_paths)

        # Go through and collect unique model files first, then update concurrently.
        seen_names = set()
        items = []
        for folder in folder_paths:
            for path in folder.rglob("*"):
                if path.suffix.lower() in self.EXTENSIONS:
                    name = str(path.relative_to(folder))
                    if name in seen_names:
                        continue
                    seen_names.add(name)
                    items.append((name, path))

        if not items:
            return

        from ruinedfooocus.features.models.model_previews import (
            SUFFIXES,
            VERSION,
            is_warning,
            local_preview,
            valid_preview,
            write_preview,
        )

        stem_counts = {}
        for candidate in self.get_names(model_type):
            stem_key = Path(candidate).with_suffix("").as_posix().casefold()
            stem_counts[stem_key] = stem_counts.get(stem_key, 0) + 1

        suffixes = list(SUFFIXES)

        def notify_preview(cache_file):
            notify = getattr(self, "_notify_preview_updated", None)
            if callable(notify):
                notify(model_type, cache_file)

        def process_one(item):
            from ruinedfooocus.core.model_cache import model_cache_file

            name, path = item
            changed = 0
            cache_file = model_cache_file(self, model_type, name, source=path)
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            stem_key = Path(name).with_suffix("").as_posix().casefold()
            local = local_preview(path, ambiguous=stem_counts.get(stem_key, 0) > 1)
            has_preview = False
            thumbcheck = None
            for suffix in suffixes:
                candidate_thumb = cache_file.with_suffix(suffix)
                if (
                    candidate_thumb.is_file()
                    and valid_preview(candidate_thumb)
                    and not is_warning(candidate_thumb)
                ):
                    # Retain valid artwork if its online refresh fails.
                    has_preview = True
                    thumbcheck = candidate_thumb
                    break

            if local:
                if not has_preview:
                    write_preview(Path(local).read_bytes(), cache_file)
                    notify_preview(cache_file)
                    changed += 1
                has_preview = True
            # A display hit must also prevent unnecessary remote artwork
            # and weight hashing in the background presentation scan.
            model_data = self.get_models_by_path(
                model_type, path, fetch=not has_preview, discover_hf=False
            )

            # Rebuild legacy low-resolution/animated network thumbnails
            # once, preserving the old valid file if fetching fails.
            marker = cache_file.with_suffix(".preview.json")
            try:
                preview_state = json.loads(marker.read_text())
                preview_state = preview_state if isinstance(preview_state, dict) else {}
            except (OSError, ValueError):
                preview_state = {}
            real_artwork = any(
                isinstance(entry, dict)
                and entry.get("url")
                and "cdn-thumbnails.huggingface.co/social-thumbnails/" not in entry["url"]
                for entry in (model_data.get("images") or [])
            )
            replace_generated = preview_state.get("generated") and real_artwork
            if (
                has_preview
                and thumbcheck is not None
                and not local
                and not self.offline
                and (preview_state.get("version") != VERSION or replace_generated)
                and model_data.get("images")
            ):
                from PIL import Image

                with Image.open(thumbcheck) as image:
                    legacy = (
                        replace_generated
                        or max(image.size) <= 166
                        or getattr(image, "n_frames", 1) > 1
                    )
                if legacy and self.get_image(model_data, cache_file):
                    notify_preview(cache_file)
                    changed += 1

            if not has_preview:
                if self.copy_embedded_preview(path, cache_file):
                    has_preview = True
                    notify_preview(cache_file)
                    changed += 1

            if not has_preview and not self.offline:
                # Try existing publisher images first, then make one HF
                # attempt here. Metadata lookup above suppresses its own
                # HF discovery, including when Civitai artwork fails.
                fetched = self.get_image(model_data, cache_file)
                if not fetched:
                    from ruinedfooocus.features.models.model_identity import (
                        checkpoint_hashes,
                        verified_native_source,
                    )
                    from ruinedfooocus.features.models.model_sources import (
                        huggingface_preview,
                        huggingface_source,
                    )

                    digest = checkpoint_hashes(model_data).get("SHA256")
                    header = self.read_safetensors_header(path).get("__metadata__", {})
                    source = huggingface_source(
                        model_data, header, verified_native_source(path, model_data)
                    )
                    fallback = huggingface_preview(path, digest, source)
                    if fallback:
                        attempted = {
                            entry.get("url")
                            for entry in (model_data.get("images") or [])[:5]
                            if isinstance(entry, dict) and isinstance(entry.get("url"), str)
                        }
                        model_data = model_data | fallback
                        save_json(cache_file.with_suffix(".json"), model_data)
                        fresh_images = [
                            entry for entry in fallback["images"] if entry["url"] not in attempted
                        ]
                        if fresh_images:
                            fetched = self.get_image(
                                model_data | {"images": fresh_images}, cache_file
                            )
                if fetched:
                    notify_preview(cache_file)
                changed += 1

            txtcheck = cache_file.with_suffix(".txt")
            # An empty file is what a failed write left; a LoRA with trained words
            # always has some to save.
            if (
                model_type == "loras"
                and model_data.get("trainedWords")
                and (not txtcheck.exists() or txtcheck.stat().st_size == 0)
            ):
                print(
                    t(
                        "Get LoRA keywords for {name} ({base} - {type})",
                        mapping={
                            "name": Path(path).name,
                            "base": self.get_model_base(model_data),
                            "type": self.get_model_type(model_data),
                        },
                    )
                )
                keywords = self.get_keywords(model_data)
                # Trigger words are often not Latin; the locale codec would fail and
                # leave an empty file that is never written again.
                from ruinedfooocus.core.config_io import save_bytes

                save_bytes(txtcheck, ", ".join(keywords).encode("utf-8"))
                changed += 1

            try:
                from ruinedfooocus.features.models.model_identity import checkpoint_hashes

                digest = checkpoint_hashes(model_data).get("SHA256")
                if digest:
                    lock = getattr(self, "_metadata_lock", None)
                    if lock is not None:
                        with lock:
                            self.model_hash[model_type][digest] = str(path)
                    else:
                        self.model_hash[model_type][digest] = str(path)
            except (AttributeError, TypeError):
                pass
            return changed

        if len(items) == 1:
            updated = process_one(items[0])
        else:
            with ThreadPoolExecutor(
                max_workers=4, thread_name_prefix=f"civit-artwork-{model_type}"
            ) as pool:
                updated = sum(pool.map(process_one, items))

        if updated > 0:
            print(t("CivitAI update for {type} done.", mapping={"type": model_type}))

    def _update_embeddings(self, folder_paths):
        """Refresh textual-inversion presentation in the existing background worker.

        The embedding scanner owns names and collisions; do not interpret them as
        checkpoints or import the backend to infer an image model architecture.
        """
        from ruinedfooocus.features.models.embedding_browser import scan_embeddings
        from ruinedfooocus.features.models.resource_cards import resource_preview

        entries, _ = scan_embeddings(folder_paths)
        self.ready["embeddings"] = True

        def process_embedding(entry):
            from ruinedfooocus.core.model_cache import model_cache_file

            path = Path(entry.signature[0])
            # Reuse local artwork/cache lookup. PIL neutral markers mean no
            # publisher preview is installed; never persist a fake author image.
            preview = resource_preview(path, "Embedding", self.cache_paths["embeddings"])
            data = self.get_models_by_path("embeddings", path, fetch=not isinstance(preview, str))
            if not isinstance(preview, str) and not self.offline:
                published = data.get("images") or []
                safe_images = [
                    image
                    for image in published
                    if isinstance(image, dict)
                    and image.get("nsfwLevel") == 1
                    and image.get("type", "image") == "image"
                ]
                if safe_images:
                    cache_file = model_cache_file(self, "embeddings", path)
                    cache_file.parent.mkdir(parents=True, exist_ok=True)
                    if self.get_image(data | {"images": safe_images}, cache_file):
                        notify = getattr(self, "_notify_preview_updated", None)
                        if callable(notify):
                            notify("embeddings", cache_file)

        if len(entries) <= 1:
            for entry in entries:
                process_embedding(entry)
        else:
            with ThreadPoolExecutor(
                max_workers=4, thread_name_prefix="civit-artwork-embeddings"
            ) as pool:
                list(pool.map(process_embedding, entries))

    def get_names(self, model_type):
        return list(self.names[model_type])

    def get_file(self, model_type, name):
        # Search the folders for the model
        try:
            for folder in self.model_dirs[model_type]:
                file = Path(folder) / name
                if file.is_file():
                    return file
        except (KeyError, TypeError, OSError):
            pass
        return None

    def update_all_models(self):
        """Publish a local inventory only; never hash or fetch publisher artwork."""
        from ruinedfooocus.app.state import path_manager
        from ruinedfooocus.features.models.embedding_browser import scan_embeddings
        from ruinedfooocus.features.models.gguf_adapters import discover_image_loras
        from ruinedfooocus.features.models.local_diffusers import discover_bundles
        from ruinedfooocus.features.models.sensenova_bundle import (
            discover_bundles as sense_bundles,
            is_bundle_shard,
        )

        # A live folder deletion produces an empty inventory, not a permanently
        # missing default category. Custom roots and legacy aliases stay untouched.
        from ruinedfooocus.core.model_folders import ensure_model_root

        recover = getattr(path_manager, "ensure_model_directories", None)
        if recover is not None:
            recover()
        for folders in self.model_dirs.values():
            for folder in folders:
                ensure_model_root(folder)
        for model_type, folders in self.model_dirs.items():
            if model_type == "embeddings":
                entries, _ = scan_embeddings(folders)
                names = [entry.name for entry in entries]
            elif model_type == "loras":
                names = discover_image_loras(folders)
            else:
                names = [
                    str(path.relative_to(folder))
                    for folder in folders
                    for path in folder.rglob("*")
                    if path.is_file()
                    and path.suffix.lower() in self.EXTENSIONS
                    and not (model_type == "checkpoints" and is_bundle_shard(path))
                ]
                if model_type == "checkpoints":
                    for index in sense_bundles(folders):
                        folder = next(root for root in folders if index.is_relative_to(root))
                        names.append(str(index.relative_to(folder)))
                    names.extend(
                        str(index)
                        for index in discover_bundles(path_manager.get_model_folders("diffusers"))
                    )
            self._adopt_subfolder_caches(model_type, names)
            self.names[model_type] = sorted(
                dict.fromkeys(names),
                key=lambda name: (str(Path(name).parent) == ".", name.casefold()),
            )
            self.ready[model_type] = True
        self.revision += 1

    def _adopt_subfolder_caches(self, model_type, names):
        """Give subfolder models their older flat records during the local scan.

        Previews and trigger words are read straight from the cache, offline too, so
        the move cannot wait for a metadata lookup.
        """
        from ruinedfooocus.core.model_cache import cache_key, model_cache_file

        for name in names:
            if len(cache_key(name).parts) < 2:
                continue
            try:
                path = self.get_file(model_type, name)
                if path is not None:
                    model_cache_file(self, model_type, name, source=path)
            except (OSError, ValueError, KeyError):
                continue

    def start_metadata_updates(self):
        """Use existing workers after the UI is ready; repeated clients deduplicate."""
        if self.offline:
            return
        for model_type in ("checkpoints", "loras", "embeddings"):
            threading.Thread(
                target=self.civit_update_worker,
                args=(
                    model_type,
                    self.model_dirs[model_type],
                ),
                daemon=True,
            ).start()

    def start_inbox_sorting(self):
        """Start one process-owned sorter after the server is ready."""
        from ruinedfooocus.app.state import path_manager
        from ruinedfooocus.features.models.model_inbox import InboxSorter

        def run():
            sorter = InboxSorter(path_manager, offline=self.offline)
            while True:
                try:
                    if sorter.scan(self.model_dirs["inbox"]):
                        path_manager.upscaler_filenames = path_manager.get_model_filenames(
                            path_manager.model_paths["upscaler_path"],
                            extensions=NATIVE_STATE_DICT_SUFFIXES,
                        )
                        self.update_all_models()
                except OSError as error:
                    print(f"Model Inbox scan failed: {error}")
                time.sleep(5)

        with self._metadata_lock:
            if self._inbox_thread is None:
                self._inbox_thread = threading.Thread(target=run, name="model-inbox", daemon=True)
                self._inbox_thread.start()

    def __init__(self, offline=False):
        from ruinedfooocus.app.state import path_manager

        self.offline = offline
        self.civit_workers = []
        self._metadata_lock = threading.Lock()
        self._metadata_checked = {}
        self._inbox_thread = None
        self.revision = 0

        self.ready = {
            "checkpoints": False,
            "loras": False,
            "embeddings": False,
            "inbox": False,
        }
        self.names = {
            "checkpoints": [],
            "loras": [],
            "embeddings": [],
            "inbox": [],
        }
        self.model_hash = {
            "checkpoints": {},
            "loras": {},
            "embeddings": {},
            "inbox": {},
        }
        self.set_folders(path_manager)

        self.base_url = "https://civitai.com/api/v1/"
        self.headers = {"Content-Type": "application/json"}
        self.session = requests.Session()
        self.EXTENSIONS = [*NATIVE_TORCH_SUFFIXES, *SAFETENSORS_SUFFIXES, ".gguf"]

        self.update_all_models()

    def set_folders(self, path_manager):
        """Scan the folders the profile names now; Settings calls this after a save."""

        def roots(key):
            value = path_manager.model_paths[key]
            return value if isinstance(value, list) else [value]

        cache = path_manager.model_paths["cache_path"]
        self.model_dirs = {
            "checkpoints": roots("modelfile_path"),
            "loras": roots("lorafile_path"),
            "embeddings": roots("embedding_path"),
            "inbox": roots("inbox_path"),
        }
        self.cache_paths = {kind: Path(cache / kind) for kind in self.model_dirs}

    def model_name(self, model_type, path):
        from ruinedfooocus.core.model_cache import relative_name

        return relative_name(path, (getattr(self, "model_dirs", None) or {}).get(model_type, ()))

    def cache_file(self, model_type, path, *, source=None):
        from ruinedfooocus.core.model_cache import model_cache_file

        return model_cache_file(self, model_type, path, source=source)

    def get_file_from_hash(self, model_type, hash):
        return self.model_hash.get(model_type, {}).get(hash, None)

    def get_file_from_name(self, model_type, model_name):
        for folder in self.model_dirs[model_type]:
            path = Path(folder) / model_name
            if path.is_file():
                return path
        return None

    def model_sha256(self, filename):
        from ruinedfooocus.features.models.model_identity import cached_file_sha256

        try:
            return cached_file_sha256(filename, self.cache_paths["checkpoints"].parent / "hashes")
        except OSError as error:
            print(f"model_sha256(): Failed reading {filename}: {error}")
            return None

    def search_civitai_with_hash(self, hash):
        if self.offline:
            return None
        from ruinedfooocus.features.models.model_sources import civitai_metadata

        return civitai_metadata(f"model-versions/by-hash/{hash}") or {
            "files": [{"hashes": {"SHA256": hash}}]
        }

    def get_models_by_path(self, model_type, path, fetch=False, *, discover_hf=True):
        from ruinedfooocus.core.model_cache import model_cache_file

        if path in (None, ""):
            return {}
        path = Path(path)
        if not path.is_file():
            path = self.get_file(model_type, path)
        if path is None:
            return {}

        from ruinedfooocus.features.models.local_diffusers import (
            is_diffusers_index,
            bundle_metadata,
        )
        from ruinedfooocus.features.models.sensenova_bundle import (
            is_sensenova_index,
            bundle_metadata as sense_metadata,
        )

        if model_type == "checkpoints" and is_sensenova_index(path):
            return sense_metadata(path)
        from ruinedfooocus.features.models.model_architecture import native_detector_ready

        if model_type == "checkpoints" and is_diffusers_index(path):
            return bundle_metadata(
                path,
                self.detect_checkpoint_base if native_detector_ready() else None,
            )

        json_path = model_cache_file(self, model_type, path, source=path).with_suffix(".json")
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        except (OSError, ValueError):
            data = {}

        signature = file_signature(path)
        previous_signature = data.get("_rf_file_signature")
        if previous_signature is not None and previous_signature != signature:
            # A checkpoint replaced under the same name needs fresh identity.
            data = {}
        if model_type == "checkpoints":
            from ruinedfooocus.features.models.model_identity import read_prepared_native_source

            prepared = read_prepared_native_source(path, self.cache_paths["checkpoints"].parent)
            if prepared:
                data = (data if data.get("_rf_file_signature") == signature else {}) | prepared
        verified_fields = {}
        verified = None
        if model_type == "checkpoints":
            from ruinedfooocus.features.models.model_identity import verified_native_source

            verified = verified_native_source(path, data, current_signature=signature)
            if verified:
                verified_fields = {
                    key: data[key]
                    for key in (
                        "_rf_local_sha256",
                        "_rf_file_signature",
                        "_rf_verified_native_source",
                    )
                }
                verified_fields["baseModel"] = verified["native_family"]

        # Optimized checkpoints have a different hash. Keep downloaded metadata
        # beside them as <checkpoint>.civitai.info to retain the original identity.
        local_metadata = bool(data.get("rf_source"))
        if not data.get("id"):
            try:
                local = json.loads(path.with_suffix(".civitai.info").read_text(encoding="utf-8"))
                if isinstance(local, dict) and local.get("baseModel"):
                    data = local
                    local_metadata = True
            except (OSError, ValueError):
                pass

        if verified_fields:
            data = data | verified_fields

        # Record the actual local file hash separately from all release artifacts.
        # model_sha256 reuses the file-signature cache; never hash on UI selection.
        if fetch and not self.offline and not data.get("_rf_local_sha256"):
            local_hash = self.model_sha256(path)
            if local_hash:
                data["_rf_local_sha256"] = local_hash
                save_json(json_path, data)

        # Retry incomplete metadata during background refresh, never on UI selection.
        needs_metadata = not (data.get("id") or data.get("hf_repo_id")) or not data.get("images")
        if fetch and not self.offline and needs_metadata and (not local_metadata or data.get("id")):
            from ruinedfooocus.features.models.model_identity import checkpoint_hashes

            hash = checkpoint_hashes(data).get("SHA256")
            if not hash and not data.get("id"):
                hash = self.model_sha256(path)
            if hash or data.get("id"):
                from ruinedfooocus.features.models.model_sources import civitai_metadata

                from ruinedfooocus.features.models.model_sources import huggingface_source

                header = (
                    self.read_safetensors_header(path).get("__metadata__", {})
                    if model_type != "embeddings"
                    else {}
                )
                source = huggingface_source(data, header, verified)
                remote = (
                    civitai_metadata(f"model-versions/{data['id']}")
                    if data.get("id")
                    else None
                    if source.startswith("https://huggingface.co/")
                    else self.search_civitai_with_hash(hash)
                )
                if remote:
                    data = data | remote
                if model_type != "embeddings" and discover_hf and hash and not data.get("id"):
                    # Identity discovery must not depend on needing new artwork.
                    from ruinedfooocus.features.models.model_sources import huggingface_preview

                    fallback = huggingface_preview(path, hash, source)
                    if fallback:
                        data = data | fallback
                if hash:
                    # An existing files entry may lack hashes. setdefault on the
                    # outer key alone loses the computed hash and rehashes on
                    # every background refresh when lookup returns no metadata.
                    data["_rf_local_sha256"] = hash
                data["_rf_file_signature"] = signature
                save_json(json_path, data)

        if fetch and data and data.get("_rf_file_signature") != signature:
            # Stamp legacy metadata once without rehashing an unchanged model.
            data["_rf_file_signature"] = signature
            save_json(json_path, data)

        if model_type == "embeddings":
            return data

        from ruinedfooocus.features.models.image_scope import retired_family

        from ruinedfooocus.features.models.utility_models import (
            IMAGE_UTILITY_CLASSES,
            passive_utility_file,
        )
        from ruinedfooocus.features.models.stage_companions import passive_companion_file

        companion = passive_companion_file(path) if model_type == "checkpoints" else None
        from ruinedfooocus.features.models.native_workflow_admission import planned_image_family

        planned = planned_image_family(path) if model_type == "checkpoints" else None
        base = (
            passive_utility_file(path) or companion or planned or self.detect_checkpoint_base(path)
        )

        # These ephemeral role fields may never be inherited from basename JSON.
        data.pop("rf_model_role", None)
        data.pop("_rf_intrinsic_utility", None)
        data.pop("_rf_intrinsic_companion", None)
        try:
            source_unchanged = file_signature(path) == signature
        except OSError:
            source_unchanged = False
        corrected_hunyuan = (
            data.get("baseModel") == "Hunyuan Video"
            and base in ("HunyuanImage21", "HunyuanImage21Refiner")
            and data.get("_rf_file_signature") == signature
            and source_unchanged
        )
        if (
            base
            and source_unchanged
            and (
                retired_family(base)
                or base in IMAGE_UTILITY_CLASSES
                or base in ("Flux2Klein4B", "Flux2Klein9B")
                or base
                in (
                    "Chroma",
                    "ChromaRadiance",
                    "MiniMaxH3Image",
                    "BerniniImage",
                    "LongCatImage",
                    "ZImagePixelSpace",
                    "SDXLRefiner",
                    "HunyuanDiT",
                    "HunyuanDiT1",
                    "SD_X4Upscaler",
                    "Kandinsky5Image",
                    "JoyImage",
                    "SD15_instructpix2pix",
                    "SDXL_instructpix2pix",
                    "Omnigen2",
                    "Lens",
                    "MingImage",
                    "HunyuanImage21",
                    "QwenImage21",
                    "SenseNovaU15",
                    "SD21UnclipL",
                    "SD21UnclipH",
                    "Stable_Cascade_C",
                    "Stable_Cascade_B",
                    "PiD",
                    "HunyuanImage21Refiner",
                )
                or corrected_hunyuan
                or data.get("baseModel") in (None, "", "Unknown", "Other", "Lumina2")
            )
        ):
            data = data | {"baseModel": base}
        if model_type == "checkpoints" and source_unchanged and base in IMAGE_UTILITY_CLASSES:
            data = data | {
                "rf_model_role": "image_utility_model",
                "_rf_intrinsic_utility": {"native_class": base, "signature": list(signature)},
            }
        if companion and source_unchanged:
            data = data | {
                "rf_model_role": "image_stage_companion",
                "_rf_intrinsic_companion": {
                    "native_class": companion,
                    "conditioning": "stable_cascade_prior",
                    "primary_native_class": "Stable_Cascade_C",
                    "signature": list(signature),
                },
            }
        if verified_fields:
            # Publisher presentation may change; explicit verified source identity wins.
            if verified_native_source(path, verified_fields, current_signature=signature):
                data = data | verified_fields
                if fetch:
                    save_json(json_path, data)
            else:
                for key in verified_fields:
                    if key != "baseModel" or data.get(key) == verified_fields[key]:
                        data.pop(key, None)
        return data

    @staticmethod
    def read_safetensors_header(path):
        from ruinedfooocus.features.models.model_identity import cached_safetensors_header

        try:
            return cached_safetensors_header(path)
        except (OSError, ValueError):
            return {}

    # Detection runs on every model lookup; reuse it while the file is unchanged.
    _base_cache = {}

    @staticmethod
    def detect_checkpoint_base(path):
        path = Path(path)
        from ruinedfooocus.features.models.local_diffusers import is_diffusers_index
        from ruinedfooocus.features.models.sensenova_bundle import is_sensenova_index

        if is_diffusers_index(path) or is_sensenova_index(path):
            # Its selected diffusion file can change while model_index stays fixed.
            return Models._detect_checkpoint_base(path)
        try:
            key = (str(path), tuple(file_signature(path)[1:]))
        except OSError:
            return None
        if key in Models._base_cache:
            return Models._base_cache[key]
        base = Models._detect_checkpoint_base(path)
        if base is not None:  # Unknown results may change once the backend is installed.
            if len(Models._base_cache) >= 512:
                Models._base_cache.clear()
            Models._base_cache[key] = base
        return base

    @staticmethod
    def _detect_checkpoint_base(path):
        from ruinedfooocus.features.models.image_scope import unsupported_tensor_family
        from ruinedfooocus.features.models.local_diffusers import is_diffusers_index, capture_bundle
        from ruinedfooocus.features.models.sensenova_bundle import (
            is_sensenova_index,
            capture_bundle as capture_sense_bundle,
        )

        if is_sensenova_index(path):
            try:
                capture_sense_bundle(path)
                return "SenseNovaU15"
            except (OSError, ValueError):
                return None
        if is_diffusers_index(path):
            if "comfy.model_detection" not in sys.modules:
                return None
            try:
                return Models.detect_checkpoint_base(capture_bundle(path).diffusion.path)
            except (OSError, ValueError):
                return None

        if path.suffix.lower() == ".gguf":
            from ruinedfooocus.features.models.gguf_metadata import read_gguf_header

            try:
                tensors, architecture = read_gguf_header(path)
                excluded = unsupported_tensor_family(tensors)
                if excluded:
                    return excluded
                family = {
                    "wan": "Wan Video",
                    "hyvid": "Hunyuan Video",
                    "minimax_h3": "MiniMaxH3",
                }.get(architecture)
                if family and architecture != "hyvid":
                    return family
                from ruinedfooocus.features.models.model_architecture import (
                    detect_tensor_architecture,
                )

                detected = detect_tensor_architecture(tensors)
                if architecture == "hyvid":
                    return (
                        detected
                        if detected in ("HunyuanImage21", "HunyuanImage21Refiner")
                        else family
                    )
                return detected
            except (OSError, ValueError, IndexError):
                return None
        # Inspect tensor names, not the filename or optimizer's family label.
        tensors = Models.read_safetensors_header(path)
        from ruinedfooocus.features.generation.bernini_image import primary_family

        if family := primary_family(path):
            return family
        excluded = unsupported_tensor_family(tensors)
        if excluded:
            return excluded
        if (
            "conditioner.embedders.1.model.text_projection" in tensors
            and "model.diffusion_model.input_blocks.0.0.weight" in tensors
        ):
            return "SDXL 1.0"
        prefix = "model.diffusion_model."
        for anima_prefix in (prefix, "net.", ""):
            if (
                anima_prefix + "blocks.0.mlp.layer1.weight" in tensors
                and anima_prefix + "llm_adapter.blocks.0.cross_attn.q_proj.weight" in tensors
            ):
                return "Anima"
        if (
            prefix + "double_blocks.0.img_attn.qkv.weight" in tensors
            and prefix + "single_blocks.0.linear1.weight" in tensors
            and tensors.get(prefix + "img_in.weight", {}).get("shape") == [3072, 64]
        ):
            return "Flux.1 D" if prefix + "guidance_in.in_layer.weight" in tensors else "Flux.1 S"
        try:
            from ruinedfooocus.features.models.model_architecture import detect_tensor_architecture

            return detect_tensor_architecture(tensors)
        except ImportError:
            return None  # Backend is not installed during first-run setup.

    @staticmethod
    def copy_embedded_preview(model_path, cache_path):
        metadata = Models.read_safetensors_header(model_path).get("__metadata__", {})
        thumbnail = metadata.get("modelspec.thumbnail", "")
        if not isinstance(thumbnail, str) or not thumbnail.startswith("data:image/"):
            return False
        try:
            data = base64.b64decode(thumbnail.split(",", 1)[1], validate=True)
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                # A subfolder model's cache folder may not exist yet; imwrite does not say.
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                return cv2.imwrite(str(cache_path.with_suffix(".jpeg")), image)
        except (ValueError, IndexError, cv2.error):
            pass
        return False

    def get_model_path(self, model_type, name, hash=None, default=None):
        from ruinedfooocus.app.state import path_manager

        # Look through folders for the filename
        filename = self.get_file(model_type, name)

        # Try looking for model using the hash
        if filename is None and hash is not None:
            filename = self.get_file_from_hash(model_type, hash)
            if filename is not None:
                print(f"INFO: Found {filename} from hash")

        # Download the selected catalog entry for checkpoints and LoRAs.
        # Do not replace a missing custom model with an unrelated default.
        if filename is None and model_type in ("checkpoints", "loras"):
            from ruinedfooocus.app.arguments import args

            if not args.offline and os.environ.get("RF_OFFLINE") != "1":
                filename = path_manager.get_folder_file_path(model_type, name)
                if filename is not None:
                    threading.Thread(
                        target=self.civit_update_worker,
                        args=(model_type, self.model_dirs[model_type]),
                        daemon=True,
                    ).start()

        # If we don't have a filename, get the default.
        if filename is None and default is not None:
            name = path_manager.get_folder_file_path(
                model_type,
                default,
            )
            filename = self.get_file(model_type, name)
            if filename is not None:
                print(f"INFO: Using {filename} (default)")

        if filename is None:
            print(f"Could not find file: {name}")
            if hash is not None and hash != "None":
                print(f"    SHA256: {hash}")
                data = self.search_civitai_with_hash(hash)
                if data is not None and data.get("modelId", None) is not None:
                    print(f"    Download link: https://civitai.com/models/{data.get('modelId')}")
                print(f"    Search here: https://civitaiarchive.com/sha256/{hash}")

        return filename

    def get_keywords(self, model):
        keywords = model.get("trainedWords", [""])
        return keywords

    def get_model_base(self, model):
        return (model or {}).get("baseModel", "Unknown")

    def get_model_type(self, model):
        res = (model or {}).get("model", None)
        if res is not None:
            res = res.get("type", "Unknown")
        else:
            res = "Unknown"
        return res

    def get_image(self, model, path):
        from ruinedfooocus.app.state import settings
        from ruinedfooocus.features.models import model_sources
        from ruinedfooocus.features.models.model_previews import civitai_still_url

        if self.offline:
            return False

        caption = (
            Path(path).stem
            if "caption" in settings.default_settings.get("model_preview", "").split(",")
            else ""
        )
        previews = model.get("images") or []
        if not isinstance(previews, list):
            return False
        usable = [
            preview
            for preview in previews
            if isinstance(preview, dict)
            and isinstance(preview.get("url"), str)
            and preview.get("type", "image") in ("image", "video")
            and "cdn-thumbnails.huggingface.co/social-thumbnails/" not in preview["url"]
        ]
        # Pictures first; a model shown only by videos still gets a still frame.
        usable.sort(key=lambda preview: preview.get("type", "image") == "video")
        attempted = set()
        for preview in usable[:5]:
            # Civitai renders a small static JPEG of any picture, animation or
            # video; the original (often many MB, or a video) is the fallback.
            still = civitai_still_url(preview["url"], video=preview.get("type") == "video")
            for url in (still, preview["url"]) if still else (preview["url"],):
                if url in attempted:
                    continue
                attempted.add(url)
                if self._fetch_preview(url, path, caption):
                    return True
                if model_sources.hf_metadata.cooling_down():
                    return False
        return False

    def _fetch_preview(self, url, path, caption):
        """Download one bounded preview (picture or video) and publish its thumbnail."""
        from ruinedfooocus.features.models.model_previews import write_preview
        from ruinedfooocus.features.models import model_sources
        from urllib.parse import urlparse

        host = urlparse(url).hostname or ""
        huggingface = host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co"))
        try:
            if huggingface:
                data = model_sources.hf_metadata.read(url, 64 * 1024 * 1024)
            else:
                with self.session.get(url, timeout=(5, 20), stream=True) as response:
                    response.raise_for_status()
                    data = bytearray()
                    started = time.monotonic()
                    for chunk in response.iter_content(65536):
                        if (
                            len(data) + len(chunk) > 64 * 1024 * 1024
                            or time.monotonic() - started > 60
                        ):
                            raise ValueError("Preview exceeds the download size or time limit")
                        data.extend(chunk)
            write_preview(bytes(data), path, caption)
            return True
        except Exception as error:
            if not huggingface:
                print(f"Could not update preview for {Path(path).stem}: {error}")
        return False
