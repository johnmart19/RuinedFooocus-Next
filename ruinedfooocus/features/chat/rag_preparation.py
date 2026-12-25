"""Capture the document search model's files before Chat compute and open it there."""

from concurrent.futures import CancelledError
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

from ruinedfooocus.core.paths import data_path
from ruinedfooocus.core.preparation import PreparationRequest, preparation_service, verify_file
from ruinedfooocus.core.settings_schema import (
    AUTO_EMBEDDING_MODEL,
    RAG_EMBEDDING_DEVICES,
    TXTAI_EMBEDDING_MODELS,
)
from ruinedfooocus.features.chat.model_preparation import ModelPreparation, ModelTransfer
from ruinedfooocus.features.models.model_identity import cached_file_sha256, file_signature

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"  # Its files have no folder of their own name.


@dataclass(frozen=True)
class RagModel:
    model_id: str
    label: str
    revision: str
    files: tuple
    contract: str

    @property
    def identity(self):
        return json.loads(self.contract)


@lru_cache(maxsize=1)
def model_specs():
    """Finite bundled manifests only; no discovery, network or model imports."""
    from ruinedfooocus.core.model_catalogue import manifests_directory

    path = manifests_directory() / "rag_embedding_models.json"
    if path.stat().st_size > 64 * 1024:
        raise ValueError("Bundled Chat embedding catalogue is too large.")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or {row["id"] for row in data["models"]} != set(
        TXTAI_EMBEDDING_MODELS
    ):
        raise ValueError("Bundled Chat embedding catalogue is incomplete.")
    result = []
    for row in data["models"]:
        identity = dict(row["encoding"])
        manifest = json.dumps(row["files"], sort_keys=True, separators=(",", ":"))
        identity["manifest_sha256"] = hashlib.sha256(manifest.encode()).hexdigest()
        result.append(
            RagModel(
                row["id"],
                row["label"],
                row["revision"],
                tuple(tuple(item) for item in row["files"]),
                json.dumps(identity, sort_keys=True),
            )
        )
    return tuple(result)


def model_downloads():
    """{model id: {installed, bytes}}: whether each encoder's pinned files are complete
    on disk, and what downloading it takes (from the bundled manifest)."""
    result = {}
    for spec in model_specs():
        try:
            prepared = _capture_embedding_model(cpu=True, offline=True, model_id=spec.model_id)
            installed = all(Path(item.destination).is_file() for item in prepared.artifacts)
        except Exception:
            installed = False
        result[spec.model_id] = dict(
            installed=installed, bytes=sum(size for _, size, _ in spec.files)
        )
    return result


def txtai_installed(model_id):
    return bool(model_downloads()[model_id]["installed"])


def model_spec(model_id):
    for item in model_specs():
        if item.model_id == model_id:
            return item
    raise ValueError("Choose a listed Chat embedding model.")


def embedding_device_policy(values, launch_args):
    """Return the effective placement choice and its owner without probing devices."""
    from ruinedfooocus.packaging.backend_preferences import force_cpu_for_auxiliary

    saved = values.get("rag_embedding_device", "Auto")
    if saved not in RAG_EMBEDDING_DEVICES:
        raise ValueError("Choose Auto or CPU for Chat text embeddings.")
    if values.get("cpu_everywhere") or force_cpu_for_auxiliary(launch_args):
        return "CPU", "global"
    if saved == "CPU":
        return "CPU", "profile"
    return saved, "profile"


def capture_chat_rag(sources, values, *, launch_args=None):
    """The document search model a request with long documents needs, as the settings say."""
    if not sources:
        return None
    if launch_args is None:
        from ruinedfooocus.app.arguments import args as launch_args

    from ruinedfooocus.features.chat.embedding_models import llama_model, resolve

    device, owner = embedding_device_policy(values, launch_args)
    cpu = device == "CPU"
    offline = bool(getattr(launch_args, "offline", False)) or os.environ.get("RF_OFFLINE") == "1"
    model_id = resolve(values.get("rag_embedding_model", AUTO_EMBEDDING_MODEL), offline=offline)
    model = llama_model(model_id)
    if model is None:
        return _capture_embedding_model(cpu=cpu, offline=offline, model_id=model_id)
    # Which llama.cpp build to start: the one Chat runs with.
    runtime = {
        "llama_backend": values.get("llama_backend") or "Auto",
        "llm_vram_margin_mb": values.get("llm_vram_margin_mb"),
        "cpu_only_build": cpu and owner == "global",
    }
    return _capture_llama_model(model, cpu=cpu, offline=offline, runtime=runtime)


def _capture_llama_model(model, *, cpu, offline, runtime):
    """One GGUF: the offered file, or the user's own as it is."""
    from ruinedfooocus.core.path import rag_root

    path = Path(model.path) if model.path else rag_root() / model.file
    policy = {
        "gpu": not bool(cpu),
        "offline": bool(offline),
        "encoder": model.identity,
        "runtime": runtime,
    }
    return ModelPreparation(
        path.resolve(),
        (PreparationRequest(model.url, path, model.size, model.sha256, model_root=path.parent),),
        json.dumps(policy, sort_keys=True),
    )


def _capture_embedding_model(*, cpu, offline, model_id):
    """No acquisition/runtime import; reuse an already complete pinned snapshot."""
    spec = model_spec(model_id)
    files = spec.files
    from ruinedfooocus.core.path import rag_root

    model_root = rag_root()
    directory = (
        model_root / spec.revision
        if model_id == MODEL_ID
        else model_root / model_id.rsplit("/", 1)[-1] / spec.revision
    )
    if not all((directory / name).is_file() for name, _, _ in files):
        try:
            cached = Path(
                snapshot_download(spec.model_id, revision=spec.revision, local_files_only=True)
            )
        except LocalEntryNotFoundError:
            cached = None
        if cached is not None and all((cached / name).is_file() for name, _, _ in files):
            directory = cached
            model_root = cached
    directory = directory.resolve()
    policy = {"gpu": not bool(cpu), "offline": bool(offline), "encoder": spec.identity}
    return ModelPreparation(
        directory,
        tuple(
            PreparationRequest(
                f"https://huggingface.co/{spec.model_id}/resolve/{spec.revision}/{name}",
                directory / name,
                size,
                checksum,
                model_root=model_root,
            )
            for name, size, checksum in files
        ),
        json.dumps(policy, sort_keys=True),
    )


def _damage(artifact, cancelled):
    """What is wrong with a file of the search model, or None."""
    try:
        verify_file(artifact.destination, replace(artifact, sha256=None), cancelled)
        if (
            artifact.sha256
            and cached_file_sha256(artifact.destination, data_path("cache", "hashes")).lower()
            != artifact.sha256
        ):
            return "its checksum is not the published one"
    except OSError as error:
        return str(error)
    return None


def _remove_damaged(artifact, damage, prepared, cancelled, service):
    """Delete a damaged file (a power cut) that RF downloaded itself, so it is fetched again.
    Every question ended in an error before. A file in another folder is the user's."""
    from ruinedfooocus.core.path import rag_root
    from ruinedfooocus.core.translation_manager import localize

    path = artifact.destination
    if not artifact.url or not path.is_relative_to(Path(rag_root()).resolve()):
        text = localize(
            "The document search model is damaged. Delete this file, or choose another document "
            "search model in Settings."
        )
        raise ValueError(f"{text}\n{path}")
    if prepared.settings["offline"]:
        raise ValueError(
            localize(
                "The document search model is damaged. Go online, then ask again: it is downloaded "
                "once more."
            )
        )
    print(f"[Chat] Document search: {path.name} is damaged ({damage}). Downloading it again.")
    from ruinedfooocus.features.chat import embedding_index

    embedding_index.forget()  # Windows keeps the file of a running model.
    with service.artifact_lease(path, write=True, cancelled=cancelled):
        path.unlink(missing_ok=True)


def prepare_rag(prepared, *, cancelled=None, progress=None, service=preparation_service):
    """Use the existing transfer/subscription service in the preparation lane."""
    if prepared is None:
        return None
    if cancelled is not None and cancelled.is_set():
        raise CancelledError()
    if prepared.settings["offline"] and not prepared.present:
        raise ValueError(
            "Searching a long document needs a search model, downloaded once. "
            "Turn on Online mode and ask again."
        )
    missing = []
    for artifact in prepared.artifacts:
        if not artifact.destination.is_file():
            missing.append(artifact)
            continue
        with service.artifact_lease(artifact.destination, cancelled=cancelled):
            damaged = _damage(artifact, cancelled)
        if damaged:
            _remove_damaged(artifact, damaged, prepared, cancelled, service)
            missing.append(artifact)
    if not missing:
        return prepared
    transfer = ModelTransfer(replace(prepared, artifacts=tuple(missing)), service=service)
    last = None
    try:
        while not transfer.done():
            if progress is not None and transfer.progress != last:
                last = transfer.progress
                progress(*last)
            if cancelled is not None:
                if cancelled.wait(0.05):
                    raise CancelledError()
            else:
                time.sleep(0.05)
        if cancelled is not None and cancelled.is_set():
            raise CancelledError()
        transfer.result()
        if progress is not None:
            progress(*transfer.progress)
        return prepared
    finally:
        if not transfer.done():
            transfer.cancel()


def open_index(prepared, *, check=None):
    """The index of the captured model: txtai's Embeddings, or RF's own over llama.cpp. Both
    have index(), search() and close()."""
    if prepared.settings["encoder"].get("engine") == "llama.cpp":
        from ruinedfooocus.features.chat.embedding_index import LlamaIndex

        return LlamaIndex(prepared, check=check)
    if not prepared.present or not prepared.model.is_dir():
        raise RuntimeError("The document search model is incomplete; send the message again.")
    from txtai import Embeddings

    return Embeddings(
        content=False,
        path=str(prepared.model),
        # txtai's native device resolver short-circuits to CPU on None.
        # False still enters its accelerator availability probes.
        gpu=True if prepared.settings["gpu"] else None,
        maxlength=prepared.settings["encoder"]["max_length"],
        # txtai forwards vectors to AutoModel.from_pretrained; its top-level
        # device option does not control HFVectors placement. Tokenizer/pooling
        # metadata also resolve within this complete absolute local directory.
        vectors={"local_files_only": True, "trust_remote_code": False},
    )


def index_identity(prepared):
    """Stat-only: the search model's files, to notice that they changed during a search."""
    return [file_signature(artifact.destination) for artifact in prepared.artifacts]
