"""The models that search documents in Chat: which are offered, which are here, and what each
one expects around a text.

Offered files are pinned in resources/model_catalogue/manifests/rag_embedding_models.json.
Any other embedding GGUF in Chat's model folders can be chosen too: its own header says how
it makes a vector.
"""

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

from ruinedfooocus.core.remembered import remembered
from ruinedfooocus.core.settings_schema import (
    AUTO_EMBEDDING_MODEL,
    LLAMA_EMBEDDING_MODELS,
    OWN_EMBEDDING_PREFIX,
    TXTAI_EMBEDDING_MODELS,
)

# llama.cpp's architectures that only make vectors (b13701, src/llama-arch.cpp).
ENCODERS = frozenset(
    (
        "bert",
        "modern-bert",
        "nomic-bert",
        "nomic-bert-moe",
        "neo-bert",
        "jina-bert-v2",
        "jina-bert-v3",
        "eurobert",
        "gemma-embedding",
        "gemma-embedding2",
        "llama-embed",
    )
)
_POOLING = {1: "mean", 2: "cls", 3: "last"}  # 0: none, 4: a reranker.
_GEMMA = ("task: search result | query: ", "title: none | text: ")
_INSTRUCT = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
)
_SENTENCE = "Represent this sentence for searching relevant passages: "
# What a publisher's model card puts before a question and before a passage, by a part of the
# file's or the model's name. The first match counts.
_PREFIXES = (
    ("embeddinggemma", *_GEMMA),
    ("nomic-embed", "search_query: ", "search_document: "),
    ("qwen3-embedding", _INSTRUCT.rstrip(" "), ""),
    ("harrier", _INSTRUCT, ""),
    ("arctic-embed-m-v2", "query: ", ""),
    ("arctic-embed-l-v2", "query: ", ""),
    ("arctic-embed", _SENTENCE, ""),
    ("mxbai-embed-large", _SENTENCE, ""),
    ("bge-small-en", _SENTENCE, ""),
    ("bge-base-en", _SENTENCE, ""),
    ("bge-large-en", _SENTENCE, ""),
    ("multilingual-e5", "query: ", "passage: "),
    ("e5-small", "query: ", "passage: "),
    ("e5-base", "query: ", "passage: "),
    ("e5-large", "query: ", "passage: "),
    ("jina-embeddings-v5", "Query: ", "Document: "),
)


@dataclass(frozen=True)
class LlamaEmbeddingModel:
    """One embedding GGUF; ``path`` is set for a file found on this PC."""

    id: str
    label: str
    file: str
    size: int
    pooling: str
    max_tokens: int
    dimensions: int | None = None
    query_prefix: str = ""
    document_prefix: str = ""
    min_score: float = 0.0
    note: str = ""
    licence: str = ""
    url: str = ""
    sha256: str | None = None
    path: str | None = None

    @property
    def identity(self):
        """What makes two sets of vectors comparable: the file and how it is asked."""
        return {
            "engine": "llama.cpp",
            "model_id": self.id,
            "file": self.file,
            "size": self.size,
            "sha256": self.sha256,
            "pooling": self.pooling,
            "max_length": self.max_tokens,
            "dimensions": self.dimensions,
            "query_prefix": self.query_prefix,
            "document_prefix": self.document_prefix,
            "min_score": self.min_score,
        }


@lru_cache(maxsize=1)
def offered():
    """The pinned models, the one Auto prefers first."""
    from ruinedfooocus.core.model_catalogue import manifests_directory

    path = manifests_directory() / "rag_embedding_models.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["llama_models"]
    if tuple(row["id"] for row in rows) != LLAMA_EMBEDDING_MODELS:
        raise ValueError("Bundled Chat embedding catalogue is incomplete.")
    return tuple(
        LlamaEmbeddingModel(
            url=f"https://huggingface.co/{row['id']}/resolve/{row['revision']}/{row['file']}",
            **{key: value for key, value in row.items() if key != "revision"},
        )
        for row in rows
    )


@remembered("embedding header")
def _header(path, _signature):
    from ruinedfooocus.features.models.gguf_metadata import read_scalar_numbers, read_scalar_strings

    strings = read_scalar_strings(path, ("general.architecture", "general.name"))
    arch = strings.get("general.architecture", "")
    keys = {
        name: f"{arch}.{name}"
        for name in ("pooling_type", "context_length", "embedding_length", "embedding_length_out")
    }
    numbers = read_scalar_numbers(path, keys.values())
    return {
        "architecture": arch,
        "name": strings.get("general.name", ""),
        **{name: numbers.get(key) for name, key in keys.items()},
    }


def header(path):
    from ruinedfooocus.features.models.model_identity import file_signature

    return _header(str(path), file_signature(path))


def is_embedding_file(path):
    """Whether a GGUF was made to turn text into vectors. A chat model has no pooling in its
    header, a reranker answers with a score instead of a vector."""
    try:
        found = header(path)
    except Exception:
        return False  # Unreadable or still being written.
    pooling = found["pooling_type"]
    if pooling is None:
        return found["architecture"] in ENCODERS
    return pooling in _POOLING


def prefixes(*names):
    """(before a question, before a passage) for a model known by one of its names."""
    for name in names:
        key = "-".join(str(name).casefold().replace("_", "-").split())
        for part, query, document in _PREFIXES:
            if part in key:
                return query, document
    return "", ""


def from_file(path):
    """An embedding GGUF of the user's, described by its own header."""
    path = Path(path)
    found = header(path)
    query, document = prefixes(path.name, found["name"])
    return LlamaEmbeddingModel(
        id=OWN_EMBEDDING_PREFIX + str(path),
        label=path.stem,
        file=path.name,
        size=path.stat().st_size,
        pooling=_POOLING.get(found["pooling_type"], "mean"),
        max_tokens=int(found["context_length"] or 512),
        dimensions=found["embedding_length_out"] or found["embedding_length"],
        query_prefix=query,
        document_prefix=document,
        path=str(path),
    )


def folders():
    """Where embedding files are looked for: their own folder, then Chat's."""
    from ruinedfooocus.app.state import path_manager
    from ruinedfooocus.core.path import rag_root

    chat = path_manager.paths.get("path_llm") or []
    chat = [chat] if isinstance(chat, str) else chat
    return list(dict.fromkeys([rag_root(), *(path_manager.get_abspath(item) for item in chat)]))


def _files():
    """{lower-case file name: path} of the complete GGUFs in those folders."""
    from ruinedfooocus.features.chat import gguf_split

    found = {}
    for folder in folders():
        try:
            paths = sorted(Path(folder).rglob("*.gguf"))
        except OSError:
            continue  # A drive that is not there now.
        for path in paths:
            if path.is_file() and gguf_split.part(path.name) is None:
                found.setdefault(path.name.casefold(), path)
    return found


def _installed(model, files):
    path = files.get(model.file.casefold())
    try:
        return path if path is not None and path.stat().st_size == model.size else None
    except OSError:
        return None


def own_files(files=None):
    """The user's embedding GGUFs that are none of the offered ones."""
    files = _files() if files is None else files
    known = {_installed(model, files) for model in offered()}
    return [
        from_file(path)
        for path in files.values()
        if path not in known and is_embedding_file(path) and "mmproj" not in path.name.casefold()
    ]


def llama_model(model_id):
    """The described model with its path when its file is here; None for another id."""
    model_id = str(model_id)
    if model_id.startswith(OWN_EMBEDDING_PREFIX):
        path = Path(model_id.removeprefix(OWN_EMBEDDING_PREFIX))
        return from_file(path) if path.is_file() and is_embedding_file(path) else None
    for model in offered():
        if model.id == model_id:
            path = _installed(model, _files())
            return model if path is None else _with_path(model, path)
    return None


def _with_path(model, path):
    from dataclasses import replace

    return replace(model, path=str(path))


def resolve(model_id, *, offline=False):
    """The id to use for a saved choice. Auto takes the best installed model that is quick on
    any PC, else the first offered one, which downloads once. The older MiniLM models count
    only when nothing can be downloaded: in Russian they found the right place in 61 of 100
    questions, the others in 93 to 96."""
    model_id = str(model_id or AUTO_EMBEDDING_MODEL)
    if model_id.startswith(OWN_EMBEDDING_PREFIX) and llama_model(model_id) is None:
        print(f"[Chat] Document search: {model_id} is gone; using Auto.")
        model_id = AUTO_EMBEDDING_MODEL
    if model_id != AUTO_EMBEDDING_MODEL:
        return model_id
    files = _files()
    for model in offered():
        if _installed(model, files):
            return model.id
    if offline:
        from ruinedfooocus.features.chat.rag_preparation import txtai_installed

        for legacy in reversed(TXTAI_EMBEDDING_MODELS):  # The multilingual one first.
            if txtai_installed(legacy):
                return legacy
        for model in own_files(files):
            return model.id
    return offered()[0].id


def choices(selected=AUTO_EMBEDDING_MODEL):
    """Rows for Settings: {id, label, note, bytes, installed, licence}. An older MiniLM model is
    listed only when it is here or chosen."""
    from ruinedfooocus.features.chat.rag_preparation import model_downloads

    files = _files()
    rows = [
        {
            "id": model.id,
            "label": model.label,
            "note": model.note,
            "bytes": model.size,
            "installed": _installed(model, files) is not None,
            "licence": model.licence,
        }
        for model in offered()
    ]
    rows += [
        {
            "id": model.id,
            "label": model.label,
            "note": "Your own file",
            "bytes": model.size,
            "installed": True,
            "licence": "",
        }
        for model in own_files(files)
    ]
    for model_id, state in model_downloads().items():
        if model_id in TXTAI_EMBEDDING_MODELS and (state["installed"] or model_id == selected):
            rows.append(
                {
                    "id": model_id,
                    "label": model_id.rsplit("/", 1)[-1],
                    "note": "Older, many languages"
                    if "multilingual" in model_id
                    else "Older, English only",
                    "bytes": state["bytes"],
                    "installed": state["installed"],
                    "licence": "Apache-2.0",
                }
            )
    return rows
