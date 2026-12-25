"""Find chat models to download the way LM Studio does: curated GGUF builds, trending
and newest repositories and free search on Hugging Face's public API, each with its
quantizations, sizes and whether they fit this PC (full GPU, partial, CPU, too large).

LM Studio's own hub has no public API; its staff-picked builds are published as the
lmstudio-community organization on Hugging Face, which is what "Curated" reads.
"""

import json
import re
import time
from pathlib import Path

from ruinedfooocus.features.chat.draft_models import SPEC_TYPES

GB = 1024**3
CURATED_AUTHOR = "lmstudio-community"
FEEDS = ("curated", "newest", "trending", "search")
_EXPAND = (
    "gguf",
    "pipeline_tag",
    "downloads",
    "likes",
    "lastModified",
    "tags",
    "gated",
    "author",
    "siblings",
)
KINDS = ("chat", "vision")
# Models made to read pictures (captioning, review), not general assistants.
_VISION_NAME = re.compile(
    r"(?:^|[-_ ])(?:VL|VLM)(?:$|[-_ \d])|smolvlm|llava|moondream|minicpm-v|florence|pixtral|vision",
    re.I,
)
# Small models that only speed another one up: they cannot chat.
_DRAFTER_NAME = re.compile(r"dflash|dspark|eagle-?3|speculator", re.I)
_MAX_AGE = 3 * 3600
# Quantizations best first when they fit: higher precision, then the common K-quants.
_PREFERENCE = ("Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S", "IQ4_XS", "IQ4_NL", "Q4_0")
_QUANT = re.compile(
    r"((?:UD-)?(?:I?Q\d(?:_[A-Z0-9]+)*|BF16|F16|F32|MXFP4))",
    re.IGNORECASE,
)
_SPLIT = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def _get(url, params=None):
    import requests

    reply = requests.get(url, params=params, timeout=20, headers={"User-Agent": "RuinedFooocus"})
    reply.raise_for_status()
    from ruinedfooocus.core.config_io import answer_json

    return answer_json(reply, "Hugging Face")


def _cached(cache_dir, key, fetch):
    path = Path(cache_dir) / "chat-discovery" / (re.sub(r"[^\w.-]+", "_", key)[:120] + ".json")
    try:
        if time.time() - path.stat().st_mtime < _MAX_AGE:
            return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    data = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


def _params_label(total):
    if not isinstance(total, (int, float)) or total <= 0:
        return None
    return f"{total / 1e9:.1f}B".replace(".0B", "B") if total >= 1e9 else f"{total / 1e6:.0f}M"


def is_vision_model(name):
    """A model made to read pictures (Qwen-VL, SmolVLM, LLaVA...), by its name."""
    return bool(_VISION_NAME.search(Path(str(name)).name))


def template_capabilities(template):
    """Tool use and reasoning from a chat template (as Chat decides to offer tools)."""
    template = template if isinstance(template, str) else ""
    return dict(
        tools="tools" in template and "tool_call" in template,
        reasoning=any(
            mark in template
            for mark in ("<think>", "reasoning_content", "enable_thinking", "reasoning_effort")
        ),
    )


def _entry(item):
    tags = item.get("tags") or []
    gguf = item.get("gguf") if isinstance(item.get("gguf"), dict) else {}
    names = [str(s.get("rfilename", "")) for s in item.get("siblings") or [] if isinstance(s, dict)]
    # Vision is real only when the repository ships the projector llama.cpp needs.
    projector = any("mmproj" in Path(name).name.lower() for name in names)
    capabilities = template_capabilities(gguf.get("chat_template"))
    vision = projector or item.get("pipeline_tag") == "image-text-to-text"
    picture_model = bool(_VISION_NAME.search(item["id"].split("/", 1)[1]))
    license_tag = next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None)
    base = next((t.split(":", 1)[1] for t in tags if t.startswith("base_model:")), None)
    return dict(
        repository=item["id"],
        name=item["id"].split("/", 1)[1],
        author=item["id"].split("/", 1)[0],
        curated=item["id"].split("/", 1)[0] == CURATED_AUTHOR,
        downloads=int(item.get("downloads") or 0),
        likes=int(item.get("likes") or 0),
        updated=str(item.get("lastModified") or "")[:10],
        parameters=_params_label(gguf.get("total")),
        architecture=gguf.get("architecture"),
        context_length=gguf.get("context_length"),
        vision=vision,
        tools=capabilities["tools"],
        reasoning=capabilities["reasoning"],
        # A vision model reads pictures; a chat model talks (and may see as well).
        kind="vision" if vision and picture_model else "chat",
        license=license_tag,
        base_model=base,
    )


def search(feed, cache_dir, query="", limit=40, kind="chat"):
    """GGUF repositories of one kind (chat or vision) for one feed, most relevant first."""
    if feed not in FEEDS:
        raise ValueError(f"Unknown feed: {feed}.")
    if kind not in KINDS:
        raise ValueError(f"Unknown kind: {kind}.")
    # More are read than shown: the kind is decided per repository.
    params = [("filter", "gguf"), ("limit", str(limit * 3)), ("direction", "-1")]
    params += [("expand[]", key) for key in _EXPAND]
    if feed == "curated":
        params += [("author", CURATED_AUTHOR), ("sort", "downloads")]
    elif feed == "newest":
        params += [("author", CURATED_AUTHOR), ("sort", "lastModified")]
    elif feed == "trending":
        params += [("sort", "trendingScore")]
        if kind == "vision":
            # Picture models are rarely near the top of all GGUF: ask for them.
            params += [("pipeline_tag", "image-text-to-text")]
    else:
        if not query.strip():
            return []
        params += [("search", query.strip()[:80]), ("sort", "downloads")]
    key = f"{feed}-{kind}-{query.strip().lower()}-{limit}"
    items = _cached(cache_dir, key, lambda: _get("https://huggingface.co/api/models", params))
    result = []
    for item in items if isinstance(items, list) else []:
        identity = item.get("id") if isinstance(item, dict) else None
        if (
            not isinstance(identity, str)
            or "/" not in identity
            or item.get("gated")
            # Chat models only: text or text-and-image generation.
            or item.get("pipeline_tag") not in (None, "text-generation", "image-text-to-text")
        ):
            continue
        entry = _entry(item)
        if entry["architecture"] in SPEC_TYPES or _DRAFTER_NAME.search(entry["name"]):
            continue
        if entry["kind"] == kind:
            result.append(entry)
    return result[:limit]


def _quant_name(filename):
    match = _QUANT.search(Path(filename).stem)
    return match.group(1).upper() if match else "Original"


def repository_files(repository, cache_dir):
    """{quantizations: [{quant, files:[{name,bytes,sha256}], bytes}], projectors, revision}."""
    if not re.fullmatch(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*", repository or ""):
        raise ValueError("Choose a Hugging Face repository (owner/name).")
    manifest = _cached(
        cache_dir,
        f"repo-{repository}",
        lambda: _get(f"https://huggingface.co/api/models/{repository}", {"blobs": "true"}),
    )
    revision = manifest.get("sha") or "main"
    groups, projectors = {}, []
    for sibling in manifest.get("siblings") or []:
        name = sibling.get("rfilename") or ""
        lfs = sibling.get("lfs") if isinstance(sibling.get("lfs"), dict) else {}
        size = sibling.get("size") or lfs.get("size")
        digest = str(lfs.get("sha256") or lfs.get("oid") or "").lower()
        if not name.lower().endswith(".gguf") or not isinstance(size, int) or size <= 0:
            continue
        row = dict(name=name, bytes=size, sha256=digest if len(digest) == 64 else None)
        if "mmproj" in Path(name).name.lower():
            projectors.append(row)
            continue
        split = _SPLIT.search(name)
        group = _SPLIT.sub(".gguf", name) if split else name
        groups.setdefault(group, []).append(row)
    quantizations = []
    for group, files in groups.items():
        files.sort(key=lambda row: row["name"])
        quantizations.append(
            dict(
                quant=_quant_name(group),
                name=Path(group).name,
                files=files,
                bytes=sum(row["bytes"] for row in files),
            )
        )
    quantizations.sort(key=lambda row: row["bytes"])
    # The smallest full-precision projector is enough for llama.cpp.
    projectors.sort(key=lambda row: row["bytes"])
    return dict(
        repository=repository,
        revision=revision,
        quantizations=quantizations,
        projectors=projectors,
    )


def find_projector(model, cache_dir, filename=""):
    """The picture reader published beside an installed chat model, or None:
    {url, filename, bytes, sha256}. Only the repository that holds this very file (its name
    and size) counts: another model's reader does not fit. ``filename``: the name it is
    looked for under, when the model's record gives one."""
    from ruinedfooocus.features.chat.draft_models import base_name

    model = Path(model)
    size, base = model.stat().st_size, base_name(model.name)
    repositories = [read_sidecar(model).get("repository")]
    params = [("search", base[:80]), ("filter", "gguf"), ("limit", "20")]
    params += [("sort", "downloads"), ("direction", "-1"), ("expand[]", "siblings")]
    found = _cached(
        cache_dir,
        f"projector-{base.lower()}",
        lambda: _get("https://huggingface.co/api/models", params),
    )
    for item in found if isinstance(found, list) else []:
        names = {
            Path(str(row.get("rfilename", ""))).name
            for row in item.get("siblings") or []
            if isinstance(row, dict)
        }
        if model.name in names and any("mmproj" in name.lower() for name in names):
            repositories.append(item.get("id"))
    for repository in dict.fromkeys(filter(None, repositories)):
        files = repository_files(repository, cache_dir)
        held = any(
            Path(row["name"]).name == model.name and row["bytes"] == size
            for group in files["quantizations"]
            for row in group["files"]
        )
        if held and files["projectors"]:
            row = files["projectors"][0]
            source = f"https://huggingface.co/{repository}/resolve/{files['revision']}"
            return dict(
                url=f"{source}/{row['name']}",
                # Named for the model: Chat's Auto finds a reader by that name and its width.
                filename=filename or f"mmproj-{base}-{_quant_name(row['name'])}.gguf",
                bytes=row["bytes"],
                sha256=row["sha256"],
            )
    return None


def memory_need(model_bytes, projector_bytes=0, context=8192):
    """Weights, projector and a KV cache for an 8K context plus runtime buffers."""
    kv = min(model_bytes * 0.12, 4 * GB) * context / 8192
    return int(model_bytes + projector_bytes + kv + 0.6 * GB)


def fit(need, vram, ram):
    """LM Studio's four verdicts: full GPU offload, partial, CPU only, will not fit."""
    if vram and need <= vram * 0.92:
        return "full_gpu"
    if vram and ram and need <= vram * 0.92 + ram * 0.6:
        return "partial_gpu"
    if ram and need <= ram * 0.6:
        return "cpu"
    return "too_large"


def with_fit(files, vram, ram):
    """Each quantization with its memory need and verdict; one marked recommended."""
    projector = files["projectors"][0]["bytes"] if files["projectors"] else 0
    for row in files["quantizations"]:
        row["memory_bytes"] = memory_need(row["bytes"], projector)
        row["fit"] = fit(row["memory_bytes"], vram, ram)
    recommended = None
    for wanted in _PREFERENCE:
        for row in files["quantizations"]:
            if row["quant"] == wanted and row["fit"] == "full_gpu":
                recommended = row
                break
        if recommended:
            break
    if recommended is None:
        fitting = [r for r in files["quantizations"] if r["fit"] in ("full_gpu", "partial_gpu")]
        recommended = next((r for r in fitting if r["quant"] == "Q4_K_M"), None) or (
            fitting[-1] if fitting else None
        )
    for row in files["quantizations"]:
        row["recommended"] = row is recommended
    return files


def sidecar(model_path):
    return Path(str(model_path) + ".json")


def write_sidecar(model_path, repository, revision, projector=None):
    """Remember where a discovered model came from and its vision projector."""
    data = {"repository": repository, "revision": revision}
    if projector:
        data["mmproj"] = projector
    sidecar(model_path).write_text(json.dumps(data, indent=1), encoding="utf-8")


def read_sidecar(model_path):
    try:
        data = json.loads(sidecar(model_path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}
