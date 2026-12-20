"""Models the Editor's image tools can download: every catalogue variant per tool,
with its size and an estimated VRAM need, so a tool without a local model offers
its choices instead of hiding them.
"""

import json
import threading
from pathlib import Path

# Each tool: which catalogue entries serve it, and working memory on top of the
# weights (activations, tiles; SeedVR2 also loads its codec and restores in tiles).
TOOLS = {
    "upscale": (lambda key, entry: entry.get("path") == "path_upscalers", 1.0),
    "rembg": (lambda key, entry: entry.get("path") == "path_background_removal", 1.0),
    "depth-map": (lambda key, entry: "depth_anything_3" in key, 1.0),
    "detect": (lambda key, entry: "rt_detr" in key, 0.5),
    "segment": (lambda key, entry: "/sam3" in key, 1.0),
    "restore-seedvr2": (
        lambda key, entry: key.startswith("diffusion_models/seedvr2"),
        4.0,
    ),
    "wevisone": (lambda key, entry: "wevisone" in key, 1.5),
    "face-landmarks": (lambda key, entry: "mediapipe_face" in key, 0.25),
    # Create: ControlNet presets (cn_<type>) and the SDXL union model, Lotus depth,
    # Krea 2's style LoRA (loaded beside the image model: no working memory of its own).
    "controlnet": (lambda key, entry: entry.get("path") == "path_controlnet", 1.0),
    "lotus-depth": (lambda key, entry: "lotus-depth" in key, 1.0),
    "krea-style": (lambda key, entry: "krea2_style_reference" in key, 0.0),
    # Create's reference adapters and SDXL refiner (loaded beside the image model).
    "reference-redux": (lambda key, entry: key.startswith("style_models/flux1-redux"), 0.0),
    "reference-redux-vision": (lambda key, entry: key.startswith("clip_vision/sigclip"), 0.0),
    "reference-photomaker": (lambda key, entry: key.startswith("photomaker/"), 0.0),
    "refiner": (lambda key, entry: key.startswith("checkpoints/sd_xl_refiner"), 0.0),
}
GB = 1024**3
_SIZES_LOCK = threading.Lock()
_FETCHING = set()


def _sizes_file(cache_dir):
    return Path(cache_dir) / "tool-file-sizes.json"


def known_sizes(cache_dir):
    try:
        data = json.loads(_sizes_file(cache_dir).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _installed(manager, entry):
    folder = str(entry.get("path", "")).removeprefix("path_")
    name = entry.get("filename") or ""
    try:
        roots = manager.get_model_folders(folder)
    except Exception:
        return False
    return any((Path(root) / name).is_file() for root in roots)


def vram_estimate(size, working_gb):
    """Weights plus the tool's working memory; None while the size is unknown."""
    return None if size is None else int(size + working_gb * GB)


def label(entry):
    return Path(entry.get("filename") or "").stem


def tool_downloads(manager, cache_dir, entries=None, *, fetch=True):
    """{tool: [{key, label, filename, bytes, vram_bytes}]} of catalogue models not on disk."""
    if entries is None:
        from ruinedfooocus.core.model_catalogue import load_catalogue

        entries, _ = load_catalogue()
    sizes = known_sizes(cache_dir)
    result, unknown = {}, []
    for tool, (matches, working_gb) in TOOLS.items():
        rows = []
        for key, entry in entries.items():
            if not isinstance(entry, dict) or not matches(key, entry):
                continue
            if _installed(manager, entry):
                continue
            size = entry.get("size") or sizes.get(entry.get("url", ""))
            if size is None and entry.get("url"):
                unknown.append(entry["url"])
            row = {
                "key": key,
                "label": label(entry),
                "filename": entry.get("filename"),
                "bytes": size,
                "vram_bytes": vram_estimate(size, working_gb),
            }
            if tool == "controlnet":
                # Which model family it controls and the recipe it serves; the older
                # entries without tags are SDXL control-LoRAs and the SDXL union.
                row["families"] = entry.get("families") or ["SDXL"]
                row["recipe"] = entry.get("recipe") or ("union" if "union" in key else "ordinary")
            rows.append(row)
        result[tool] = sorted(rows, key=lambda row: (row["bytes"] is None, row["bytes"] or 0))
    if unknown and fetch:  # Offline: sizes stay unknown until online.
        _fill_sizes(sorted(set(unknown)), cache_dir)
    return result


def _fill_sizes(urls, cache_dir):
    """Look up missing sizes in the background (HEAD); the next listing shows them."""
    key = str(cache_dir)
    with _SIZES_LOCK:
        if key in _FETCHING:
            return
        _FETCHING.add(key)

    def run():
        try:
            import requests

            found = {}
            for url in urls:
                try:
                    reply = requests.head(url, allow_redirects=True, timeout=15)
                    size = reply.headers.get("x-linked-size") or reply.headers.get("content-length")
                    if reply.ok and size and int(size) > 0:
                        found[url] = int(size)
                except (requests.RequestException, ValueError):
                    continue
            if found:
                with _SIZES_LOCK:
                    current = known_sizes(cache_dir) | found
                    path = _sizes_file(cache_dir)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(current, indent=1), encoding="utf-8")
        finally:
            with _SIZES_LOCK:
                _FETCHING.discard(key)

    threading.Thread(target=run, name="rf-tool-sizes", daemon=True).start()
