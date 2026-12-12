"""Move a large text encoder off the GPU once its conditioning is computed.

Large LLM encoders (for example Ideogram's 9.9 GiB Qwen3-VL 8B) otherwise stay
resident while the diffusion model samples. On Windows the GPU driver pages the
overflow into shared system memory instead of reporting out-of-memory, which
makes large canvases very slow. The weights move to system RAM; the next
request's encoding loads them back to the GPU automatically.
"""

KEY = "image_text_encoder_residency"
CHOICES = ("Auto", "Keep on GPU", "Offload after encoding")
AUTO_THRESHOLD = 8 * 2**30


def setting():
    from ruinedfooocus.app import state

    value = state.settings.default_settings.get(KEY, "Auto")
    return value if value in CHOICES else "Auto"


def should_offload(size_bytes, choice):
    if choice == "Keep on GPU":
        return False
    if choice == "Offload after encoding":
        return True
    return size_bytes >= AUTO_THRESHOLD


def release_after_encoding(clip, choice=None):
    """Return the offloaded encoder size in bytes, or 0 when it stays resident."""
    patcher = getattr(clip, "patcher", None)
    if patcher is None:
        return 0
    size = int(patcher.model_size())
    if not should_offload(size, setting() if choice is None else choice):
        return 0
    import comfy.model_management as memory

    # Clones share the base weights, so this also releases the magic prompt LoRA clone.
    memory.unload_model_and_clones(patcher)
    memory.soft_empty_cache()
    return size
