"""Several LoRAs in one sampling pass, each acting only on its own part of the picture.

A LoRA adds a small term to a layer's output. For layers that work on picture tokens the
term is multiplied by a mask over the picture, so two character LoRAs no longer mix hair,
eyes and clothes, while every token still sees the whole picture: the people can touch.
Reading the prompt (cross attention) runs once per LoRA and is blended with the same masks.
Built on ComfyUI's weight adapters in bypass mode (comfy/weight_adapter/bypass.py).
"""

import json
import math
from contextlib import contextmanager

CROSS_ATTENTION = ("cross_attn", "attn2")
# The part of the picture being drawn: (left, right) of its width.
_view = None


@contextmanager
def view(left, right):
    """Draw a crop (a tile, a face): the masks follow it."""
    global _view
    before, _view = _view, (left, right)
    try:
        yield
    finally:
        _view = before


class _State:
    """What the wrapped layers share: the masks, and which LoRA reads the prompt now."""

    ALL, NONE = -1, -2

    def __init__(self, places):
        self.places = places  # [(left, right, blur)] as shares of the width
        self.size: tuple[int, ...] | None = None  # height and width of the latent being drawn
        self.reading = self.ALL
        self.cache = {}
        self.contexts = []  # each part's own text, for models without a sense of sides

    def grid(self, tokens):
        """(text tokens, rows, columns) of a layer's row of tokens."""
        if self.size:
            height, width = self.size
            for patch in (1, 2, 4, 8, 16):
                rows, columns = -(-height // patch), -(-width // patch)
                if rows * columns == tokens:
                    return 0, rows, columns
            # Text and picture in one row, the text first (Krea, Flux, Qwen Image).
            rows, columns = -(-height // 2), -(-width // 2)
            if tokens > rows * columns:
                return tokens - rows * columns, rows, columns
        return tokens, 0, 0  # Only text.

    def masks(self, columns, like):
        import torch

        start, end = _view or (0, 1)
        key = (columns, start, end, like.device, like.dtype)
        if key not in self.cache:
            centre = (torch.arange(columns, device=like.device) + 0.5) / columns
            centre = start + centre * (end - start)
            rows = []
            for left, right, blur in self.places:
                row = torch.ones_like(centre)
                if left > 0:
                    row = row * ((centre - left) / blur + 0.5).clamp(0, 1)
                if right < 1:
                    row = row * ((right - centre) / blur + 0.5).clamp(0, 1)
                rows.append(row)
            self.cache[key] = torch.stack(rows).to(like.dtype)
        return self.cache[key]

    def own_context(self, index, kwargs):
        """This part's text in place of the shared prompt; the negative prompt stays."""
        import torch

        context = kwargs.get("context")
        kinds = (kwargs.get("transformer_options") or {}).get("cond_or_uncond")
        if not self.contexts or context is None or not kinds or context.shape[0] % len(kinds):
            return {}
        own = self.contexts[index].to(context)
        length = math.lcm(own.shape[1], context.shape[1])
        own = own.repeat(1, length // own.shape[1], 1)
        shared = context.repeat(1, length // context.shape[1], 1)
        rows = context.shape[0] // len(kinds)
        parts = [
            own.expand(rows, -1, -1) if kind == 0 else shared[i * rows : (i + 1) * rows]
            for i, kind in enumerate(kinds)
        ]
        return {"context": torch.cat(parts)}

    def mask(self, index, x):
        """The LoRA's mask in the shape of a layer's tokens. Text has no place: every LoRA
        gets a share of it."""
        import torch

        if x.ndim == 5:  # batch, frames, rows, columns, channels
            return self.masks(x.shape[3], x)[index].view(1, 1, 1, -1, 1)
        if x.ndim == 4:  # batch, channels, rows, columns
            return self.masks(x.shape[3], x)[index].view(1, 1, 1, -1)
        text, rows, columns = self.grid(x.shape[1])
        share = x.new_full((text,), 1 / len(self.places))
        if not rows:
            return share.view(1, -1, 1)
        picture = self.masks(columns, x)[index].repeat(rows)
        return torch.cat([share, picture]).view(1, -1, 1)


class _Layer:
    """A layer with the LoRA terms of all placed LoRAs."""

    def __init__(self, module, state, spatial):
        self.module, self.state, self.spatial = module, state, spatial
        self.hooks = []  # [(LoRA index, BypassForwardHook, (start, length) of the output)]

    def inject(self):
        import comfy.model_management as management

        weight = getattr(self.module, "weight", None)
        dtype = getattr(weight, "dtype", None)
        for _, hook, _part in self.hooks:
            hook._move_adapter_weights_to_device(
                management.get_torch_device(), dtype if dtype and dtype.is_floating_point else None
            )
        self.original = self.module.forward
        self.forced = getattr(self.module, "comfy_force_forward", False)
        self.module.comfy_force_forward = True
        self.module.forward = self.forward

    def eject(self):
        self.module.forward = self.original
        self.module.comfy_force_forward = self.forced

    def forward(self, x, *args, **kwargs):
        import torch

        out = self.original(x, *args, **kwargs)
        state = self.state
        if state.reading == state.NONE:
            return out
        for index, hook, part in self.hooks:
            if state.reading not in (state.ALL, index):
                continue
            term = hook.adapter.h(x, out).to(out.dtype)
            if part:  # One of several projections kept in one layer (q, k and v).
                whole = torch.zeros_like(out)
                whole[..., part[0] : part[0] + part[1]] = term
                term = whole
            if state.reading == state.ALL:
                spatial = self.spatial and out.ndim > 2
                term = term * (state.mask(index, out) if spatial else 1 / len(state.places))
            out = out + term
        return out


class _Reader:
    """Cross attention, run once per LoRA; its layers use only that LoRA meanwhile."""

    def __init__(self, module, state):
        self.module, self.state = module, state

    def inject(self):
        self.original = self.module.forward
        self.module.forward = self.forward

    def eject(self):
        self.module.forward = self.original

    def forward(self, x, *args, **kwargs):
        state = self.state
        try:
            state.reading = state.NONE
            out = self.original(x, *args, **kwargs)
            result = out
            for index in range(len(state.places)):
                state.reading = index
                own = self.original(x, *args, **{**kwargs, **state.own_context(index, kwargs)})
                result = result + (own - out) * state.mask(index, out)
            return result
        finally:
            state.reading = state.ALL


class RFPlacedLoras:
    CATEGORY = "RuinedFooocus/loaders"
    RETURN_TYPES = ("MODEL", "CLIP")
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                # [{"name", "strength", "left", "right", "blur"}], places as shares of the
                # width; "text" is what an SDXL side reads; "blocks": [28, 40] moves a LoRA for a model with fewer blocks.
                "loras": ("STRING", {"default": "[]"}),
            }
        }

    def load(self, model, clip, loras):
        import comfy.lora
        import comfy.lora_convert
        import comfy.utils
        import folder_paths
        from comfy.patcher_extension import PatcherInjection, WrappersMP
        from comfy.weight_adapter import WeightAdapterBase
        from comfy.weight_adapter.bypass import BypassForwardHook

        placed = json.loads(loras)
        model, clip = model.clone(), clip.clone()
        state = _State([(p["left"], p["right"], p["blur"]) for p in placed])
        modules = dict(model.model.named_modules())
        layers = {}
        for index, place in enumerate(placed):
            path = folder_paths.get_full_path_or_raise("loras", place["name"])
            weights = comfy.utils.load_torch_file(path, safe_load=True)
            if blocks := place.get("blocks"):
                from ruinedfooocus.features.image_editing.lora_blocks import block_map, remap

                weights = remap(weights, block_map(*blocks))
            weights = comfy.lora_convert.convert_lora(weights)
            keys = comfy.lora.model_lora_keys_unet(model.model, {})
            own = comfy.lora.load_lora(weights, keys, log_missing=False)
            for key, adapter in own.items():
                part = None
                if isinstance(key, tuple):  # (weight, (dimension, start, length))
                    key, (dimension, *part) = key[:2]
                    if dimension != 0:
                        continue
                name = key.removesuffix(".weight")
                if name not in modules or not isinstance(adapter, WeightAdapterBase):
                    continue
                if name not in layers:
                    spatial = "adaln" not in name and "embedder" not in name and "emb_" not in name
                    layers[name] = _Layer(modules[name], state, spatial)
                hook = BypassForwardHook(modules[name], adapter, float(place["strength"]))
                layers[name].hooks.append((index, hook, part))
            text = comfy.lora.load_lora(
                weights,
                comfy.lora.model_lora_keys_clip(clip.cond_stage_model, {}),
                log_missing=False,
            )
            if text:
                clip.add_patches(text, float(place["strength"]))
        readers = [
            _Reader(module, state)
            for name, module in modules.items()
            if name.rsplit(".", 1)[-1] in CROSS_ATTENTION
        ]
        if any(name.endswith("attn2") for name in modules) and all(p.get("text") for p in placed):
            # SDXL does not understand "on the left": each side reads its own character.
            state.contexts = [
                clip.encode_from_tokens_scheduled(clip.tokenize(p["text"]))[0][0] for p in placed
            ]
        wrapped = [*layers.values(), *readers]
        if not layers:
            raise ValueError("These LoRAs have no weights for this model.")

        def inject(_):
            for item in wrapped:
                item.inject()

        def eject(_):
            for item in reversed(wrapped):
                item.eject()

        def sized(executor, x, *args, **kwargs):
            state.size = tuple(x.shape[-2:])
            return executor(x, *args, **kwargs)

        model.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "rf_placed_loras", sized)
        model.set_injections("rf_placed_loras", [PatcherInjection(inject=inject, eject=eject)])
        return (model, clip)
