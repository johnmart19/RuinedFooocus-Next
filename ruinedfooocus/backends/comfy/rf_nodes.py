"""RF features with no ComfyUI node, registered as nodes so templates can use them.

Each node keeps ComfyUI's own conventions (BHWC images in [0, 1], interruption
through ``comfy.model_management``), so a template graph treats it like any
built-in node. Registration happens once, after ComfyUI's built-in nodes.
"""

from contextlib import contextmanager
from pathlib import Path
import sys

from ruinedfooocus.backends.comfy import mesh_nodes, placed_loras, song_nodes, song_plan, yue2_music

# The end of the files RFSaveImage writes: plain NumPy arrays.
PIXELS = "pixels.npy"


class RFVOIDTiledVAE:
    """Give only VOID's two internal encode calls a tiled view of the shared VAE."""

    CATEGORY = "RuinedFooocus/video"
    RETURN_TYPES = ("VAE",)
    FUNCTION = "wrap"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae": ("VAE",)}}

    def wrap(self, vae):
        from types import SimpleNamespace

        from nodes import VAEEncodeTiled

        def encode(pixels):
            latent = VAEEncodeTiled().encode(vae, pixels, 320, 64, 16, 4)[0]
            return latent["samples"]

        return (SimpleNamespace(encode=encode),)


# A decode may use this much more than ComfyUI's estimate before it pages into system RAM.
DECODE_MARGIN = 1.25


def decode_piece(estimate, shape, free, compression):
    """The largest piece of a video latent whose decoding fits in ``free`` bytes: "whole",
    the tile size in pixels (every frame at once), or None for the small tiles that fit
    everywhere. Each larger piece repeats less overlap: a 2-second 1280x704 Wan 2.2 clip
    needs about half the time whole."""
    if free is None:
        return None
    if estimate(shape) * DECODE_MARGIN <= free:
        return "whole"
    for size in (1024, 768):
        side = size // compression
        tile = (*shape[:-2], min(shape[-2], side), min(shape[-1], side))
        if tile != tuple(shape) and estimate(tile) * DECODE_MARGIN <= free:
            return size
    return None


class Cancellable:
    """Lets Cancel end a decode: ComfyUI looks for it between steps only, and a video went on
    decoding for two minutes with its memory held. Every few layers this waits for the card
    (the processor is far ahead of it) and stops when the job was cancelled."""

    EVERY = 24

    def __init__(self, model, check, wait):
        self.model, self.check, self.wait = model, check, wait
        self.hooks, self.calls = [], 0

    def _before(self, *_):
        self.calls += 1
        if self.calls % self.EVERY == 0:
            self.wait()
            self.check()

    def __enter__(self):
        import torch

        for layer in self.model.modules():
            if isinstance(layer, torch.nn.Conv3d | torch.nn.Conv2d):
                self.hooks.append(layer.register_forward_pre_hook(self._before))
        return self

    def __exit__(self, *_):
        for hook in self.hooks:
            hook.remove()


class RFVideoDecode:
    """Decode a video in the largest pieces the free GPU memory allows right now."""

    CATEGORY = "RuinedFooocus/video"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"

    @classmethod
    def INPUT_TYPES(cls):
        from nodes import VAEDecodeTiled

        return VAEDecodeTiled.INPUT_TYPES()

    def decode(self, samples, vae, **tiles):
        import comfy.model_management as management
        import torch

        def wait():
            if getattr(vae.device, "type", "") == "cuda":
                torch.cuda.synchronize(vae.device)

        check = management.throw_exception_if_processing_interrupted
        with Cancellable(vae.first_stage_model, check, wait):
            return self._decode(samples, vae, **tiles)

    def _decode(self, samples, vae, **tiles):
        from nodes import VAEDecode, VAEDecodeTiled

        latent = samples["samples"]
        piece = None
        if latent.ndim == 5 and not latent.is_nested:
            piece = decode_piece(
                lambda shape: vae.memory_used_decode(shape, vae.vae_dtype),
                tuple(latent.shape),
                self._free(vae, latent),
                vae.spacial_compression_decode(),
            )
        if piece == "whole":
            return VAEDecode().decode(vae, samples)
        if piece:
            tiles = {**tiles, "tile_size": piece, "temporal_size": 4096}
        return VAEDecodeTiled().decode(vae, samples, **tiles)

    @staticmethod
    def _free(vae, latent):
        """Free GPU memory once the VAE and the finished frames have their place, or None
        when it can't be measured (or the VAE runs on the CPU)."""
        from ruinedfooocus.app import resource_monitor

        if vae.device.type == "cpu":
            return None
        free = (resource_monitor.sample().get("vram") or {}).get("free")
        if free is None:
            return None
        scale = vae.spacial_compression_decode()
        frames = latent.shape[2] * (vae.temporal_compression_decode() or 1)
        # RGB at two bytes a value.
        pixels = latent.shape[0] * frames * latent.shape[-2] * latent.shape[-1] * scale**2 * 6
        return free - vae.patcher.model_size() - pixels


def bound_video_vae(prompt):
    """Windows ROCm can page into shared RAM before ComfyUI sees an OOM."""
    from ruinedfooocus.backends.comfy.workflow_templates import reachable_nodes

    kinds = {n["class_type"] for n in prompt.values()}
    seed_video = {"SeedVR2Conditioning", "LoadVideo"} <= kinds
    if not seed_video and "VOIDInpaintConditioning" not in kinds:
        return
    for key, node in list(prompt.items()):
        inputs = node["inputs"]
        if seed_video and node["class_type"] == "VAEDecodeTiled":
            # SeedVR2 keeps its own temporal cache. Bound the spatial workspace.
            size = inputs.get("tile_size")
            if isinstance(size, int) and size > 192:
                branch = {prompt[k]["class_type"] for k in reachable_nodes(prompt, [key])}
                if {"SeedVR2Conditioning", "LoadVideo"} <= branch:
                    inputs["tile_size"] = 192
        if node["class_type"] != "VOIDInpaintConditioning":
            continue
        link = inputs.get("vae")
        if not isinstance(link, list) or len(link) != 2:
            continue
        if prompt.get(link[0], {}).get("class_type") == "RFVOIDTiledVAE":
            continue
        wrapper = f"{key}:void_vae"
        while wrapper in prompt:
            wrapper += "_"
        prompt[wrapper] = {"class_type": "RFVOIDTiledVAE", "inputs": {"vae": link}}
        inputs["vae"] = [wrapper, 0]


def tile_starts(length, tile, overlap):
    """Where tiles of ``tile`` start so they cover ``length``, evenly, each overlapping
    the next by at least ``overlap``."""
    if length <= tile:
        return [0]
    count = -(-(length - overlap) // (tile - overlap))
    return [round(i * (length - tile) / (count - 1)) for i in range(count)]


def _ramp(size, first, last, overlap):
    """Blending weights along one side: fading in and out over the overlap, not at the
    picture's own edges."""
    import torch

    weight = torch.ones(size)
    fade = torch.linspace(0, 1, overlap + 2)[1:-1]
    if not first:
        weight[:overlap] = fade
    if not last:
        weight[-overlap:] = torch.minimum(weight[-overlap:], fade.flip(0))
    return weight


def _tile_of(value, height, width, top, left, high, wide):
    """The part of one ControlNet output that belongs to a tile of a ``height`` x ``width``
    latent. UNets take it at 1/1 to 1/8 of the size, transformers as a row of tokens of two
    latent pixels each. One that is made otherwise stays whole."""
    import torch

    def part(size, start, length, factor):
        count, whole = -(-length // factor), -(-size // factor)
        first = min(round(start / factor), whole - count)
        return slice(first, first + count)

    if not torch.is_tensor(value) or value.ndim < 3:
        return value
    if value.ndim == 3:
        rows, columns = -(-height // 2), -(-width // 2)
        if value.shape[1] != rows * columns:
            return value
        area = part(height, top, high, 2), part(width, left, wide, 2)
        return value.unflatten(1, (rows, columns))[:, area[0], area[1]].flatten(1, 2)
    rows, columns = value.shape[-2:]
    factor = max(1, round(height / rows))
    if (rows, columns) != (-(-height // factor), -(-width // factor)):
        return value
    return value[..., part(height, top, high, factor), part(width, left, wide, factor)]


def _tile_control(control, *area):
    """A ControlNet's outputs for one tile, in lists of their own: the model empties them."""
    return {
        name: [_tile_of(value, *area) for value in values] if isinstance(values, list) else values
        for name, values in control.items()
    }


@contextmanager
def guides_cut(options, box, aspect):
    """While a part of the picture is drawn, Anima's control and inpaint patches look at that
    part of their guide only. They fit the whole guide to whatever is drawn: each tile or face
    got a miniature of all of it. ``box``: (left, top, right, bottom) as shares of the picture;
    ``aspect``: its width by its height."""
    kind = getattr(sys.modules.get("comfy.ldm.anima.lllite"), "AnimaLLLitePatch", None)
    patches = [
        patch
        for group in (options.get("patches") or {}).values()
        for patch in group
        if kind is not None and isinstance(patch, kind)
    ]
    whole = [(patch, patch.image, patch.mask) for patch in patches]

    def cut(guide):  # (batch, height, width[, channels]), fitted centered as the patch does.
        if guide is None:
            return None
        height, width = guide.shape[1:3]
        shown_wide, shown_high = min(width, height * aspect), min(height, width / aspect)
        x, y = (width - shown_wide) / 2, (height - shown_high) / 2
        left, right = (round(x + share * shown_wide) for share in (box[0], box[2]))
        top, bottom = (round(y + share * shown_high) for share in (box[1], box[3]))
        return guide[:, top : max(bottom, top + 1), left : max(right, left + 1)]

    try:
        for patch, image, mask in whole:
            patch.image, patch.mask = cut(image), cut(mask)
        yield
    finally:
        for patch, image, mask in whole:
            patch.image, patch.mask = image, mask


class RFTiledModel:
    """Sample a picture larger than the model can draw in one go in overlapping tiles.

    Models break beyond about 3 megapixels: squares on flat areas, wobbly lines. Each step
    is computed tile by tile at a size the model knows and blended, so there are no seams.
    Meant for refining an enlarged picture; from pure noise every tile would draw its own.
    """

    CATEGORY = "RuinedFooocus/model"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "tile": ("INT", {"default": 1152, "min": 512, "max": 4096, "step": 64}),
                "overlap": ("INT", {"default": 192, "min": 64, "max": 1024, "step": 64}),
                "whole_up_to": ("FLOAT", {"default": 3.3, "min": 0.5, "max": 64.0}),
            }
        }

    def patch(self, model, tile, overlap, whole_up_to):
        import torch

        ratio = getattr(model.model.latent_format, "spacial_downscale_ratio", 8) or 8
        size, over = max(tile // ratio, 8) // 2 * 2, max(overlap // ratio, 2) // 2 * 2
        limit = whole_up_to * 1024 * 1024 / ratio**2
        patched = model.clone()
        previous = model.model_options.get("model_function_wrapper")

        def run(apply_model, args):
            if previous is not None:
                return previous(apply_model, args)
            return apply_model(args["input"], args["timestep"], **args["c"])

        def tiled(apply_model, args):
            latent = args["input"]
            height, width = latent.shape[-2:]
            if height * width <= limit:
                return run(apply_model, args)
            result = torch.zeros_like(latent)
            total = torch.zeros((height, width), device=latent.device, dtype=latent.dtype)
            tops, lefts = tile_starts(height, size, over), tile_starts(width, size, over)
            control = args["c"].get("control")
            # Patches are two latent pixels wide, a ControlNet's smallest output eight: tiles
            # start on whole ones.
            step = 8 if control else 2
            for top in tops:
                top = top // step * step if top != tops[-1] else top
                for left in lefts:
                    left = left // step * step if left != lefts[-1] else left
                    area = (..., slice(top, top + size), slice(left, left + size))
                    # Anything as large as the picture (a control image, a mask) goes along.
                    conditions = {
                        key: value[area]
                        if torch.is_tensor(value) and value.shape[-2:] == (height, width)
                        else value
                        for key, value in args["c"].items()
                    }
                    bottom, right = min(top + size, height), min(left + size, width)
                    if control:
                        conditions["control"] = _tile_control(
                            control, height, width, top, left, bottom - top, right - left
                        )
                    box = left / width, top / height, right / width, bottom / height
                    options = args["c"].get("transformer_options") or {}
                    with (
                        placed_loras.view(left / width, right / width),
                        guides_cut(options, box, width / height),
                    ):
                        piece = run(apply_model, {**args, "input": latent[area], "c": conditions})
                    high, wide = piece.shape[-2:]
                    weight = _ramp(high, top == 0, top + high >= height, min(over, high // 2))
                    weight = weight[:, None] * _ramp(
                        wide, left == 0, left + wide >= width, min(over, wide // 2)
                    )
                    weight = weight.to(piece)
                    result[area] += piece * weight
                    total[area] += weight
            return result / total

        patched.set_model_unet_function_wrapper(tiled)
        return (patched,)


def face_region(box, width, height, grow=1.7):
    """A square around a face with some hair and neck, inside the picture:
    (left, top, right, bottom)."""
    side = min(max(box[2] - box[0], box[3] - box[1]) * grow, width, height)
    side = max(int(side) // 8 * 8, 8)
    left = min(max(round((box[0] + box[2] - side) / 2), 0), width - side)
    top = min(max(round((box[1] + box[3] - side) / 2), 0), height - side)
    return left, top, left + side, top + side


class RFFaceDetail:
    """Draw every face again at a size the model draws well, and blend it back in.

    A face that fills a small part of a picture gets few pixels of the model's attention:
    eyes come out soft or uneven. Alone at a megapixel or more it gets all of it.
    """

    CATEGORY = "RuinedFooocus/image"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "refine"
    MOST = 8  # faces per picture, largest first
    LARGE = 896  # a face with its hair this wide has the detail the model can give

    @classmethod
    def INPUT_TYPES(cls):
        import comfy.samplers

        return {
            "required": {
                "image": ("IMAGE",),
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "vae": ("VAE",),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**64 - 1}),
                "cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 100.0}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS,),
                "denoise": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0}),
            }
        }

    def refine(self, image, model, positive, negative, vae, seed, cfg, **sampling):
        from PIL import Image
        from ruinedfooocus.features.image_processing.face_finder import find_faces

        # All of these steps go into the light redraw. A model without CFG is a few-step one.
        steps = 4 if cfg <= 1 else 10
        image = image.clone()
        for index in range(image.shape[0]):
            pixels = (image[index, ..., :3].cpu().numpy() * 255).round().astype("uint8")
            faces = find_faces(Image.fromarray(pixels))[: self.MOST]
            print(f"Refine faces: {len(faces)} found.", flush=True)
            for number, box in enumerate(faces):
                region = face_region(box, image.shape[2], image.shape[1])
                left, top, right, bottom = region
                if right - left > self.LARGE:
                    continue  # Drawn with enough pixels already; again would only change it.
                part = image[index : index + 1, top:bottom, left:right, :3]
                height, width = image.shape[1:3]
                box = left / width, top / height, right / width, bottom / height
                options = model.model_options.get("transformer_options") or {}
                with (
                    placed_loras.view(left / width, right / width),
                    guides_cut(options, box, width / height),
                ):
                    drawn = self.draw(
                        part, model, positive, negative, vae, seed + number, steps, cfg, **sampling
                    )
                image[index : index + 1, top:bottom, left:right, :3] = drawn.to(part)
        return (image,)

    @staticmethod
    def draw(part, model, positive, negative, vae, seed, steps, cfg, **sampling):
        import comfy.utils
        import nodes

        side = part.shape[1]
        work = min(max(side, 1024), 1792) // 64 * 64

        def resize(pixels, size):
            pixels = pixels.movedim(-1, 1)
            return comfy.utils.common_upscale(pixels, size, size, "lanczos", "disabled").movedim(
                1, -1
            )

        latent = nodes.VAEEncode().encode(vae, resize(part, work))[0]
        latent = nodes.common_ksampler(
            model,
            seed,
            steps,
            cfg,
            sampling["sampler_name"],
            sampling["scheduler"],
            positive,
            negative,
            latent,
            denoise=sampling["denoise"],
        )[0]
        drawn = resize(nodes.VAEDecode().decode(vae, latent)[0][..., :3], side).to(part)
        # The same colors as around it, and no visible edge.
        drawn = drawn + part.mean((1, 2), keepdim=True) - drawn.mean((1, 2), keepdim=True)
        fade = _ramp(side, False, False, max(side // 6, 1)).to(part)
        weight = (fade[:, None] * fade)[None, ..., None]
        return (part * (1 - weight) + drawn * weight).clamp(0, 1)


class RFBlockMappedLora:
    """ComfyUI's LoRA loader for a LoRA trained on a model with fewer blocks (an
    Anima 28-block LoRA on the 40/52-block models): block indices are moved first."""

    CATEGORY = "RuinedFooocus/loaders"
    RETURN_TYPES = ("MODEL", "CLIP")
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths

        return {
            "required": {
                "model": ("MODEL",),
                "lora_name": (folder_paths.get_filename_list("loras"),),
                "strength_model": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0}),
                "strength_clip": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0}),
                "source_blocks": ("INT", {"default": 28, "min": 1, "max": 512}),
                "target_blocks": ("INT", {"default": 40, "min": 1, "max": 512}),
            },
            "optional": {"clip": ("CLIP",)},
        }

    def load(
        self,
        model,
        lora_name,
        strength_model,
        strength_clip,
        source_blocks,
        target_blocks,
        clip=None,
    ):
        import comfy.sd
        import comfy.utils
        import folder_paths
        from ruinedfooocus.features.image_editing.lora_blocks import block_map, remap

        mapping = block_map(source_blocks, target_blocks)
        if mapping is None:
            raise ValueError(f"No block map from {source_blocks} to {target_blocks} blocks")
        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        lora, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
        model, clip = comfy.sd.load_lora_for_models(
            model, clip, remap(lora, mapping), strength_model, strength_clip, lora_metadata=metadata
        )
        return (model, clip)


class _MappedPatch:
    """A block patch asked for by the model's block number, answering with its own."""

    def __init__(self, patch, blocks):
        self.patch, self.blocks = patch, blocks

    def _options(self, options):
        block = self.blocks.get(options["block_index"])
        return None if block is None else {**options, "block_index": block}

    def __call__(self, *args, extra_options=None, **values):
        if extra_options is None:  # The MLP patch gets one dictionary.
            (state,) = args
            options = self._options(state["transformer_options"])
            if options is None:
                return state
            changed = self.patch({**state, "transformer_options": options})
            return {**changed, "transformer_options": state["transformer_options"]}
        options = self._options(extra_options)
        if options is None:
            names = ("q", "k", "v")
            return {
                **dict(zip(names, args, strict=False)),
                "pe": values.get("pe"),
                "attn_mask": values.get("attn_mask"),
            }
        return self.patch(*args, extra_options=options, **values)


class RFBlockMappedPatch:
    """ComfyUI's Anima control patch on a model with more blocks than it was made for."""

    CATEGORY = "RuinedFooocus/loaders"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply_patch"

    @classmethod
    def INPUT_TYPES(cls):
        from comfy_extras.nodes_model_patch import AnimaLLLiteApply

        inputs = AnimaLLLiteApply.INPUT_TYPES()
        count = ("INT", {"default": 28, "min": 1, "max": 512})
        return {
            **inputs,
            "required": {**inputs["required"], "source_blocks": count, "target_blocks": count},
        }

    def apply_patch(self, source_blocks, target_blocks, **inputs):
        from comfy_extras.nodes_model_patch import AnimaLLLiteApply

        from ruinedfooocus.features.image_editing.lora_blocks import block_map

        blocks = {new: old for old, new in block_map(source_blocks, target_blocks).items()}
        (model,) = AnimaLLLiteApply().apply_patch(**inputs)
        patches = model.model_options["transformer_options"]["patches"]
        for name in ("attn1_patch", "attn2_patch", "mlp_patch"):
            patches[name] = [*patches[name][:-1], _MappedPatch(patches[name][-1], blocks)]
        return (model,)


def _blurred(x, sigma):
    """A Gaussian blur of a (batch, channels, height, width) picture."""
    import torch
    import torch.nn.functional as functional

    reach = int(3 * sigma + 0.5)
    line = torch.arange(-reach, reach + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-(line**2) / (2 * sigma * sigma))
    kernel, count = kernel / kernel.sum(), x.shape[1]
    x = functional.pad(x, (reach, reach, reach, reach), mode="replicate")
    x = functional.conv2d(x, kernel.view(1, 1, 1, -1).expand(count, 1, 1, -1), groups=count)
    return functional.conv2d(x, kernel.view(1, 1, -1, 1).expand(count, 1, -1, 1), groups=count)


def _edges(x):
    """How much each pixel differs from its right and lower neighbour."""
    import torch
    import torch.nn.functional as functional

    gray = x.mean(1, keepdim=True)
    across = functional.pad((gray[..., :, 1:] - gray[..., :, :-1]).abs(), (0, 1))
    down = functional.pad((gray[..., 1:, :] - gray[..., :-1, :]).abs(), (0, 0, 0, 1))
    return torch.cat([across, down], 1)


def _on_the_card(work, *pictures, **options):
    """``work`` on the graphics card, 15 s faster than on the processor, or there if it fails."""
    try:
        import comfy.model_management

        device = comfy.model_management.get_torch_device()
        return work(*(picture.to(device) for picture in pictures), **options).to(pictures[0])
    except (ImportError, RuntimeError):
        return work(*pictures, **options)


# Largest difference of a patch of about 13 pixels that is still the same content: small
# text drawn a little elsewhere reaches 0.24, "22" changed to "24" starts at 0.33.
SAME_CONTENT = 0.28


def _moved(picture, shift):
    """``picture`` with each pixel taken from ``shift`` (across, down) pixels away."""
    import torch
    import torch.nn.functional as functional

    height, width = picture.shape[2:]
    down = torch.arange(height, device=picture.device, dtype=picture.dtype)[:, None]
    across = torch.arange(width, device=picture.device, dtype=picture.dtype)[None]
    grid = torch.stack(
        [
            (across + shift[:, 0]) * 2 / max(1, width - 1) - 1,
            (down + shift[:, 1]) * 2 / max(1, height - 1) - 1,
        ],
        -1,
    )
    return functional.grid_sample(
        picture, grid, mode="bicubic", padding_mode="border", align_corners=True
    ).clamp(0, 1)


def _as_light(change):
    """A change of light: brighter or darker, with at most a slight tint. More is a new colour."""
    brighter = change.mean(1, keepdim=True)
    return brighter + (change - brighter).clamp(-0.06, 0.06)


def _match(old, new, reach, patch, scale):
    """(shift, difference): where in ``new`` each patch of ``old`` is found, up to ``reach``
    pixels away, as one movement of the whole picture, and how much the patch differs there."""
    import torch
    import torch.nn.functional as functional

    height, width = old.shape[2:]
    lit = old + _as_light(_blurred(new - old, 40 * scale))
    around = functional.pad(new, (reach,) * 4, mode="replicate")
    least = torch.full_like(old[:, :1], 9.0)
    cheapest, shift = least.clone(), torch.zeros_like(old[:, :2])
    for down in range(-reach, reach + 1):
        for across in range(-reach, reach + 1):
            top, left = down + reach, across + reach
            apart = around[..., top : top + height, left : left + width] - lit
            tint = (apart - apart.mean(1, keepdim=True)).abs()
            # A new colour counts double: thin lines fill little of a patch.
            apart = torch.maximum(apart.abs(), 2 * tint).amax(1, keepdim=True)
            apart = functional.avg_pool2d(apart, 2 * patch + 1, 1, patch)
            cost = apart + 0.001 * (down * down + across * across) ** 0.5
            better = cost < cheapest
            cheapest = torch.where(better, cost, cheapest)
            least = torch.minimum(least, apart)
            place = torch.tensor([across, down], device=old.device, dtype=old.dtype)
            shift = torch.where(better, place.view(1, 2, 1, 1), shift)
    lines = _blurred(_edges(old).square().sum(1, keepdim=True), patch)
    sure = lines * torch.exp(-least / 0.04) + 1e-7
    return _one_movement(shift, sure), least


def _one_movement(shift, sure):
    """The gentle stretch of the whole picture that explains most of the patches' shifts: single
    patches are often mistaken, and following them bends letters."""
    import torch

    height, width = shift.shape[2:]
    down = torch.linspace(-1, 1, height, device=shift.device, dtype=shift.dtype)[:, None]
    across = torch.linspace(-1, 1, width, device=shift.device, dtype=shift.dtype)[None]
    down, across = down.expand(height, width), across.expand(height, width)
    terms = torch.stack(
        [torch.ones_like(down), across, down, across * down, across**2, down**2], -1
    ).view(-1, 6)
    seen, weight = shift[0].reshape(2, -1).T, sure.reshape(-1)
    weight = weight / weight.mean()
    trust = torch.ones_like(weight)
    small = 1e-3 * weight.sum() * torch.eye(6, device=shift.device, dtype=shift.dtype)
    small[0, 0] = 0
    for allowed in (8.0, 4.0, 2.0, 1.5, 1.0, 1.0, 1.0):
        weighted = terms * (weight * trust)[:, None]
        fit = torch.linalg.solve((weighted.T @ terms + small).cpu(), (weighted.T @ seen).cpu())
        moved = terms @ fit.to(terms)
        trust = 1 / (1 + ((seen - moved).square().sum(1) / allowed**2)) ** 2
    return moved.T.view(1, 2, height, width)


def _whole_areas(found, apart, scale, most=None):
    """Each new piece as a rectangle whose sides cross nothing that differs between the two
    pictures (``apart``, per pixel): a side that would cut through a letter moves outwards,
    by at most ``most`` pixels; None when that is not enough."""
    import torch
    from scipy import ndimage

    room, step, line = max(2, round(12 * scale)), max(1, round(4 * scale)), max(1, round(2 * scale))
    differs = apart[0, 0].cpu().numpy() > 0.12
    height, width = differs.shape
    boxes = [
        [down.start - room, down.stop + room, across.start - room, across.stop + room]
        for down, across in ndimage.find_objects(ndimage.label(found[0, 0].cpu().numpy() > 0.5)[0])
    ]
    areas = differs & False
    for top, bottom, left, right in boxes:
        moved, start = True, (top, bottom, left, right)
        while moved:
            if (
                most
                and max(start[0] - top, bottom - start[1], start[2] - left, right - start[3]) > most
            ):
                return None
            top, left = max(0, top), max(0, left)
            bottom, right = min(height, bottom), min(width, right)
            moved = False
            if top > 0 and differs[max(0, top - line) : top + line, left:right].any():
                top, moved = top - step, True
            if bottom < height and differs[bottom - line : bottom + line, left:right].any():
                bottom, moved = bottom + step, True
            if left > 0 and differs[top:bottom, max(0, left - line) : left + line].any():
                left, moved = left - step, True
            if right < width and differs[top:bottom, right - line : right + line].any():
                right, moved = right + step, True
        areas[top:bottom, left:right] = True
    return torch.from_numpy(areas).to(found)[None, None]


def _new_content(old, new, areas=False, join=True):
    """How an edit relates to the original, as one picture of four maps: where it shows
    something else (0 to 1), where it surely shows the same, and by how much of its width and
    height each place has moved.

    Edit models draw everything again up to 20 pixels off. A slow change of light over the
    picture does not count as new; a new colour or a new digit does. Measured on at most 1600
    pixels."""
    import torch
    import torch.nn.functional as functional

    size = new.shape[2:]
    smaller = min(1.0, 1600 / max(size))
    if smaller < 1:
        old, new = (
            functional.interpolate(x, scale_factor=smaller, mode="area") for x in (old, new)
        )
    height, width = new.shape[2:]
    scale = max(height, width) / 1600
    coarse = [functional.avg_pool2d(x, 4, 4, ceil_mode=True) for x in (old, new)]
    shift, _ = _match(*coarse, max(1, round(6 * scale)), 3, scale / 4)
    shift = 4 * functional.interpolate(shift, size=(height, width), mode="bilinear")
    patch = max(1, round(6 * scale))
    more, least = _match(old, _moved(new, shift), max(1, round(4 * scale)), patch, scale)
    shift = shift + more
    if shift.abs().max() < 0.7:
        shift = torch.zeros_like(shift)  # Moving by parts of a pixel only softens edges.
    grow = max(1, round(6 * scale))
    # Where a new text or shape was asked for, a weaker sign of it is enough.
    found, near = (least > (0.22 if areas else SAME_CONTENT)).to(new), (least > 0.13).to(new)
    # An object that took on a new colour is taken whole, thin lines included: its pixels
    # are followed from any part that was found.
    change = _moved(new, shift) - old
    tint = (change - change.mean(1, keepdim=True)).abs().amax(1, keepdim=True)
    near = torch.maximum(near, functional.max_pool2d((tint > 0.12).to(new), 5, 1, 2))
    for _ in range(max(size)):  # From a certain spot over the rest of that digit or shape.
        wider = functional.max_pool2d(found, 7, 1, 3) * near
        if torch.equal(wider, found):
            break
        found = wider
    # New pieces of one line belong together, or its words stand at two different distances.
    line = max(1, round(65 * scale))
    if join:
        joined = functional.max_pool2d(found, (1, 2 * line + 1), 1, (0, line))
        found = 1 - functional.max_pool2d(1 - joined, (1, 2 * line + 1), 1, (0, line))
    if areas:
        slow = _as_light(_blurred(change, 40 * scale))
        apart = _blurred((change - slow).abs().amax(1, keepdim=True), max(0.5, 1.5 * scale))
        found = _whole_areas(found, apart, scale)
    else:
        found = functional.max_pool2d(found, 2 * grow + 1, 1, grow)
    found = _blurred(found, max(0.5, 1.5 * scale))
    known = _blurred((least < 0.06).to(new), max(0.5, 1.5 * scale)) * (1 - found)
    maps = torch.cat([found, known, shift[:, :1] / width, shift[:, 1:] / height], 1)
    return functional.interpolate(maps, size=size, mode="bilinear") if smaller < 1 else maps


def _finished(painted, found, scale):
    """The painted area with every changed object it touches taken to its end, up to 80 pixels
    away: an X painted without its tips would otherwise keep them in the old colour."""
    import torch
    import numpy as np
    import torch.nn.functional as functional
    from scipy import ndimage

    reach = max(1, round(80 * scale))
    near = functional.interpolate(painted, scale_factor=0.25, mode="area")
    near = functional.max_pool2d(near, 2 * (reach // 4) + 1, 1, reach // 4)
    near = functional.interpolate(near, size=painted.shape[2:], mode="nearest")
    labels, _ = ndimage.label((found[0, 0] > 0.5).cpu().numpy())
    touched = set(labels[(painted[0, 0] > 0.5).cpu().numpy()].flat) - {0}
    # What goes on beyond the reach is no object but a change of light over the picture: cut
    # off there, it stood beside a camera as a gray patch.
    beyond = set(labels[(near[0, 0] == 0).cpu().numpy()].flat)
    rest = torch.from_numpy(np.isin(labels, list(touched - beyond))).to(painted)[None, None]
    return torch.maximum(painted, _blurred(rest, max(0.5, 1.5 * scale)))


def _to_a_clean_edge(area, old, drawn, scale):
    """``area`` widened to a rectangle when its edge cuts through something that differs: with
    only "22" of a date painted, the new date's C stood beside the old one."""
    import torch.nn.functional as functional

    change = drawn - old
    slow = _as_light(_blurred(change, 40 * scale))
    apart = _blurred((change - slow).abs().amax(1, keepdim=True), max(0.5, 1.5 * scale))
    inside = (area > 0.5).to(area)
    edge = functional.max_pool2d(inside, 5, 1, 2) - inside
    if ((apart > 0.12) & (edge > 0)).sum() < 6:
        return area
    wider = _whole_areas(inside, apart, scale, most=260 * scale)
    return area if wider is None else area.maximum(_blurred(wider, max(0.5, 1.5 * scale)))


class RFKeepDetail:
    """An instruction edit mixed into the original without doubled lines.

    Edit models draw everything again a few pixels off and in less detail: mixed plainly,
    small text shows twice. Where the content is still the same the original keeps its
    lines and takes only the change of light and colour; where it is new, the edit shows."""

    CATEGORY = "RuinedFooocus/image"
    RETURN_TYPES = ("IMAGE", "MASK")
    FUNCTION = "keep"

    @classmethod
    def INPUT_TYPES(cls):
        place = ("INT", {"default": 0, "min": 0, "max": 16384})
        return {
            "required": {
                "image": ("IMAGE",),
                "original": ("IMAGE",),
                "left": place,
                "top": place,
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
            "optional": {
                "areas": ("BOOLEAN", {"default": False}),
                "painted": ("MASK",),
            },
        }

    def keep(self, image, original, left, top, strength, areas=False, painted=None):
        import torch

        height, width = image.shape[1:3]
        original = original[:1, top : top + height, left : left + width, :3].to(image)
        old, new = original.movedim(-1, 1), image[..., :3].movedim(-1, 1)
        scale = max(height, width) / 1600
        whole = torch.ones_like(image[:1, ..., 0])
        maps = _on_the_card(_new_content, old, new, areas=areas, join=painted is None)
        found, known, across, down = maps.split(1, 1)
        placed = _moved(new, torch.cat([across * width, down * height], 1))  # Back in place.
        if painted is not None:  # Its edge must meet the same lines on both sides.
            better = (placed - old).abs().mean() < (new - old).abs().mean()
            area = _finished(painted.to(image).view(1, 1, height, width), found, scale)
            drawn = placed if better else new
            area = _to_a_clean_edge(area, old, drawn, scale)
            # Where both show the same, the model is often a shade darker: a visible patch.
            same = known[0, 0] > 0.5
            if same.float().mean() > 0.05:
                shade = (old - drawn)[0][:, same].median(1).values.view(1, 3, 1, 1)
                # By place: over a dark banner the average says nothing about its red ribbon.
                # Only from around the area: inside it the shadow of a removed thing came back.
                around = (known > 0.5) & (area < 0.05)
                around &= (old - drawn).abs().amax(1, keepdim=True) < 0.12
                around, reach = around.to(old), 24 * scale
                weight = _blurred(around, reach)
                shade = (_blurred((old - drawn) * around, reach) + 0.02 * shade) / (weight + 0.02)
                drawn = (drawn + shade.clamp(-0.08, 0.08)).clamp(0, 1)
            return drawn.movedim(1, -1), area[0]
        new = placed
        lines_old, lines_new = _blurred(_edges(old), 4 * scale), _blurred(_edges(new), 4 * scale)
        reach, least = 16 * scale, 1e-5

        def around(a, b):
            return _blurred((a * b).sum(1, keepdim=True), reach)

        alike = (around(lines_old, lines_new) + least) / (
            (around(lines_old, lines_old) * around(lines_new, lines_new)).sqrt() + least
        )
        same = _blurred(((alike - 0.75) / 0.15).clamp(0, 1), 8 * scale)
        rest = 1 - found
        if strength == 1 and rest.min() == 1 and _blurred(new - old, 40 * scale).abs().max() < 0.05:
            return image, whole  # Too small a change to recognise: never undo what was asked for.
        same = rest if areas else same.maximum(known) * rest
        if strength == 1 and same.mean() < 0.6:
            return image, whole  # Drawn anew: old lines would show through as ghosts.
        # New content does not count as light, or its colour would glow around it.
        light = _blurred((new - old) * rest, 12 * scale) / (_blurred(rest, 12 * scale) + 1e-3)
        change = same * light + (1 - same) * (new - old)
        return (old + strength * change).clamp(0, 1).movedim(1, -1), whole


class RFMatchSides:
    """An outpaint's new sides in the picture's own tone.

    A model draws a plain background a shade off, which shows as a step. Where new and old
    overlap the difference is measured (its median, so hair and folds do not count) and
    added to that side."""

    CATEGORY = "RuinedFooocus/image"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "match"
    # A larger difference is new content, not a tone.
    MOST = 0.12

    @classmethod
    def INPUT_TYPES(cls):
        side = ("INT", {"default": 0, "min": 0, "max": 16384})
        return {
            "required": {
                "image": ("IMAGE",),
                "original": ("IMAGE",),
                "seam": ("MASK",),
                **dict.fromkeys(("left", "top", "right", "bottom"), side),
            }
        }

    def match(self, image, original, seam, left, top, right, bottom):
        import torch

        height, width = image.shape[1:3]
        overlap = (seam[0] > 0) & (seam[0] < 1)
        across = torch.arange(width, device=image.device).expand(height, width)
        down = torch.arange(height, device=image.device)[:, None].expand(height, width)
        # Which side a pixel belongs to: the one whose old edge it is farthest beyond.
        beyond = torch.stack(
            [
                (left - across) if left else torch.full_like(across, -width - height),
                (top - down) if top else torch.full_like(across, -width - height),
                (across - (width - 1 - right)) if right else across * 0 - width - height,
                (down - (height - 1 - bottom)) if bottom else across * 0 - width - height,
            ]
        )
        nearest = beyond.argmax(0)
        result = image.clone()
        for index in range(4):
            here = nearest == index
            known = here & overlap
            if known.sum() < 64:
                continue
            tone = (original[0][known] - image[0][known]).median(0).values
            result[:, here] += tone.clamp(-self.MOST, self.MOST)
        return (result.clamp(0, 1),)


class RFSaveImage:
    """Hands finished pictures to RF, which writes the file the user gets.

    ComfyUI's SaveImage encodes each as an 8-bit PNG that RF would only read back: slower,
    and a 16-bit PNG or EXR made from it held nothing between the 256 steps."""

    CATEGORY = "RuinedFooocus/image"
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "save"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "ComfyUI"}),
                "precise": ("BOOLEAN", {"default": False}),
            }
        }

    def save(self, images, filename_prefix, precise):
        import folder_paths
        import numpy as np

        from ruinedfooocus.core.picture_limits import limited

        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory()
        )
        images = limited(images)
        saved = []
        for number, image in enumerate(images, counter):
            pixels = image.detach().cpu().float().numpy()
            if not precise:
                pixels = np.clip(255.0 * pixels, 0, 255).astype(np.uint8)
            file = f"{name}_{number:05}_{PIXELS}"
            np.save(Path(folder) / file, pixels, allow_pickle=False)
            saved.append({"filename": file, "subfolder": subfolder, "type": "output"})
        return {"ui": {"images": saved}}


# The loudest a saved song gets: a little under full scale.
PEAK = 0.98


def write_flac(path, waveform, rate):
    """One sound ([channels, samples], -1 to 1) as lossless FLAC with 24 bits. A model's song
    can pass full scale; cut off there it crackles, so then all of it gets quieter."""
    import av
    import numpy as np

    sound = np.nan_to_num(waveform.detach().cpu().float().numpy()[:2]).astype(np.float64)
    if (loudest := np.abs(sound).max(initial=0)) > 1:
        sound *= PEAK / loudest
    whole = np.round(sound * (2**23 - 1)).astype(np.int32) << 8
    layout = "mono" if len(whole) == 1 else "stereo"
    with av.open(str(path), "w", format="flac") as container:
        stream = container.add_stream("flac", rate=int(rate), layout=layout)
        stream.codec_context.format = "s32"  # FLAC keeps the upper 24 bits.
        frame = av.AudioFrame.from_ndarray(whole.T.reshape(1, -1), format="s32", layout=layout)
        frame.sample_rate, frame.pts = int(rate), 0
        container.mux(stream.encode(frame))
        container.mux(stream.encode(None))


class RFSaveAudio:
    """Saves sound without loss, whatever its workflow would write: most music workflows save
    MP3, and ComfyUI's FLAC has 16 bits."""

    CATEGORY = "RuinedFooocus/audio"
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "save"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "filename_prefix": ("STRING", {"default": "audio/ComfyUI"}),
            }
        }

    def save(self, audio, filename_prefix):
        import folder_paths

        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory()
        )
        saved = []
        for number, waveform in enumerate(audio["waveform"], counter):
            file = f"{name}_{number:05}.flac"
            write_flac(Path(folder) / file, waveform, audio["sample_rate"])
            saved.append({"filename": file, "subfolder": subfolder, "type": "output"})
        return {"ui": {"audio": saved}}


NODE_CLASS_MAPPINGS = {
    "RFSaveImage": RFSaveImage,
    "RFSaveAudio": RFSaveAudio,
    "RFSongPlan": song_plan.RFSongPlan,
    "RFYuE2Music": yue2_music.RFYuE2Music,
    "RFAceMusicPlan": song_nodes.RFAceMusicPlan,
    "RFSongGuidance": song_nodes.RFSongGuidance,
    "RFTextEncodeAceStepAudio": song_nodes.RFTextEncodeAceStepAudio,
    "RFPlacedLoras": placed_loras.RFPlacedLoras,
    "RFVOIDTiledVAE": RFVOIDTiledVAE,
    "RFBlockMappedLora": RFBlockMappedLora,
    "RFBlockMappedPatch": RFBlockMappedPatch,
    "RFTiledModel": RFTiledModel,
    "RFFaceDetail": RFFaceDetail,
    "RFVideoDecode": RFVideoDecode,
    "RFMatchSides": RFMatchSides,
    "RFKeepDetail": RFKeepDetail,
    "RFKeepFigure": mesh_nodes.RFKeepFigure,
    "RFKeepNumber": mesh_nodes.RFKeepNumber,
    "RFSteadyPaint": mesh_nodes.RFSteadyPaint,
    "RFTextureFromMesh": mesh_nodes.RFTextureFromMesh,
    "RFPaintedTexture": mesh_nodes.RFPaintedTexture,
    "RFFrontViews": mesh_nodes.RFFrontViews,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "RFSaveImage": "Finished pictures for RuinedFooocus",
    "RFSaveAudio": "Lossless sound for RuinedFooocus",
    "RFYuE2Music": "YuE2 music with guidance for style and words (RuinedFooocus)",
    "RFAceMusicPlan": "Plan of a song for ACE Music (RuinedFooocus)",
    "RFSongGuidance": "Guidance as ACE-Step 1.5 was released with (RuinedFooocus)",
    "RFTextEncodeAceStepAudio": "Song for ACE-Step 1.5 with an automatic plan (RuinedFooocus)",
    "RFSongPlan": "A song's plan, checked for loops (RuinedFooocus)",
    "RFPlacedLoras": "LoRAs in their own part of the picture (RuinedFooocus)",
    "RFVOIDTiledVAE": "Tiled VOID encoder (RuinedFooocus)",
    "RFVideoDecode": "Video decode for the free GPU memory (RuinedFooocus)",
    "RFBlockMappedLora": "LoRA for a model with more blocks (RuinedFooocus)",
    "RFBlockMappedPatch": "Control patch for a model with more blocks (RuinedFooocus)",
    "RFTiledModel": "Large pictures in tiles (RuinedFooocus)",
    "RFFaceDetail": "Refine faces (RuinedFooocus)",
    "RFKeepDetail": "Edit with the original's detail (RuinedFooocus)",
    "RFKeepFigure": "3D shape without pieces outside the picture (RuinedFooocus)",
    "RFKeepNumber": "A number for RuinedFooocus",
    "RFSteadyPaint": "3D paint from three guesses (RuinedFooocus)",
    "RFFrontViews": "Sides of a 3D model with the front counted more (RuinedFooocus)",
    "RFPaintedTexture": "Texture in the colours of the pictures (RuinedFooocus)",
    "RFTextureFromMesh": "Textures of another mesh of the same shape (RuinedFooocus)",
    "RFMatchSides": "Outpainted sides in the picture's tone (RuinedFooocus)",
}


def register(nodes_module):
    """Add RF's nodes to ComfyUI's registry; ComfyUI's own names always win."""
    for name, node in NODE_CLASS_MAPPINGS.items():
        nodes_module.NODE_CLASS_MAPPINGS.setdefault(name, node)
        nodes_module.NODE_DISPLAY_NAME_MAPPINGS.setdefault(name, NODE_DISPLAY_NAME_MAPPINGS[name])
    from ruinedfooocus.backends.comfy.openvino_image import (
        CHECKPOINT_NODE,
        NODE,
        STATIC_NODE,
        VAE_NODE,
        RFOpenVINOImageModel,
    )
    from ruinedfooocus.backends.comfy.openvino_static import (
        RFCheckpointTextVAE,
        RFOpenVINOStatic,
        RFOpenVINOVAEDecode,
    )

    nodes_module.NODE_CLASS_MAPPINGS.setdefault(NODE, RFOpenVINOImageModel)
    nodes_module.NODE_CLASS_MAPPINGS.setdefault(STATIC_NODE, RFOpenVINOStatic)
    nodes_module.NODE_CLASS_MAPPINGS.setdefault(CHECKPOINT_NODE, RFCheckpointTextVAE)
    nodes_module.NODE_CLASS_MAPPINGS.setdefault(VAE_NODE, RFOpenVINOVAEDecode)


def register_gguf(nodes_module):
    """Register ComfyUI-GGUF's loaders, which RF ships beside ComfyUI.

    Bootstrap puts ``repositories/`` on ``sys.path`` and RF imports the checkout as the
    ``molbal_comfyui_gguf`` package, so it never sits in ComfyUI's custom_nodes folder
    and ComfyUI's own loader does not see it. Registering the same module RF already
    imports keeps one copy of its state, and lets templates load ``.gguf`` files.
    Returns the registered node names, or () when the checkout is missing.
    """
    try:
        import molbal_comfyui_gguf.nodes as gguf
    except ImportError:
        return ()
    added = []
    for name, node in gguf.NODE_CLASS_MAPPINGS.items():
        if name not in nodes_module.NODE_CLASS_MAPPINGS:
            nodes_module.NODE_CLASS_MAPPINGS[name] = node
            nodes_module.NODE_DISPLAY_NAME_MAPPINGS.setdefault(name, getattr(node, "TITLE", name))
            added.append(name)
    return tuple(added)
