"""Trace one static denoiser or VAE decoder in a separate process, isolated from
RF's ComfyUI: tracing needs several GB of RAM for a short time, and Windows gets
all of it back when this process exits."""

import os
import sys
import time


def _rope_split_half(x, freqs):
    import torch

    t = x.to(freqs.dtype) if torch.promote_types(x.dtype, freqs.dtype) != freqs.dtype else x
    if freqs.ndim == 2:
        freqs = freqs.unsqueeze(0)
    half = x.shape[-1] // 2
    x1, x2 = t[..., :half], t[..., half:]
    first = x1 * freqs[..., 0, 0] + x2 * freqs[..., 0, 1]
    second = x1 * freqs[..., 1, 0] + x2 * freqs[..., 1, 1]
    return torch.cat((first, second), dim=-1).type_as(x)


def traceable_rms_rope_split_half(q, k, freqs, q_scale, k_scale=None, epsilon=1e-6, rot_dim=0):
    """comfy_kitchen's fused RMSNorm + split-half rope in plain PyTorch.

    Same math as its eager backend, without ``diagonal`` and in-place updates, which
    OpenVINO's PyTorch frontend cannot convert.
    """
    import torch

    k_scale = q_scale if k_scale is None else k_scale

    def one(x, scale):
        normed = torch.nn.functional.rms_norm(x, (x.shape[-1],), weight=scale, eps=epsilon)
        if rot_dim and rot_dim != x.shape[-1]:
            rotated = _rope_split_half(normed[..., :rot_dim], freqs)
            return torch.cat((rotated, normed[..., rot_dim:]), dim=-1)
        return _rope_split_half(normed, freqs)

    return one(q, q_scale), one(k, k_scale)


def traceable_apply_rope1(x, freqs):
    """ComfyUI's interleaved rope (``flux.math._apply_rope1``) without the in-place
    ``addcmul_`` that OpenVINO's PyTorch frontend cannot convert."""
    t = x.to(dtype=freqs.dtype).reshape(*x.shape[:-1], -1, 1, 2)
    if t.shape[2] != 1 and freqs.shape[2] != 1 and t.shape[2] != freqs.shape[2]:
        freqs = freqs[:, :, : t.shape[2]]
    return (freqs[..., 0] * t[..., 0] + freqs[..., 1] * t[..., 1]).reshape(*x.shape).type_as(x)


def traceable_apply_rope(q, k, freqs):
    return traceable_apply_rope1(q, freqs), traceable_apply_rope1(k, freqs)


def _constant_rope():
    """Flux-style rope tables (PixelDiT) depend only on the image and prompt sizes,
    which a static export fixes: build them with tracing paused so they enter the
    model as constants. Their float64 ``einsum`` has no OpenVINO conversion."""
    import torch
    import comfy.ldm.flux.math as flux_math

    original = flux_math.rope

    def rope(pos, dim, theta):
        state = torch._C._get_tracing_state()
        torch._C._set_tracing_state(None)
        try:
            return original(pos, dim, theta)
        finally:
            torch._C._set_tracing_state(state)

    for module in list(sys.modules.values()):
        if (
            getattr(module, "__name__", "").startswith("comfy.ldm.")
            and getattr(module, "rope", None) is original
        ):
            module.rope = rope


def _merge_loras(base, loras):
    """Apply model-only LoRAs to ``base`` exactly as ComfyUI's LoraLoaderModelOnly does."""
    import torch
    from comfy import model_patcher, sd, utils

    cpu = torch.device("cpu")
    patcher = model_patcher.ModelPatcher(base, load_device=cpu, offload_device=cpu)
    for path, strength in loras:
        lora = utils.load_torch_file(path, safe_load=True)
        patcher, _ = sd.load_lora_for_models(patcher, None, lora, strength, 0)
    patcher.patch_model(device_to=cpu, force_patch_weights=True)
    return patcher


def _comfy():
    from ruinedfooocus.core.paths import APP_ROOT

    sys.path.insert(0, os.path.join(str(APP_ROOT), "repositories", "ComfyUI"))
    from comfy.cli_args import args as comfy_args

    comfy_args.cpu = True
    comfy_args.use_pytorch_cross_attention = True
    import comfy.quant_ops

    # comfy_kitchen's fused kernels are opaque to OpenVINO: trace the same math.
    ck = comfy.quant_ops.ck
    ck.rms_rope_split_half = traceable_rms_rope_split_half
    ck.apply_rope, ck.apply_rope1 = traceable_apply_rope, traceable_apply_rope1


def _anima_fp16_range(inner):
    """Anima normally accumulates residuals in FP32. Keep the entire residual stream
    in FP16 range, including all three updates in each block:
    LayerNorm(s*x, eps*s**2) == LayerNorm(x, eps) for positive s."""
    scale = 1.0 / 256

    def rescale(module, inputs, output):
        return output * scale

    inner.x_embedder.register_forward_hook(rescale)
    for block in inner.blocks:
        for branch in (block.self_attn, block.cross_attn, block.mlp):
            branch.register_forward_hook(rescale)
        for norm in (block.layer_norm_self_attn, block.layer_norm_cross_attn, block.layer_norm_mlp):
            norm.eps *= scale**2
    inner.final_layer.layer_norm.eps *= scale**2


def export(weights, xml, inputs, spec):
    """Trace one denoiser with the exact first-call ``inputs`` RF recorded."""
    import json

    _comfy()
    import openvino
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    from ruinedfooocus.backends.comfy.openvino_static import mapped_model

    spec = json.loads(spec)
    started = time.time()
    # Anima's matmuls are skipped while tracing (TraceMatmuls below). The other
    # families run their trace forward on the CPU, which has no fast FP16
    # convolution: compute in FP32 there; the weights stay FP16/BF16 in the model.
    anima = spec["family"] == "Anima"
    base, family = mapped_model(weights, manual_cast=None if anima else torch.float32)
    # The patcher keeps the merged weights alive until the trace is saved.
    patcher = _merge_loras(base, spec["loras"]) if spec["loras"] else None
    inner = (patcher.model if patcher else base).diffusion_model.eval()
    dtype = next(inner.parameters()).dtype if family == "Anima" else torch.float32
    if family == "Anima":
        _anima_fp16_range(inner)
    _constant_rope()  # after the model's modules are imported
    tensors = torch.load(inputs, weights_only=True)
    order, scalars = spec["order"], spec["scalars"]
    example = tuple(
        tensors[name].float() if tensors[name].is_floating_point() else tensors[name]
        for name in order
    )

    class Denoiser(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, *values):
            named = {
                name: value.to(dtype)
                if value.is_floating_point() and name != "timesteps"
                else value
                for name, value in zip(order, values, strict=True)
            }
            return self.model._forward(**named, **scalars, transformer_options={}).float()

    class TraceMatmuls(TorchDispatchMode):
        """JIT records the real linear ops above dispatch. Skip their CPU kernels
        during tracing only. Anima's forward has no data-dependent branches."""

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.mm.default:
                a, b = args
                return a.new_zeros((a.size(0), b.size(1)))
            return func(*args, **(kwargs or {}))

    with torch.no_grad():
        if family == "Anima":
            with TraceMatmuls():
                traced = torch.jit.trace(Denoiser(inner).eval(), example, check_trace=False)
        else:
            traced = torch.jit.trace(Denoiser(inner).eval(), example, check_trace=False)
        model = openvino.convert_model(traced, input=[tuple(value.shape) for value in example])
    # Kept in the weights' own BF16/FP16: no second copy in RAM while saving; the GPU
    # plugin converts it to its inference precision when it compiles the model.
    openvino.save_model(model, xml, compress_to_fp16=False)
    print(f"OpenVINO: {family} traced and saved in {time.time() - started:.0f}s.", flush=True)


def export_vae(folder, weights, xml, shape):
    """Trace a VAE decoder (from a VAE file or a checkpoint) for one latent shape."""
    import json

    _comfy()
    import comfy.sd
    import comfy.utils
    import openvino
    import torch

    started = time.time()
    if folder == "checkpoints":
        vae = comfy.sd.load_checkpoint_guess_config(
            weights, output_vae=True, output_clip=False, output_model=False
        )[2]
    else:
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(weights, safe_load=True))
    model = vae.first_stage_model.eval().float()
    for module in model.modules():
        # OpenVINO has no nearest-exact; at the VAEs' integer 2x scale both pick the
        # same source pixels.
        if isinstance(module, torch.nn.Upsample) and module.mode == "nearest-exact":
            module.mode = "nearest"

    class Decoder(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, latent):
            return self.inner.decode(latent).float()

    example = torch.zeros(1, *json.loads(shape))
    with torch.no_grad():
        traced = torch.jit.trace(Decoder(model), (example,), check_trace=False)
        converted = openvino.convert_model(traced, input=[tuple(example.shape)])
    openvino.save_model(converted, xml, compress_to_fp16=False)
    print(f"OpenVINO: VAE decoder traced and saved in {time.time() - started:.0f}s.", flush=True)


def compile_kernels(xml, kernels, precision):
    """Compile a saved model once so its GPU kernels land in the cache: the first
    compile needs several GB more than loading from the cache does."""
    import openvino

    started = time.time()
    core = openvino.Core()
    core.set_property({"CACHE_DIR": kernels})
    core.compile_model(xml, "GPU", {"INFERENCE_PRECISION_HINT": precision})
    print(f"OpenVINO: GPU kernels compiled in {time.time() - started:.0f}s.", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "vae":
        export_vae(*sys.argv[2:])
    elif sys.argv[1] == "compile":
        compile_kernels(*sys.argv[2:])
    else:
        export(*sys.argv[1:])
