"""Trace one static Anima denoiser in a separate process, isolated from RF's ComfyUI."""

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


def export(weights, xml, height, width, tokens, channels):
    height, width, tokens, channels = map(int, (height, width, tokens, channels))
    from ruinedfooocus.core.paths import APP_ROOT

    sys.path.insert(0, os.path.join(str(APP_ROOT), "repositories", "ComfyUI"))
    from comfy.cli_args import args as comfy_args

    comfy_args.cpu = True
    comfy_args.use_pytorch_cross_attention = True
    import comfy.quant_ops
    import comfy.sd
    import openvino
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from ruinedfooocus.backends.comfy.openvino_anima import _mapped_model

    comfy.quant_ops.ck.rms_rope_split_half = traceable_rms_rope_split_half
    started = time.time()
    inner = _mapped_model(weights, manual_cast=None).diffusion_model.eval()
    dtype = next(inner.parameters()).dtype
    # Anima normally accumulates residuals in FP32. Keep the entire residual
    # stream in FP16 range, including all three updates in each block.
    # LayerNorm(s*x, eps*s**2) == LayerNorm(x, eps) for positive s.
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

    class Denoiser(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x, timesteps, context):
            out = self.model._forward(
                x.to(dtype), timesteps, context.to(dtype), transformer_options={}
            )
            return out.float()

    example = (
        torch.randn(1, 16, 1, height, width),
        torch.tensor([0.5]),
        torch.randn(1, tokens, channels),
    )

    class TraceMatmuls(TorchDispatchMode):
        """JIT records the real linear ops above dispatch. Skip their CPU kernels
        during tracing only. Anima's forward has no data-dependent branches."""

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.mm.default:
                a, b = args
                return a.new_zeros((a.size(0), b.size(1)))
            return func(*args, **(kwargs or {}))

    with torch.no_grad():
        with TraceMatmuls():
            traced = torch.jit.trace(Denoiser(inner).eval(), example, check_trace=False)
        model = openvino.convert_model(
            traced,
            input=[tuple(tensor.shape) for tensor in example],
        )
    # Kept as bf16, as Anima ships: no second fp16 copy in RAM while saving; the GPU
    # plugin converts it to fp16 when it compiles the model.
    openvino.save_model(model, xml, compress_to_fp16=False)
    print(f"OpenVINO: model traced and saved in {time.time() - started:.0f}s.", flush=True)


if __name__ == "__main__":
    export(*sys.argv[1:])
