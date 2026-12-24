"""Matrix math on the processor for PyTorch builds without a fast BLAS.

AMD's ROCm build for Windows multiplies full-precision matrices with an OpenBLAS that uses
one thread and no vector instructions: 114 ms for a layer that takes 2.5 ms. The same build
has oneDNN, but uses it for convolutions only. A matrix product is a convolution of width
one, so linear layers and attention go that way here. The results are the same to 1e-5.

It matters for "Use CPU for everything" and for parts that do not fit on the card.
"""

import math

# Below this many multiplications the detour costs more than it saves.
WORTHWHILE = 200_000
# Attention scores are computed for as many rows at a time as fit in this.
SCORES_BYTES = 256 * 1024**2


def needed():
    import platform
    import torch

    return (
        not torch.backends.mkl.is_available()
        and torch.backends.mkldnn.is_available()
        and platform.machine().lower() in ("amd64", "x86_64")
    )


def _plain(*tensors):
    import torch

    kinds = (torch.Tensor, torch.nn.Parameter)
    return not torch.is_grad_enabled() and all(
        type(item) in kinds and item.device.type == "cpu" and item.dtype == torch.float32
        for item in tensors
    )


def product(left, right):
    """``left @ right`` for [batch, rows, inner] and [batch, inner, columns]."""
    from torch.nn.functional import conv1d

    batch, rows, inner = left.shape
    columns = right.shape[-1]
    found = conv1d(
        right.reshape(1, batch * inner, columns),
        left.reshape(batch * rows, inner, 1),
        groups=batch,
    )
    return found.reshape(batch, rows, columns)


def linear(input, weight, bias):
    from torch.nn.functional import conv1d

    flat = input.reshape(-1, input.shape[-1]).t().unsqueeze(0)
    found = conv1d(flat, weight.unsqueeze(-1), bias)[0].t()
    return found.reshape(*input.shape[:-1], weight.shape[0]).contiguous()


def attention(query, key, value, mask=None, scale=None):
    """Scaled dot-product attention; ``mask`` is added to the scores, or chooses them."""
    import torch

    shape = torch.broadcast_shapes(query.shape[:-2], key.shape[:-2], value.shape[:-2])
    rows, length = query.shape[-2], key.shape[-2]
    query, key, value = (
        item.expand(*shape, *item.shape[-2:]).reshape(-1, *item.shape[-2:])
        for item in (query, key, value)
    )
    if mask is not None:
        mask = mask.expand(*shape, rows, length).reshape(-1, rows, length)
    scale = 1 / math.sqrt(query.shape[-1]) if scale is None else scale
    key = key.transpose(1, 2)
    result = query.new_empty(query.shape[0], rows, value.shape[-1])
    step = max(1, SCORES_BYTES // max(1, 4 * query.shape[0] * length))
    for start in range(0, rows, step):
        part = slice(start, start + step)
        scores = product(query[:, part] * scale, key)
        if mask is not None:
            chosen = mask[:, part]
            if chosen.dtype == torch.bool:
                scores = scores.masked_fill_(~chosen, -math.inf)
            else:
                scores += chosen
        result[:, part] = product(scores.softmax(-1), value)
    return result.reshape(*shape, rows, value.shape[-1])


def install():
    """Use them wherever ComfyUI multiplies on the processor. Once; True when active."""
    import torch
    import torch.nn.functional as functional

    if getattr(torch.bmm, "_rf_cpu", False):
        return True
    if not needed():
        return False
    plain_linear, plain_bmm, plain_baddbmm, plain_attention = (
        functional.linear,
        torch.bmm,
        torch.baddbmm,
        functional.scaled_dot_product_attention,
    )

    def rf_linear(input, weight, bias=None):
        if (
            input.device.type == "cpu"
            and _plain(input, weight, *(() if bias is None else (bias,)))
            and input.dim() > 1
            and weight.dim() == 2
            and input.numel() * weight.shape[0] > WORTHWHILE
        ):
            return linear(input, weight, bias)
        return plain_linear(input, weight, bias)

    def fits(left, right):
        return (
            left.device.type == "cpu"
            and _plain(left, right)
            and left.dim() == right.dim() == 3
            and left.shape[0] == right.shape[0]
            and left.shape[2] == right.shape[1]
            and left.numel() * right.shape[2] > WORTHWHILE
        )

    def rf_bmm(input, mat2, *, out=None):
        if out is None and fits(input, mat2):
            return product(input, mat2)
        return plain_bmm(input, mat2) if out is None else plain_bmm(input, mat2, out=out)

    def rf_baddbmm(input, batch1, batch2, *, beta=1, alpha=1, out=None):
        if out is None and fits(batch1, batch2) and _plain(input):
            found = product(batch1, batch2)
            if alpha != 1:
                found *= alpha
            # With beta 0 the input is not read, not even its NaNs.
            return found if beta == 0 else found.add_(input, alpha=beta)
        extra = {} if out is None else {"out": out}
        return plain_baddbmm(input, batch1, batch2, beta=beta, alpha=alpha, **extra)

    def rf_attention(
        query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **options
    ):
        if (
            query.device.type == "cpu"
            and _plain(query, key, value)
            and not dropout_p
            and not is_causal
            and not any(options.values())
            and query.dim() > 2
            and key.dim() > 2
            and query.numel() * key.shape[-2] > WORTHWHILE
            and (attn_mask is None or attn_mask.dtype in (torch.bool, torch.float32))
        ):
            return attention(query, key, value, attn_mask, scale)
        return plain_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            **options,
        )

    rf_bmm._rf_cpu = True
    # comfy_compat finds its own ROCm versions by these marks.
    rf_linear._rf_rocm = getattr(plain_linear, "_rf_rocm", False)
    rf_attention._rf_rocm_head_dim = getattr(plain_attention, "_rf_rocm_head_dim", False)
    functional.linear, functional.scaled_dot_product_attention = rf_linear, rf_attention
    torch.bmm, torch.baddbmm = rf_bmm, rf_baddbmm
    return True
