"""Give lazily loaded Linear layers their missing weights in PyTorch's orientation.

With DynamicVRAM, ComfyUI's ``disable_weight_init.Linear`` zero-fills a weight
that the checkpoint does not contain as ``(in_features, out_features)``.
``torch.nn.functional.linear`` needs ``(out_features, in_features)``, so a
checkpoint that omits a block it never reads fails as soon as the encoder runs
that block. WD 1.5 and its unCLIP checkpoints ship OpenCLIP without its last
layer (SD 2.x reads the penultimate one); ComfyUI 4ff9e843 and master cfde5760
both stop there with an ``addmm`` shape error. Loading without DynamicVRAM keeps
PyTorch's own initialization and is unaffected.
"""

from functools import wraps


def oriented_missing_weight(native):
    """Replace only a missing, transposed placeholder; loaded weights stay native."""

    @wraps(native)
    def load(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        native(
            self,
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        weight = getattr(self, "weight", None)
        expected = (self.out_features, self.in_features)
        if (
            prefix + "weight" in missing_keys
            and weight is not None
            and tuple(weight.shape) != expected
            and tuple(weight.shape) == expected[::-1]
        ):
            import torch

            self.weight = torch.nn.Parameter(
                torch.zeros(expected, dtype=weight.dtype), requires_grad=False
            )

    load._ruinedfooocus_oriented = True
    return load


def install_missing_linear_weights():
    import comfy.ops

    linear = comfy.ops.disable_weight_init.Linear
    native = linear._load_from_state_dict
    if not getattr(native, "_ruinedfooocus_oriented", False):
        linear._load_from_state_dict = oriented_missing_weight(native)
