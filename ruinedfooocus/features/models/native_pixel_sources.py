"""Keep the official L2P U-Net decoder distinct from native Zeta pixel models."""

L2P_ERROR = (
    "This L2P checkpoint uses a convolutional pixel decoder that the native image engine "
    "does not support. Choose a compatible Zeta pixel-space checkpoint."
)


def source_error(header):
    """Recognize the reviewed decoder topology, never a filename or model label."""

    def shape(key):
        value = header.get(key)
        return value.get("shape", ()) if isinstance(value, dict) else ()

    for prefix in ("", "model.diffusion_model.", "diffusion_model.", "transformer.", "model."):
        first = shape(prefix + "local_decoder.enc1.0.weight")
        middle = shape(prefix + "local_decoder.bottleneck.0.weight")
        final = shape(prefix + "local_decoder.out_conv.weight")
        if (
            isinstance(first, (list, tuple))
            and len(first) == 4
            and list(first[1:]) == [3, 3, 3]
            and isinstance(middle, (list, tuple))
            and len(middle) == 4
            and list(middle[2:]) == [1, 1]
            and isinstance(final, (list, tuple))
            and len(final) == 4
            and final[0] == 3
            and list(final[2:]) == [1, 1]
        ):
            return L2P_ERROR
    return None
