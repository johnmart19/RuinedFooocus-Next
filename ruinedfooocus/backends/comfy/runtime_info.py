"""Describe the initialized image runtime without probing devices or kernels."""

_PREVIEW_POLICIES = {
    "auto": "Auto (Fast RGB when the model supports it)",
    "none": "Off",
    "latent2rgb": "Fast RGB when the model supports it",
    "taesd": "Approximate VAE when available; otherwise Fast RGB when supported",
}
