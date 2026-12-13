"""Keep LoRA-patched text encodings independent of what ran before.

With DynamicVRAM, the pinned ComfyUI applies LoRA patches lazily while a
module's weights are first cast to the device. That first forward pass after
the text encoder is (re)loaded produces slightly different numbers than later
passes, so the same prompt and seed could give a different image depending on
whether the encoder was still loaded. One empty encode settles the patched
weights before the real prompt is encoded.
"""
