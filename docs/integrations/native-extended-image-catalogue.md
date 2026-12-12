# Extended native image and utility sources

The retained extended catalogue has 27 immutable tuples over 23 native classes:
20 image checkpoints, five image-utility payloads, one depth payload and the
SeedVR2 codec. Exact publisher revision, bytes, SHA-256 and bounded native header
classification stay attached to each tuple. No tensor values are inspected by
catalogue lookup.

The supported source contracts include SD 1.5/2, SDXL refiner/SSD1B/KOALA/Vega,
SD3, Lotus depth, SDPose, RT-DETR, SAM3.1 and SeedVR2. SD 1.5, SD 2.0, SSD-1B,
KOALA and Vega run through ComfyUI's basic checkpoint template. Families without an
official ComfyUI template (SD 2.1 unCLIP, InstructPix2Pix, AuraFlow, Cosmos
Predict2, PixArt, Hunyuan-DiT, HunyuanImage 2.1 and its refiner) are retired.
Capybara and ChronoEdit entries are retired because RF had no connected
still-image consumer. The [product scope](image-chat-scope.md) records why shared
components with real still-image callers remain.

SDPose requires RT-DETR. SeedVR2 requires its exact native codec and one-frame
restoration caller. Qwen Layered keeps its separate RGBA image codec and channel/layout
checks; its shared WAN ancestry does not make it a video operation.

WD 1.5 (SD 2.0) ships OpenCLIP without its last layer. With DynamicVRAM, ComfyUI
allocates such a missing Linear weight transposed;
`backends/comfy/missing_weights.py` allocates it as `(out, in)` zeros.

A local working size is still not a publisher default, and these runs do not
qualify memory fit on other devices. Publisher
access gaps for retained SAM3/Flux3 and the local SenseNova sharded reader remain
separate from exact acquisition and device qualification.

[Migration verification](model-registry-schema.md#migration-baseline) checks that
original records are unchanged.

```sh
python tools/split_model_registry.py
python tools/check_cpu.py test_native_extended_catalogue.py test_native_catalogue_dispositions.py test_model_default_resources.py test_component_family_contracts.py test_image_chat_resource_scope.py
```
