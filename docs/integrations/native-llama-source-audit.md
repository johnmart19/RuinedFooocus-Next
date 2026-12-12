# Exact native llama source reviews

Every Chat artifact records its runtime support at the exact managed builds:
native llama.cpp `b12977` (`tested_source_build`) and the llama.cpp `b13007`
embedded in xllamacpp 2026.12.13007 (`bundled_build`).
`model_capabilities.py` grants source support only when the running build is
exactly that build; any other or custom build stays unknown. Artifact restrictions,
matching projector identities and unavailable image tasks stay authoritative.
Neither version ordering nor a familiar filename grants source support.

`resources/model_metadata/native_source_audits.json` holds the review for each
of the two builds: the source commit, the checked date, SHA-256 identities of
every inspected source file and the reviewed architecture/task table.
`test_model_capabilities.py` requires every source-supported text or image task
in the metadata to appear in that table for its build, so the metadata cannot
claim more than the review covered.

The review checks the native architecture factory and each family's hparams,
GGUF tensor loader and graph entry points, plus the multimodal and server APIs.
Reviewed text families: bailingmoe3, gemma3, gemma4, gpt-oss, granite,
inkling2_loop, lfm2, lfm3, llama, mistral3, phi3, qwen2, qwen2vl, qwen25vl, qwen3,
qwen35, qwen35moe, qwen3moe and qwen3vl. Image-capable artifacts use the reviewed
mtmd routes for their family; this does not add image support to text-only artifacts.

The 2026-12-12 review of b12977 (`1579b02545274244eb159d204218d8dfab37baf0`)
found model factories, the architecture table and the model loader unchanged
from the previous review; the server now also treats `reasoning_effort: "off"`
as disabling reasoning. It also confirmed that `llama_model::load_tensors` still
keeps the input layer on the CPU, so the managed build may keep using the
LFM3/GPT-OSS input-buffer attribution in `runtime_events.py`. The b13007 review
(`8f50b1db9a53059029f35bb6ae0084c01cee7b0b`) adds the reworked chat media-marker
handling, server signal handling on a helper thread and a non-inplace GELU in the
LLaVA projector. Template kwargs, tool calls and inline image data URLs remain
supported.

Source review does not establish binary compatibility, device execution, model
behavior, quality, speed or stability; those need separate qualification.

## Updating a pin

1. Write the new release manifest under `backends/llama/releases/` and delete
   the previous one; set `VERSION` (or `XLLAMACPP_VERSION`/`XLLAMACPP_LLAMA_TAG`).
2. Hash every source listed in the current audit at the new commit, review each
   changed file, and replace that build's audit entry. Keep only the audits of
   the current pins.
3. Move every artifact's `tested_source_build` or `bundled_build` to the new
   build, refresh the shard digests in `model_metadata/index.json`, and record
   the re-review in the migration baseline (see `tools/split_model_registry.py`).
4. Recheck `llama_model::load_tensors` for the input-layer placement.

Primary sources at the reviewed revisions:

- [Architecture factory and input placement](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/llama-model.cpp).
- [Native model implementations](https://github.com/ggml-org/llama.cpp/tree/1579b02545274244eb159d204218d8dfab37baf0/src/models).
- [mtmd public API](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/tools/mtmd/mtmd.h).
- [Server chat endpoint](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/tools/server/server.cpp)
  and [chat media handling at b13007](https://github.com/ggml-org/llama.cpp/blob/8f50b1db9a53059029f35bb6ae0084c01cee7b0b/tools/server/server-common.cpp).

```sh
python tools/check_cpu.py test_model_capabilities.py test_model_registry.py
```

These passive checks cover exact build/architecture/task gating. They execute no
native binary or model. Native acquisition remains described in
[the SDK contract](native-llama-sdk.md).
