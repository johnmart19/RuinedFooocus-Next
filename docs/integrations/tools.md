# Developer tool contracts

The [tool index](../../tools/README.md) owns the complete entrypoint/helper,
consumer, CLI, dependency, platform, mutation and verification inventory. Tools
use an existing project interpreter; help and audit commands never install a
runtime. Windows and WSL have separate environments. Calling a Windows source
file from WSL does not qualify the other checkout or its model runtime.

## REST API examples (`tools/api_examples.py`)

Run the app with `--backend-only` or the full server (`--api` enables OpenAI `/v1`
routes). The Python helper in `tools/api_examples.py` sends HTTP requests directly
to `/api/v1/gallery`, `/api/v1/chat/completions`, and `/v1/images/generations`
with optional `RF_SESSION_TOKEN` / `RF_API_KEY` header authentication (`X-RF-Token`):

```powershell
venv/Scripts/python.exe tools/api_examples.py search "all: mountains" --max-results 5 --base-url http://127.0.0.1:7860
venv/Scripts/python.exe tools/api_examples.py llama 'Reply with "hello"' --base-url http://127.0.0.1:7860
venv/Scripts/python.exe tools/api_examples.py image "A small robot tending a garden" --base-url http://127.0.0.1:7860
```

Inspect `--help` without contacting a server:

```sh
RF_PYTHON=/absolute/path/to/venv/bin/python sh tools/api_llama.sh --help
RF_PYTHON=/absolute/path/to/venv/bin/python sh tools/api_search.sh 'all: blue sky' --max-results 5
```

For authenticated servers, set `RF_SESSION_TOKEN` or `RF_API_KEY` in the caller's
environment; never put credentials in URLs or command arguments. Guest mode does not
expose owner endpoints.

`search` prints `/api/v1/media/file?path=...` URLs for matching gallery images;
`llama` prints the assistant reply string; `image` triggers image generation and
prints the returned URL(s). `--timeout` bounds the HTTP request wait (default 300 s).

## Registry, links and native pins

The download audit joins catalogue URLs through the public
`load_registry`, `entries`, `annotations_for` and `profile` interfaces. It records
the exact tuple match, variant, required companion IDs, artifact size/hash,
runtime pins and family source/dependency evidence. Schema-2 family and artifact
shards are validated by the registry reader.
Qualification/benchmark history is neither requested nor hashed in this link
inventory. Missing or inconsistent annotations add an unresolved
`registry-validation` row; the existing catalogue URL is preserved. Proposed
artifacts remain unresolved, and research/source URLs remain `reference_only`.
Live probing never silently acquires weights, credentials or gated access.

`split_model_registry.py` with no `--source` verifies current resources without
writing. Its original migration baseline is separate from later additions;
current counts are obtained from data. `--source` explicitly writes split data
to the chosen destination and belongs to the model-data owner.

`audit_native_model_coverage.py` checks declared ComfyUI
`d17e3b67206f516a278a7b4b22bd312cdb0ec2ca` and GGUF
`81f36548bbe866dbf30053ff8fac6f8a49ccaa2c` against the actual native repositories
and audited Git blobs. It uses AST/data, not device imports. Its comprehensive
registry projection deliberately includes historical evidence; the narrower
download audit does not. Counts of nodes/configurations/roles are independent
denominators and establish source coverage only. Keep native revisions and
source hashes with each receipt rather than changing a pin to satisfy a check.

## Validation and distribution

It also checks local documentation links and the formatting dependency lock. Shell
syntax/help and literal argument forwarding are separately checked with WSL `sh`; their
installed Linux package closure is not inferred from Windows.

Read-only source commands include the action inventory, offline download audit,
registry verification, translation check and asset listing. Report-producing
commands write only their explicit owned output paths. Formatting and source
archive policy have focused fixtures. Trusted JSON validation cases execute
arbitrary selected adapters and real models: review the spec, local artifact
paths and runtime scope before invoking them. Summarizers write summary/contact
sheets, and batch runners replace their chosen reports/logs; use owned evidence
directories.

Source archives use committed Git blobs and include tracked tool files,
schema-2 resources, docs, translations and approved small model placement
markers. Existing policy excludes weights, environments, settings and private
evidence. This pass reviews that policy and its fixtures; the release owner
builds and byte-verifies the exact final committed archive. See
[development](../development.md) for source/CPU, browser, workload and publication
gates.
