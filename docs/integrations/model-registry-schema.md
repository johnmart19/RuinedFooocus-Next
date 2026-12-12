# Model registry resources

`features/models/model_registry.py` is the single reader for bundled model
annotations. `load_registry()` preserves the `entries`, `artifact`, `profile`,
`annotations_for` and `benchmarks` interface. It imports no application or tensor
runtime, fetches no metadata, reads no model weights and writes no cache.

`resources/model_metadata/index.json` uses schema 2. It maps stable profile IDs
to `families/` files, exact artifact IDs to `artifacts/<role>.json`, and evidence
to `qualification/` files. Each reference has a SHA-256 of canonical JSON values;
formatting changes do not alter metadata identity.
Shard schema 1 identifies the object type through `profiles`, `artifacts`, or
`profile_id` plus qualification/benchmarks. Duplicate JSON keys, unknown schema,
escaping paths, missing references and changed shard bytes fail with
`RegistryError`; optional metadata callers retain their existing recovery.

Index construction and ordinary artifact/profile reads do not read benchmark
history. Accessing a profile's `qualification` key or `benchmarks(profile_id)`
loads that profile's evidence only. `registry_document(path)` explicitly
materializes and validates the legacy schema-1 projection for audits and
migration tools. An explicit path selects that resource root, including audit
`--root` use; it does not substitute another checkout's catalogue.

### Migration baseline

`index.json` → `migration_baseline` holds the hashes of the original registry
projection (the 142 profiles, 282 artifacts and 132 benchmarks RF still ships, plus the
keys of retired records). `tools/split_model_registry.py` rebuilds that projection from
the current shards and fails if any original record or download identity changed
without a recorded, reviewed revision:

- `artifact_evidence_revisions`: improved evidence for an original file (for example a
  SHA-256 recomputed from the publisher's release, as for the three RealESRGAN
  weights). The byte count cannot change.
- `artifact_label_revisions`: the original display label of a renamed artifact.
- `evidence_relocations`: source links moved to the first `RuinedFooocus-Next` commit
  that holds the cited file.

Verification puts these original values back before comparing, so it still proves
nothing else changed. After any reviewed resource change, run
`python tools/split_model_registry.py` and update `source_document_sha256` so the split
resources match.

URLs, paths, filenames and projectors remain owned by `model_catalogue/*.json`.
`annotations_for` checks the complete tuple before returning metadata. Qualification
describes its recorded artifact/runtime/device and never certifies another
quantization. The registry has 252 profiles and 412 artifacts. The separate [family-default reader](model-defaults.md) serves
geometry and sampling without opening qualification records.

[Native catalogue dispositions](native-model-catalogue.md) contain only reviewed
RF image/utility consumers. Native source recognition is not product admission;
new upstream classes, types and folder roles require an explicit useful RF image
or Chat consumer before becoming active resources.

Modern source tuples retain `native_class`, `native_family`,
`behavioral_variant`, `evidence.default_recipe_id` and their source workflow
component/schedule contract. `image_diffusion_companion` identifies a second
model consumed by a primary artifact; it must not be advertised as an ordinary
image checkpoint merely because its destination is `diffusion_models`. For
example Ideogram 4 references its unconditional model through `companions.image`.
Qwen Layered's RGBA codec is a separate `image_codec` artifact with its own
channel contract. See [modern catalogue extension](native-modern-image-catalogue.md).

Bernini-R's one-frame image source manifest binds the exact high/low pair,
UMT5 encoder, RGB codec and optional Lightx2v adapter. The low model has the
`image_stage_companion` role and appears as a component, with no ordinary image
activation. Both acquisition modes include the required low model, encoder and
codec; the optional adapter remains an explicit workflow choice. Image-specific
resource IDs reuse the upstream physical filenames and payload hashes, preserving
existing local shared components. The pair's 31,149,666,432 bytes and the four
required payloads' 38,139,379,607 bytes describe disk payloads, not runtime memory.
These publisher/header records do not qualify model execution or image quality.

The [extended image and utility catalogue](native-extended-image-catalogue.md)
adds `image_utility_model` for native utility payloads stored beside diffusion
weights. This role carries no ordinary checkpoint activation promise. Public
`auto_recipe_supported` and its reviewed evidence field must agree. Native
availability rows use specific publisher-access or ingestion-gap dispositions
when an exact matching tuple cannot be admitted.

To extend a resource, materialize the current document, change the relevant
profile/artifact/evidence and run `tools.split_model_registry.split` into an owned
temporary directory. Review the projection, then publish shards before the index.
Pass the current index's artifact ID-to-path mapping as `artifact_paths` when
preserving existing custom shards; omitted new artifacts use their role shard.
`profile_paths` similarly preserves custom family filenames. Only direct
`artifacts/<name>.json` and `families/<name>.json` paths for known IDs are accepted.
Never edit an index checksum to hide a tuple change. The splitter writes each file
atomically. Packaged resources are immutable within a release; this operation is
developer tooling, not a user metadata refresh or a model download.

```sh
python tools/split_model_registry.py
python tools/check_cpu.py test_model_registry.py test_model_registry_resources.py test_model_acquisition.py test_native_model_coverage_audit.py
```

The source archive packages these tracked JSON resources normally. User model
metadata, settings, outputs and runtime caches remain outside this schema and
are never migrated or deleted by its reader.
