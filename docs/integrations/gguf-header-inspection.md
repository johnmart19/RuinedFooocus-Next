# Bounded GGUF header inspection

`features/models/gguf_metadata.py` reads selected metadata and tensor descriptors
with ordinary file I/O. `read_scalar_strings` and `read_gguf_header` share the
bounded stream cursor; neither constructs `GGUFReader`, creates NumPy mmap/tensor
views, allocates a tokenizer vocabulary, imports Torch or initializes a device.
`model_capabilities.local_architecture` uses the scalar reader too. Native model
loading and dequantization remain with the existing runtime.

The public shape reader still returns `(header, architecture)` with detached
Python lists, dictionaries, integers, booleans and strings. It preserves native
behavioral declarations, `config`, `is_512`, typed original shapes and supported
packed INT4/INT1 shape metadata. Retired Q4_PT forms still require conversion.
The native `gguf.constants.GGML_QUANT_SIZES` table supplies physical block sizes;
the app validates descriptors and payload ranges without reading tensor values.

Limits are 128 MiB of inspected header position, 16 MiB of captured detection
metadata, 100,000 fields/tensors, one million entries in a skipped array, eight
dimensions and 4 KiB keys/tensor names. Unused numeric arrays are sought past;
unused string-array entries are skipped by their lengths. Invalid types, strings,
counts, duplicate names, shapes, alignments, offsets and truncated ranges fail
explicitly. Opened-file and path identities are checked before returning. Windows
`fstat` and `stat` can report different ctime definitions, so each API is compared
against itself and file ID/size/mtime bind the opened source to its path.

RF does not use the full `GGUFReader` for headers: it creates vocabulary arrays and
tensor mmap views, and a malformed-shape exception keeps those views alive through its
traceback, which can crash Windows with a native access violation when the traceback is
formatted. The stream reader keeps no mapped data in success or error frames and closes
its file handle on errors.

On this Windows/Python 3.12 checkout, one six-worker subprocess scan of six real
local encoder headers takes 0.77 seconds with the stream reader (95 seconds with
`GGUFReader`), with a 40.6 MB peak working set (1.84 GB). All six complete
logical-header/architecture digests and file identities matched. These are single
CPU header-scan observations, not app startup, generation, GPU or sustained-memory
qualification.

```sh
python tools/check_cpu.py test_gguf_metadata.py test_gguf_streaming_metadata.py test_model_capabilities.py test_component_candidates.py test_image_components.py test_model_profiles.py test_chat_sampling_sources.py test_native_recipe_contracts.py test_compatible_family_defaults.py
```

Checks include native F16/Q8/Q4 and endian parity, physical versus logical packed
shapes, payload-read guards, vocabulary skipping, source replacement, concurrent
plain-Python results and safe retained-error formatting in an isolated subprocess.
