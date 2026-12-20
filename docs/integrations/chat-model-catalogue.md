# Local Chat catalogue and actions

`features/chat/llama_models.py` discovers GGUF variants recursively in the configured
Chat and vision folders, plus the saved explicit local file. Imported files keep
their absolute identities; duplicate basenames remain distinct. Projectors are
excluded using their name or bounded `general.architecture`/`general.type` scalar
metadata. `chat/gguf_metadata.py` caches that inspection by resolved file signature,
closes the GGUF mapping and reads no tensor values. Unknown metadata does not
establish runtime support; loading still applies the existing native checks.
One malformed or truncated local file cannot abort discovery of other choices.
A split GGUF (`-00001-of-00002.gguf`) is one choice, its first part, listed only
when every part sits beside it; later parts are never choices of their own
(`chat/gguf_split.py`). Downloading the first part queues the other parts and a
vision model's projector with it; stopping that download stops them too, unless
another download or a request of its own still needs the file (see
[Download behavior](../tauri-migration.md#download-and-local-access-behavior)).

Installed choices describe real files. Download candidates describe missing
configured catalogue destinations. A custom file with the same basename in another
folder does not establish that a packaged candidate is present. Presence is a path
observation, not checksum verification; preparation and loading retain their own
identity and runtime checks. No model discovery action downloads or hashes weights.
Capture and direct model resolution use the same canonical destination for a
relative catalogue name. Choosing an absolute custom path keeps that separate file.

The Chat page lists installed and downloadable models from
`GET /api/v1/chat/models`. An absolute installed selection uses its exact path; a
downloadable entry uses its declared file and the configured Chat model folders.
Downloading or choosing a model never changes the loaded model or the conversation;
eligibility checks still decide whether a present file can load on the selected
runtime. The list is cached and rebuilt when files are imported, hidden, deleted or
downloaded, or when the configured folders change; concurrent callers share one scan. Live `local_models`, preparation
and model resolution retain their filesystem and identity checks.

Search publication uses the Chat session lock, its selection revision and a
per-session search version. Refresh builds its catalogue outside the session lock,
then checks the same revision/version before selecting or publishing. A slow
superseded search or refresh cannot clear a newer query's
selection or replace a newly chosen candidate; active runtime and history remain
separate. Refresh preserves a still-available exact quantization and reapplies
the current filter; it never chooses a sibling file implicitly.

They cover imported vision GGUFs, multiple local quantizations, custom files sharing
catalogue basenames, filtered selections, owned transfer controls, bounded cached
metadata and a tiny real GGUFWriter/Reader fixture. No real-model generation,
performance, GPU or rendered-browser qualification is implied. Sampling-source
resolution and effective-default attribution are a separate follow-up contract.
