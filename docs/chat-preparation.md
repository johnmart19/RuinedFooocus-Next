# Chat model preparation

Choose a model in the bar above the conversation. It lists the installed models and RF's catalogue, with sizes.
**Load now** loads an installed model; for one you do not have the button is **Download & Load**. A loaded model shows
**Ready**. Sending a message loads the
selected model too. Follow a download under **Downloads**, where you can pause or stop it.

Choosing another model does not change the loaded one or the conversation until you load it or send a message.
**Unload**, under **Chat settings → Model**, frees the loaded model. More models are under **Models → Download → Chat**.

If a download or a check fails, the loaded model stays. If loading itself fails after the
old model was replaced, no model is loaded and the message says so. Loading another model is
serial compute operation. There is no simultaneous Chat/image compute guarantee.

## Speculative decoding and large lookup tables

RF reads the model file's header before loading and adds what it needs:

- **Built-in multi-token prediction:** a model with its own MTP head
  (`<arch>.nextn_predict_layers` above 0, such as Qwen4-35B-A3B) loads with
  `--spec-type draft-mtp --spec-draft-n-max 2`. llama.cpp skips that head
  otherwise. It is preferred over a separate drafter of the same model: on an
  RX 7900 XTX, Qwen4-35B-A3B generated 167-170 tokens/s with MTP, 114-117
  without speculation and 93-140 with Unsloth's DFlash drafter.
- **Separate drafter:** a `dflash-*`, `dflash2-*`, `dspark-*` or `eagle3-*` GGUF
  in a Chat folder, named after the model or after another quantization of it
  (`dflash-Qwen4-35B-A3B-Q8_0.gguf` fits `Qwen4-35B-A3B-UD-Q3_K_XL-…`). It
  drafts 3 tokens per step on Vulkan, ROCm and other non-CUDA backends, and
  `block_size − 1` on CUDA (15 for Muse Glimmer 1.5's block of 16). On an RX
  7900 XTX with Vulkan, Muse with its drafter generated 98 tokens/s drafting 3,
  80 drafting 4 or 7, 61 drafting 15 and 47 without a drafter. Its header must
  be a drafter architecture; a name alone is not enough. A fine-tune (an
  abliterated or uncensored model) pairs with the drafters of the model it was
  made from: by its header's base model, or its name cut after the size
  (`Gemma4-26B-A4B-QAT-Uncensored-…` fits `gemma-4-26B-A4B-it` drafters).
- **Separate MTP head:** an `mtp-*` GGUF with an `*-assistant` architecture
  (Gemma 4) runs as `--model-draft` with `draft-mtp`, 2 tokens per step.
- **Auto on a MoE model** uses only an MTP head. Measured on an RX 7900 XTX
  (Vulkan, temperature 0, tokens/s for code / an image prompt / a review):

  | Model                          | None            | MTP head, 2                                         | Separate drafter, 3                            |
  | ------------------------------ | --------------- | --------------------------------------------------- | ---------------------------------------------- |
  | Gemma 4 26B-A4B (MoE)          | 144 / 144 / 139 | 221 / 168 / 176                                     | DFlash 220 / 125 / 125, EAGLE3 205 / 121 / 146 |
  | Gemma 4 abliterated (HauhauCS) | 159 / 159 / 152 | own head 252 / 191 / 199; base head 182 / 167 / 160 | DFlash 219 / 121 / 151                         |
  | gpt-oss-20b (MoE)              | 199 / 200 / 194 | none                                                | DFlash 220 / 156 / 163                         |
  | Inkling-2-Mini (MoE)           | 77 / 77 / 76    | none                                                | DSpark 106 / 70 / 68                           |
  | Qwen3.8-27B (dense)            | 42 / 42 / 42    | built-in 85 / 63 / 53 (at 3: 101 / 62 / 77)         | DFlash2 110 / 73 / 63                          |

  A separate drafter speeds up code but slows prose on fast MoE models, so it
  runs there only when picked or chosen by Find fastest. Outputs at temperature 0
  can differ in a word with drafting (batched verification); the answers stay
  equivalent. A fine-tune's own MTP head beat the base model's on it.

- **Lookup table in RAM:** a model with an n-gram lookup table
  (`<arch>.ple.layers`, Qwen4's "engram", about 11.5 GB in the second split
  part) loads with `-ot per_layer_token_embd=CPU`, so only the core weights
  need VRAM.
- **Thinking switches:** a short Chat answer (the image review) asks for no
  thinking with both `enable_thinking=false` and `reasoning_effort=low`. A
  template that refuses that pair is asked again with `enable_thinking` only.

**Settings → Hardware & Runtime → Chat** has the context window (Auto = the largest that
fits the free VRAM, sized from the model's KV layers), the VRAM left free and **Review
rounds** (0-3 extra image attempts when Review finds a mismatch). **Faster answers
(speculative decoding)** there has the Speculative decoding switch, n-gram reuse and the
guessed-token depth per GPU vendor (AMD, NVIDIA, Intel, CPU; the row of this PC is
marked). In Chat, **Drafter** (Chat settings → Model → Advanced) chooses per model; **Find fastest** measures no drafter and
each drafter on this PC, at the vendor's depth and one deeper, and keeps the
winner (shown as "…, 3 tokens per step" when the deeper one won). Before loading, Chat frees
ComfyUI's cached image models when the chat model would not fit beside them.
If a MoE model still does not fit at the smallest Auto context (another program
holds VRAM), the experts of its first layers stay in RAM (`--n-cpu-moe`, logged
as "keeping the experts of the first N layers in RAM") rather than the Windows
driver paging the model to shared memory. Experts in RAM cost speed: one Qwen4
layer halved its tokens per second, so a small shortfall shrinks the context instead.
The image tool may pick any installed image model by style (its recipe is used)
and make up to four images for one request (`count`); each is reviewed, and a
mismatch is regenerated from the review's improved prompt up to Review rounds.

With **Image** on and **Draft only** off, Chat works on the picture of its conversation:
one attached to the message, else the latest image it showed (from RF's outputs only). It
opens that picture as an Editor session, so the model may also call
`edit_image` (by instruction), `process_image` (upscale, remove background,
restore) and `inspect_image`. Upscale uses the upscaler chosen in Images, else the first
installed one, at that upscaler's own factor (a 1024 px image becomes 2048 px).
An instruction edit uses a model that edits natively (Krea 2, Kontext, Qwen
Edit): the one the chat model names, the one chosen in Images when it can, else the first
installed. Other models only redraw a picture lightly (img2img at 0.25). Krea 2's
edit is ComfyUI's style-reference workflow: a new image in the source's style,
not a pixel-preserving edit; its 1 MP output is resampled to the source frame.
The review of an edit sees the picture before and after, so unasked changes
count as a mismatch.

Video and 3D results are reviewed after their job finishes (the job waits behind
the chat turn, so the turn cannot wait for it). With Review on, the page asks
`POST /api/v1/chat/media-preview` for a picture of the result and sends it in a
visible "Check this result" turn: three frames of a video (10%, 50%, 90%) or four
views of a glTF/GLB model (front, right, back, above), drawn on the CPU from its
triangles, vertex colours and base-colour texture (an untextured shape in clay
grey; 1.2 s for Hunyuan3D's 319k triangles). The model answers MATCH or FIX and
may make it again; at most two such reviews follow one message you send. Review
pictures go to `cache/uploads/chat-reviews` and never open as an Editor source.

**Auto** in the **Drafter** list names the drafter in use. To check a
model: load it, then open the backend console; the llama-server line shows the
flags above.

## Context, compaction and memory

**Context meter.** Each turn reports its prompt as llama.cpp counted it, split by
the loaded model's own tokenizer into system prompt, memories, summary, tools and
messages (`features/chat/context_usage.py`; both chat paths send a `context`
event). The meter in the message box shows how full the context is; click it for
**Chat settings → Context** with these parts, the free room and the cached share.

**Compaction.** At `llm_chat_compact_at` percent of the loaded context (default
75; 0 = off, which keeps the old rule of sending only `llm_chat_history`
messages) the page asks the backend to summarize every message before the latest
exchange (`compact: true` runs on the Chat worker). The summary replaces them as
one `summary` message and goes into the system prompt, since several templates
refuse system messages mid-chat. It runs after a reply that crossed the point, or
before a long message would; **Compact now** runs it by hand, and
**Compact automatically at** sets the point. The request is
sized to the context with the model's own tokenizer, since a Chinese character takes about a
token and an English one a quarter (works from 4K; the reply gets a sixth). A conversation
longer than that, such as after a change to a smaller model, is read in up to 16 parts whose
summaries are put together and shortened again only when they outgrow one summary.

**Memory** (**Chat settings → Memory**, **Open notes**; per assistant; per settings profile under
`chat-memory/<assistant>/`). Notes are markdown files with front matter (`name`,
`description`, `category`, `source`, `created`) and optional details, plus a
`MEMORY.md` index rebuilt from them, so a hand-edited note is picked up.

- Notes of other programs work as they are, by **Import files** or copied into the folder:
  Claude Code's memory files (`metadata: type`, where `feedback` counts as `preference`), a
  CLAUDE.md, any markdown or text. Any file name will do, lines RF does not know are kept, and
  a page without a category is a `reference`. Their MEMORY.md is kept as `MEMORY-original.md`.
- The passages that fit a message go with it (`memories.recall`, `pipeline._recall`), since
  small models seldom look: with 24 notes, LFM3 1.7B answered 9 of 24 questions by its own tool
  calls and 24 of 24 so. Words decide, rare ones more, and a message that fits none gets
  nothing. A question in another language than English notes is translated for the lookup.
  Messages with attached documents go without.
- `user` and `preference` notes go into every turn (one line each); `project`
  and `reference` notes only as titles, read or searched when needed. The block
  is a sixteenth of the context at most (`memories.budget`).
- The model uses one `memory` tool: search, read, add (several notes at once),
  update, delete. A call continues the turn (`MEMORY_STEPS` = 4, then the tool is
  withdrawn so the turn answers); the turn is told exactly what was saved.
- A note longer than one read (a quarter of the context) gets a digest made once
  by the model (map-reduce over its pieces, kept as `.<id>.digest.md`, remade when
  the note changes). A read then gives the digest, the section headings and the
  passages matching the question, never a fragment that loses the rest.
- Compaction also keeps memory current (`MEMORY [category]: fact`, `MEMORY
UPDATE id: text`, `MEMORY DELETE id`) and merges notes when the always-loaded
  ones exceed their budget.
- Thinking: a request's own choice (summary, digest, review) replaces the saved
  one. llama-server passes `enable_thinking=true` by default, so off is
  `enable_thinking=false` where a template has it (Qwen4 refuses effort "off").
- `memories.change_request` reads what a message asks, in the app's languages:
  "remember" (also "don't forget"), "forget", or nothing ("what do you remember?",
  "I can't remember the name").
  - Models of 4B weights and up must then call the tool.
  - Below that (`SMALL_MODEL`), or without the tool, the app makes the change itself
    in the user's words. A required call only keeps llama.cpp from ending the reply
    before it, so LFM3 1.7B wrote prose until the token limit.
- Loose calls are understood: `forget>`, a shortened id, an id in `query`, a category
  written into the text. A forget that matches several different notes keeps them and
  names them. One that matches none (the note is in another language) gives the model
  the notes with ids to pick from.
- Only the same fact is a duplicate (filler words aside); a negation or a number makes
  a new note.
- The lines under a reply ("_Remembered: …_", "_Forgot: …_") come from the app,
  so they show what really changed. They are removed from what the model reads
  next. A call that changed nothing shows nothing when the message did not ask
  for a change.

**Replies.** Chat's Max tokens applies on the tool path too; a reply that starts
repeating itself (an emoji run, the same passage three times) stops where the
loop began (`context_usage.loop_start`). A chat longer than the context (an API
client that does not compact) drops its oldest exchange and retries.

**Pictures and models that cannot see.** A projector saved for one chat model is used
for another only if its name fits (`llama_vision.projector_fits`), else Auto. For a
chat model without vision, `inspect_image` lends a vision model: the one chosen in
Chat, else the lightest installed one of at least half a billion weights (SmolVLM
256M sees too poorly). The chat model is loaded back and answers from the
description, folded below its reply. For small models the app starts the look itself
when the message asks about the picture. Without any vision model, the model is told
to say it cannot see.

**Image jobs beside the chat model.** An image job runs in the `image` service, which
releases the resident service first. `resource_lifecycle.keep_loaded("chat")` keeps the
chat model when `_chat_fits_beside` finds room: the job's files x 1.05 + 1 GiB,
measured with both in VRAM. After Chat's first image, Auto context leaves that room at
the next load if 8K of context, and twice what the chat holds, still fit (gpt-oss 20B
on 24 GB: 30K). Larger models (Qwen4, Muse, Inkling) unload for images and load back
once. The console says "stays loaded" or "unloads meanwhile", `image_room_mib`, and
what changed when a model is reloaded.

**Any card.** Nothing is sized for one GPU: context, room for images or voice, and what
stays loaded follow the free VRAM at that moment (`resource_monitor.sample`: Windows'
GPU counters; on Linux the driver's free memory, with nvidia-smi or the kernel's
per-process counters). To try a smaller card, hold VRAM in another process that keeps
using it; Windows moves idle memory to RAM.

**Video and 3D from Chat.** A 3D model that needs a picture uses this chat's. Without
one, Chat draws the subject on a plain background first and builds the model from it.
The review picture carries a note for the reviewer (`media_review.note`), such as "shapes
only, no textures". A video uses the model's own size and its Turbo LoRA when installed,
and the chat model can ask for a length in seconds. Media switched on without a model that makes them are named to the
chat model, so it says so.

## Voice chat

**On the GPU beside chat.** `voice._backend` picks from the free VRAM: recognition and
voice both loaded (2.3 GB, about 0.5 s each), one at a time (1-2 s each), else the CPU
(about 10 s to recognise a sentence). While voice is in use, and 10 minutes after, Auto
context leaves that room when 8K still fits; a chat model already filling the card is
loaded again once. Chat turns keep the voice server running.

Voice needs audio.cpp (Models → Download → Audio → audio.cpp). The microphone is in the message box;
**Read replies aloud**, **Start a voice conversation (hands-free)** and **Voice settings** are under **More
options** (the three dots) beside it. While Chat listens, reads aloud or holds a voice conversation, the
line above the message box has a button to the same **Voice settings**; **Chat settings** ends with a line that
opens them too. The panel has three parts:

- **Reading aloud:** **Read replies aloud**, **Voice model**, **Voice**, **Speaking speed** (0.5 to 2, played faster or
  slower at the same pitch, with any model) and **Try the voice**, which says a sentence with these choices.
- **Speaking to Chat:** **Speech recognition** and **Spoken language**.
- **Voice conversation:** starts and ends it.

The model lists show installed models and recommended ones to download, each with its languages, size and VRAM;
picking one that is not installed downloads it and selects it. Changes made during a voice conversation count from
the next recording or reply.

- **Microphone:** click to record, click again: the words go into the message box.
- **Read replies aloud:** reads each reply aloud, part by part (the next part is made while
  one plays). Code, images, the image prompt above a picture and job markers are
  skipped. Each reply also has **Read aloud**.
- **Voice conversation:** hands-free. A pause of about 1.3 s sends what was said;
  the reply is read aloud, then Chat listens again. **End** stops it.

**Languages.** Spoken language **Auto** takes any language and several in one
message ("Сделай мне картинку with neon lights, і додай дощу"). Recognition Auto
prefers MOSS Transcribe Diarize (1.1 GB, finds the language itself, 50+
languages). audio.cpp's Whisper needs the language named: without one it treated
all speech as English and translated it, so RF names the chosen main language,
else the app's. A reply is split into runs of one language: by script (Cyrillic,
kana, Han, Hangul, Latin), Ukrainian by і ї є ґ and common words (мені/мне),
Latin languages by their letters and common words, sentence by sentence. Each run
is read by an installed voice model that speaks it: Supertonic 3 (298 MB, 31
languages, 14 of the app's, voices F1-F5 and M1-M5) first, Kokoro for Chinese.
If a model fails on a part, the next one that lists the language reads it
(Kokoro's GGUF here lacks Japanese). Voice **Female**/**Male** picks a voice of
each language; a named voice is that model's own. Parts are joined into one clip
without the silence each model pads them with.

**Where it runs.** On the GPU (audio.cpp's Vulkan build here; ROCm or CUDA
builds where installed) when the free VRAM holds the model with 1 GB to spare,
else on the CPU, so the chat model is never pushed to shared memory. RX 7900 XTX,
warm: MOSS 0.5 s for an 8 s mixed clip, Supertonic 0.2 s per sentence; CPU:
10 s and 1.1 s. A light recognition model is used on a CPU only for a main
language it lists. SenseVoice-Small (audio.cpp port) is not used by Auto: English
came out right, Russian as nonsense on GPU and CPU.

Routes: `GET /api/v1/chat/voice` (status and the models the pickers offer),
`POST /api/v1/chat/voice/transcribe?language=&fallback=&model=` (the body is the
audio file), `POST /api/v1/chat/voice/speak` (`{text, language, model, voice}`,
returns WAV and an `X-RF-Voice` header naming each part's model, language, voice
and backend). A running audio.cpp job makes them wait with 409 rather than stop it.

## Local text attachments

Click **Attach document** in the message box and choose a `.txt`, `.md`, `.csv`, `.json`, `.pdf` or `.docx` file.
A message can carry up to four: PDF and DOCX up to 64 MB each, text files up to 256 KiB. They are listed at the top of the
message box and stay for your next questions until you remove them with ✕. **Send** waits until a file is ready. Guest users have no Chat.

**PDF pages.** Chat finds the page your question is about: the page number you name ("on page 44"), else the
rarest words in it (a part number, a table's title), else the best passages. A chat model that can see pictures gets
up to two such pages as pictures (one when its context is under 16,384 tokens) together with their text, so it can
read tables, drawings and scanned pages. A model without vision gets only the text, and a scanned PDF then returns a
message asking for a model that sees. A PDF can have up to 1,000 pages. One that asks for a password
opens in Chat after you type it: RF reads a copy without it from its upload cache, deleted after a day at the next start or the next protected PDF, and does not keep the password. When the question names a
part (R4706) or a title, the model gets a close-up of that place, alone when the context is under 16,384 tokens. A
follow-up stays on the same page. For these questions Chat reads with a low temperature, no repeat penalty and,
while **Reasoning** is Auto, limited thinking.

Printed values and tables come out well with a capable model (tried: Qwen4 35B). Following a long line across a dense
drawing is less certain: on one schematic a second wire was right in about half the tries. Check such an answer on the
page; small models make more mistakes.

DOCX reads visible body/table text, ignoring field instructions,
links, embedded objects and macros. Layout, headers, footnotes and pagination are
not reconstructed. Extraction never follows URLs or file references. A corrupt,
empty or resource-heavy file returns an error. Parsing is isolated
and bounded; [the document contract](integrations/document-ingestion.md) records
the exact parser, limits and dependency preparation.

Chat looks for relevant excerpts in
each attached file and lists the source ID, filename and line range of the passages
supplied to the model. Markdown section headings can help the model interpret
those passages. Chat reads CSV and JSON as literal text: formulas, schemas, file paths and URLs stay text. Large files
and long conversations may leave some excerpts out.
Check the listed lines when you need to confirm a claim.
For PDFs, source entries also identify the actual page; their line numbers refer
to extracted text including generated page markers. DOCX line numbers refer to
extracted paragraphs and table text, rather than a Word page layout.

**Stop** ends the reply. A reply that uses documents cannot make images or call other tools.

Chat reads a long document with a search model (see [Document search models](#document-search-models)); the first one
downloads once. The first question about a long document takes longest: a processor reads some 10 to 60 passages a
second, a graphics card with free memory far more. After 20 seconds Chat answers with what it has read, the passages
with your question's words first, says how much that was, and reads on at your next question. A short document (up to
about 6 KB of text) goes to the model whole. Uploaded documents stay on this PC.

### Chat API attachments

Clients of `POST /v1/chat/completions` can send an optional `rf_attachments`
array. Each entry contains a plain supported `name` and standard base64 `data`
for the file's bytes. Text files must be UTF-8; PDF and DOCX use the same bounded
extraction as Chat. For example:

```json
{
  "model": "chat/default",
  "messages": [{ "role": "user", "content": "What does the note say?" }],
  "rf_attachments": [{ "name": "note.txt", "data": "SGVsbG8u" }]
}
```

Send one to four files: PDF and DOCX up to 64 MB each, text files up to 256 KiB. The
last message must be a user message containing text. It can also carry the
usual inline `image_url` parts for a vision-capable model. A vision model
installed for chat answers to both its `chat/` ID and the `vision/` ID that
`/v1/models` also lists for it. Send the files with
each request that needs them. Remote URLs and filesystem references
are unsupported in this field. The endpoint uses the configured API bearer key.

A successful JSON completion includes a top-level `rf_attachment_sources`
array. With `"stream": true`, the first JSON SSE chunk carries that field and
the stream still ends with `data: [DONE]`. Each entry gives the source ID,
filename, and inclusive one-based start/end lines, for example
`{"id":"D1","name":"note.txt","start":1,"end":1}`. An empty array means that
no excerpts fit or met retrieval criteria. Source IDs follow upload order and
belong to that request. PDF references additionally include an integer `page`.
Requests that omit `rf_attachments` keep the existing
response shape.

Grounded requests reject active tool definitions and forced tool choices. The
server suppresses tool-shaped native output for those requests. The same local
Search model, excerpt limits and offline behavior apply as in Chat.
The application releases each request's document bytes and shortlisted passages
when the job completes, fails or is cancelled.

## Implementation and ownership

Local inventory reads only the scalar GGUF role fields needed by the picker.
The bounded header reader skips vocabulary arrays and never maps tensor data.
Source discovery uses the same reader for its selected source fields. Results
remain cached by file identity, so replacement files are inspected again.

After loading, the active-model status reports the initialized runtime, backend
and any fallback reason. Installing a Vulkan build alone does not prove GPU
availability. On WSL, the host's AMD GPU can be available to ROCm while Vulkan
exposes no GPU. Native llama.cpp Auto attempts the matching vendor build before
falling back to CPU when Vulkan cannot initialize a device.
Cached server binaries with missing GPU dependencies receive one acquisition
attempt before CPU fallback. The active status also retains the native backend's
selection explanation. Device execution errors still stop the load explicitly.

`features/chat/model_preparation.py` captures immutable catalogue tuples,
canonical destinations, projector choices and settings before admission. Its
session state keeps selection revision, download subscriptions and active model
separate. `/api/v1/chat/*` and `/api/v1/ws` handle downloads, loading, and
messages via explicit REST and WebSocket events; cancellation and selection callbacks
never grant extra compute admission. Only the application worker admits compute.
GPU concurrency.

Explicit Chat loads enter the existing I/O preparation lane even when weights
are already present. `chat/sampling_sources.py` inspects bounded scalar GGUF
source fields and reuses the shared signature-bound weight-hash cache and trusted
Hugging Face exact-content resolver. At most four repository hints are examined;
only HTTPS Hugging Face repository identifiers reach that resolver. No card,
template, workflow or remote code is executed. Publisher advice comes from the
packaged profile, not arbitrary fetched numeric configuration. A new quantization
may reuse a profile only at its reviewed immutable artifact-repository revision
with matching architecture; runtime and reasoning admission remain independent.

Positive source observations expire after a day, negative observations after
five minutes. Explicit refresh bypasses online TTLs; offline mode keeps current
cached evidence, including on forced refresh. Failed lookup retains current
evidence, and replacing the file invalidates it. Missing, malformed or conflicting
source evidence leaves native runtime defaults and explicit overrides usable.
Preparation failure never unloads an active model. Source changes take effect
for sampling after explicit Load; ordinary inference does not refresh metadata,
hash weights or adopt another selected candidate's advice.

`model_profiles.compose_sampling` supplies both actual client parameters and
effective-field provenance. Active UI status uses the initialized client snapshot;
selected-source details use the separate read-only cache. The optional source refresh
queue owns no compute and holds the normal artifact read lease. Refreshes take an
exclusive lease on that model's metadata cache, so a late failed lookup cannot erase a
successful concurrent result; other models' caches remain independent. These fixtures
are never loaded as language models.

`app/async_worker.py::add_task` captures Chat dependencies before appending to
the worker buffer. Missing model and selected reviewer/projector
files are prepared through `core/preparation.py`. The bounded continuation pool
in `app/preparation_admission.py` defaults to two I/O waiters and eight bounded
preparation jobs. Ready local requests bypass this pool, so blocked transfers do not occupy
compute. No per-request unbounded threads are started.

### Document search models

**Settings → Hardware & Runtime → Chat → Documents and RAG → Embedding model** chooses the model that finds passages.
All of these know many languages, so you can ask in one language about a document in another.

| Model                 | Download | Licence    | Good for                                                            |
| --------------------- | -------- | ---------- | ------------------------------------------------------------------- |
| EmbeddingGemma 2      | 296 MB   | Apache-2.0 | The default: small and exact, 100+ languages                        |
| BGE-M3                | 417 MB   | MIT        | 100+ languages, slightly better in German and Russian               |
| Qwen3 Embedding 0.6B  | 610 MB   | Apache-2.0 | 100+ languages and program code                                     |
| Granite Embedding 97M | 110 MB   | Apache-2.0 | Smallest and fastest, 52 languages                                  |
| Qwen3 Embedding 4B    | 2.3 GB   | Apache-2.0 | Largest, for a graphics card with room to spare (not measured here) |

- **Auto** takes the first of these you have, in this order, and downloads EmbeddingGemma 2 when you have none.
- **Your own file:** put an embedding GGUF into `models/chat/llm` or `models/chat/rag_embeddings`. RF recognises it by
  its header (`pooling_type`, or an encoder architecture), lists it as **Your own file** and hides it from the chat models.
- The older MiniLM models (run by txtai) stay in the list when you have or chose one. Auto uses them only offline.
- An ordinary chat model is not offered: it is trained to continue text, not to place a question near its answer. LFM3
  1.7B found the right passage in 52 of 100 English and 31 of 100 Russian questions.
- After a change, Chat reads the document again: vectors of two models are never compared.
- **Search documents on the processor only** keeps the graphics card out of it. Otherwise the card is used when it has
  1.2 times the model's size, 0.5 GB and the usual reserve free beside what is loaded, and no game runs.

Right passage among the first four, of 100 questions per row (XQuAD; Ukrainian: Belebele), about 300 passages. The
MiniLM column is its search over the 12 passages with most words in common:

| Question → document | MiniLM-L6 | Granite 97M | EmbeddingGemma 2 | BGE-M3 | Qwen3 0.6B |
| ------------------- | --------- | ----------- | ---------------- | ------ | ---------- |
| English             | 92        | 97          | 96               | 96     | 99         |
| German              | 77        | 94          | 96               | 98     | 96         |
| Russian             | 61        | 93          | 95               | 97     | 96         |
| Ukrainian           | 43        | 91          | 95               | 97     | 97         |
| Russian → English   | 20        | 88          | 96               | 97     | 99         |
| German → English    | 45        | 93          | 94               | 97     | 97         |

**How it works.** `features/chat/embedding_models.py` holds the choice, the user's files and each model's prefixes;
`resources/model_catalogue/manifests/rag_embedding_models.json` pins file, revision, SHA256, pooling, prefixes and the
lowest score that counts. `features/chat/rag_preparation.py` captures the model with the request and prepares it in the
I/O lane. `backends/llama/embedding_server.py` starts a second `llama-server` with `--embedding`, from the build Chat
uses, and ends it after two idle minutes, or at once when it ran on the card. `features/chat/embedding_index.py` puts
the prefixes on, compares the vectors and keeps those of passages already read in memory, under a hash of text and
model, until the chat model unloads. It writes no text or vectors to disk.

To add a model, take prefixes and pooling from its model card, check its architecture in llama.cpp's
`src/llama-arch.cpp` at the pinned tag, and add it to the manifest, `LLAMA_EMBEDDING_MODELS` and, for the user's own
copies, `_PREFIXES`. Offer no gated files.

The txtai models need all their files at the pinned revision; complete Hugging Face snapshots are reused read-only.
Offline requests use complete local files or fail before compute. Any change of the model, its prefixes or its file
makes a new index.

Actual embedding-model loading, indexing and queries remain with the owning
Chat compute stage.
Failed or cancelled index construction closes the candidate and preserves the
previous completed index; replacement/context removal/Chat unload release its
owned index and file leases.

`features/chat/{attachments,attachment_retrieval}.py` owns document capture
for Chat requests over `/api/v1/media/upload` and `/api/v1/chat/completions`.
A session/owner capability governs upload visibility and access. The
memory-only store retains at most 64 tab entries and expires entries after an
hour of inactivity when the store is accessed. Removing a file or resetting the
conversation invalidates the captured revision and signals its queued or running
jobs. Active replies recheck ownership and revision before publishing results.

The existing I/O preparation lane cuts the files into 360-character passages and
orders them by the question's rarest words, then spread over the document. Chat
compute reads them with the captured search model (a MiniLM model reads at most 12
per file) and ranks them. Up to four relevant excerpts are added to a copy of the
current user turn. The byte budget caps added context at an eighth of the running
context window, between 2,048 and 4,096 bytes, and at one quarter of it, with additional
headroom for existing messages, output and active vision inputs. The source
panel uses server-derived metadata and displays only excerpts admitted to the
model context.

`app/api_runtime.py::chat` captures the model/projector request and the API's
inline sources before submission. Attachment requests use the I/O preparation
lane before pipeline selection. Retrieval runs under the Chat compute owner and
appends excerpts to a private copy of the final user turn. API cancellation
detaches the job's preparation subscriptions and clears its corpus and passages
when the job releases its slot.

`llama_pipeline.py` loads captured paths/settings and retains process-local read
leases while those files belong to its loaded runtime. Import and deletion in
`llama_models.py` take exclusive publication leases. Replacement releases leases
for artifacts no longer loaded; a validation failure before replacement retains
the prior runtime's leases. External programs do not participate in these locks.
The existing loader still verifies GGUF architecture, registered content identity,
projector pairing and file signatures. Native device and CPU policy remains with
the llama.cpp integration.

## Validation and remaining lifecycle work

Run the focused CPU checks with the project interpreter:

```powershell
venv\Scripts\python.exe tools/check_cpu.py
```

The deterministic fixtures hold a small fake transfer while the real message
validator and reply callback use active B, fence stale completion, cancel or fail
preparation, check immutable paths/settings and exercise known/unknown progress.
They establish source/CPU behavior, not real-model, browser or GPU qualification.

This integration covers Chat weights, explicit/automatic projectors, selected
reviewers and the document search model. The scoped
worker lifecycle is implemented separately in `app/resource_lifecycle.py`; this
does not qualify every implicit first-use acquisition in caption, ControlNet,
geometry or upscale features. Their topic guides and acceptance evidence retain
those boundaries. Browser, real-model semantics, allocation, performance and
physical concurrency acceptance remain separate from these CPU contracts.
