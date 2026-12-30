# Image captioning

Image-upload captioning is owned by
`ruinedfooocus/features/image_processing/interrogate.py`. Florence and BrainBLIP
use Transformers; CLIP interrogation uses clip-interrogator and its low-VRAM
configuration. Calls enter the shared image compute lane so model placement and
generation do not race. `caption_runtime.py` reserves native device memory,
releases models to CPU afterward and retries GPU out-of-memory failures on CPU.

CLIP's precomputed artist, flavor and other text-vector tables belong in
`cache/clip-interrogator`, under the configured app cache root. They are not text
encoder weights and must not be written into `models/images/text_encoders`. Actual model
weights continue to use their native Hugging Face cache: `caption_downloads.py` fetches
Florence, BrainBLIP and the anime tagger before the job enters the image lane, so pictures do
not wait for a download, and the panel shows its progress with a Stop button
(`/api/v1/prompting/caption-download`). CLIP interrogation downloads its own models. Existing files in an old
model folder are not automatically moved or deleted by a source update.

**Anime tagger.** `anime_tagger.py` runs the PixAI tagger v0.9 ONNX export
(`deepghs/pixai-tagger-v0.9-onnx`, revision `d8cf666`, 1.27 GB, downloaded once
into the Hugging Face cache) through `onnx_session.py`: on the graphics
card (AMD, NVIDIA or Intel, `onnxruntime-ep-webgpu`) when the model and 3 GB more fit into
free VRAM, else on the CPU, with the same result. The memory is freed before the next job. It
returns Danbooru general tags and about 3,700 recognized characters with their
series, using the model's own thresholds (general 0.3, character 0.85). Prompts
start with count tags, then character and series, then appearance and scene tags.
Underscores become spaces and parentheses are escaped so `virtuosa_(arknights)`
is not read as prompt weighting. Choose **Anime tagger** directly, or keep
**Auto**: with the Tags style Auto returns the tagger's tags; with prose styles it
asks the Vision LLM (or Florence-2) and names any recognized character. When the
tagger cannot run, for example offline before its first download, Auto logs a
warning and describes the image without it. Images above the 16.7 MP limit are
scaled down before description instead of being refused.

**Images → Prompt tools → Image to prompt** shows **Recognize anime characters** (on by
default). With it off, only the **Anime tagger** engine and Auto's tag style run the tagger.

**Anime prose.** Florence-2 invents objects in anime art, so Auto prefers an installed vision
model for images the tagger sees as anime. It tells that model the recognized character and
up to 20 confident tags (score 0.5 or more, without count or series-specific tags), so the
model names props it would otherwise guess. Vision models are under **Models → Download →
Chat**; a **Vision model** you choose always wins.

Real Florence, BrainBLIP and CLIP caption inference was also verified on Ubuntu Python
3.14 and Debian Python 3.13 with ROCm 10.1 on RX 7900 XTX. Captions remain model
predictions and can omit details; runtime success does not certify accuracy.
