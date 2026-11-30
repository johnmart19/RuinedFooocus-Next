# Image captioning

Image-upload captioning is owned by
`ruinedfooocus/features/image_processing/interrogate.py`. Florence and BrainBLIP
use Transformers; CLIP interrogation uses clip-interrogator and its low-VRAM
configuration. Calls enter the shared image compute lane so model placement and
generation do not race. `caption_runtime.py` reserves native device memory,
releases models to CPU afterward and retries GPU out-of-memory failures on CPU.

CLIP's precomputed artist, flavor and other text-vector tables belong in
`cache/clip-interrogator`, under the configured app cache root. They are not text
encoder weights and must not be written into `models/text_encoders`. Actual model
weights continue to use their native Hugging Face cache. Existing files in an old
model folder are not automatically moved or deleted by a source update.

**Anime tagger.** `anime_tagger.py` runs the PixAI tagger v0.9 ONNX export
(`deepghs/pixai-tagger-v0.9-onnx`, revision `d8cf666`, 1.27 GB, downloaded once
into the Hugging Face cache) with CPU onnxruntime on Windows, WSL and Linux. It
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

The Describe panel shows **Recognize anime characters** (saved as
`describe_anime_tagger`, on by default) for Auto, Vision LLM and Florence-2. With it
off, those engines never run the tagger. The **Anime tagger** engine always tags.

**Anime prose.** Florence-2 invents objects in anime art (it called a cello bow a
trident). For prose styles, the panel offers **Get anime vision model**: JoyCaption
Beta One (Llama 3.1 8B LLaVA, Q4_K plus its F16 projector, 5.8 GB, pinned in
`model_catalogue/llm_vision.json` with size and SHA-256). It downloads through the
app's verified downloader with progress and is hidden once installed. Auto prefers
it for images the tagger sees as anime and tells it the recognized character
plus up to 20 confident tags (score 0.5 or more, without count or series-specific
tags), so it names props it would otherwise guess: on the Arknights test image it
called a cello "a mechanical weapon" until the tags were added.
An explicit Vision model choice always wins.

Run `python tools/check_cpu.py test_caption_runtime.py test_anime_tagger.py test_anime_vision_ui.py` with the checkout's
interpreter for device routing, cache location, release and recovery checks.
Real Florence, BrainBLIP and CLIP caption inference was also verified on Ubuntu
Python 3.14 and Debian Python 3.13 with ROCm 10.1 on RX 7900 XTX. Captions remain
model predictions and can omit details; runtime success does not certify accuracy.
