# API, MCP and Chat tools: reference for agents

RuinedFooocus (RF) offers the same actions to three kinds of callers:

- **Outside agents and programs over MCP** (Claude Desktop, Claude Code, other MCP
  clients) at `/mcp`.
- **Programs over HTTP**: the OpenAI-compatible API at `/v1` and an OpenAPI tool
  server at `/tools` (Open WebUI and similar).
- **The local Chat model** inside RF, which calls tools itself.

**Settings → API & Security → Tools for Chat, MCP and the API (list)** shows every action and its name in each of
them. This page describes how to call them correctly.

## Turning it on and connecting

1. **Settings → API & Security → Server & network:** turn on the
   OpenAI-compatible API, or the MCP server, which turns the API on too. Both apply after a restart, which
   the page offers. For a single run, use `--api --mcp`.
2. **Who may call:**
   - With no API key, only this computer may call `/v1`, `/tools` and `/mcp`.
   - Once any key exists, every caller must send `Authorization: Bearer <key>`,
     and deleting the last key closes them to other computers again at once.
   - Create one key per program under **API keys**. Each is shown once and stored
     only as a hash.
3. **Addresses:** the page lists them, for example `http://127.0.0.1:7860`. Other
   computers also need **Allow other devices on your network**, which requires
   sign-in with an owner account and an API key.

MCP clients, for example in a project's `.mcp.json` (Claude Code and others):

```json
{
  "mcpServers": {
    "ruinedfooocus": {
      "type": "http",
      "url": "http://127.0.0.1:7860/mcp",
      "headers": { "Authorization": "Bearer <key>" }
    }
  }
}
```

```powershell
claude mcp add --transport http ruinedfooocus http://127.0.0.1:7860/mcp --header "Authorization: Bearer <key>"
```

The header can be left out on this computer while no key exists.

## MCP

- **Protocol:** JSON-RPC 2.0 over Streamable HTTP, `POST /mcp` only.
- **Methods:** `initialize`, `ping`, `tools/list` and `tools/call`.
- **On connect:** `initialize` returns `instructions`, a short guide to using
  these tools.
- **Errors:** a failed call returns `isError: true` with the reason as text.
- **Jobs:** RF runs one job at a time, so call tools one after another.

| Tool                  | Inputs                                                                                                                                                                                                                                                                                                                | Returns                                                                                                                                                                                                                                                                                                                |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `list_models`         | none                                                                                                                                                                                                                                                                                                                  | Model ids grouped by type (`image`, `chat`, `vision`, `upscaler`), compact JSON. Ids not on disk yet are in a `<type> (downloads on first use)` group; RF fetches them the first time a request names them, when online. `/v1/models` marks them `installed: false`. `image families` gives each image model's family. |
| `generation_settings` | none                                                                                                                                                                                                                                                                                                                  | What `generate_image` accepts, each image model's sizes (`WIDTHxHEIGHT`), how to write its prompt (tags or sentences), and the first 60 LoRAs.                                                                                                                                                                         |
| `generate_image`      | `prompt` (required), `model` (an `image/` id), `size` (`WIDTHxHEIGHT`), `negative_prompt`, `seed`, `steps`, `cfg`, `loras`                                                                                                                                                                                            | The image (PNG, JPEG or WebP data).                                                                                                                                                                                                                                                                                    |
| `edit_image`          | `prompt` and `image_base64` (required), `model`                                                                                                                                                                                                                                                                       | The edited image.                                                                                                                                                                                                                                                                                                      |
| `upscale_image`       | `model` (an `upscaler/` id) and `image_base64` (required)                                                                                                                                                                                                                                                             | The upscaled image.                                                                                                                                                                                                                                                                                                    |
| `review_image`        | `model` (a `vision/` id) and `image_base64` (required), `prompt` (what to look for)                                                                                                                                                                                                                                   | Text describing the picture or its issues.                                                                                                                                                                                                                                                                             |
| `process_image`       | `operation` (`upscale`, `remove_background` or `restore`) and `image_base64` (required), `model` (else the first installed; with no upscaler installed, RealESRGAN x2, downloaded on first use)                                                                                                                       | The processed image (PNG; a background removal keeps transparency). Runs as the Editor does; no Chat model is needed.                                                                                                                                                                                                  |
| `list_media_models`   | none                                                                                                                                                                                                                                                                                                                  | Installed video, 3D and audio models, with what each needs (a prompt, a picture, or both), languages, and the dialogue format and voices of speech models.                                                                                                                                                             |
| `generate_video`      | `model` (required), `prompt`, `image_base64`                                                                                                                                                                                                                                                                          | Waits for the job (up to an hour). Returns the result's file name; the file is saved in RF's outputs.                                                                                                                                                                                                                  |
| `generate_3d`         | `model` (required), `prompt`, `image_base64`                                                                                                                                                                                                                                                                          | Same as `generate_video`: the result's file name after the job.                                                                                                                                                                                                                                                        |
| `generate_audio`      | `model` (required), `prompt` (for speech: the exact words), `speakers` (one preset voice per speaker, for dialogue models), `language` (speech models that list Languages, e.g. `English`), `voice` (voice-design models: describe the voice), `lyrics` (songs: the words to sing; `prompt` then describes the sound) | The result's file name, and the audio as data.                                                                                                                                                                                                                                                                         |

`generate_video`, `generate_3d` and `generate_audio` appear only when a model for
that medium is installed. Their `model` input lists the installed models with
their needs. An input a tool does not have is refused, with the list of those it takes.

**Pictures** are sent as `image_base64`: PNG or JPEG, at most
32 MB of base64 (28 MB for `edit_image`, `upscale_image` and `review_image`). RF never
reads files from the caller's disk, and never substitutes another image: a model
that needs a picture refuses a call without one. A picture sent to a video, 3D or
audio tool is deleted after the job.
Each video, 3D or audio result comes with its name and a download link that works for a day.

**Token budget:** `list_models` returns about 900 tokens and
`generation_settings` about 450 (both grow with the installed models). The full
detail (samplers, styles, LoRAs, guidance fields) is at `GET /v1/capabilities`.

## OpenAI-compatible API (`/v1`)

Interactive documentation is at `/v1/docs`, and the schema at `/v1/openapi.json`.

| Route                                   | What it does                                                                                                                                                                                                                                             |
| --------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET /v1/models`, `GET /v1/models/{id}` | Models by id and type, OpenAI-style.                                                                                                                                                                                                                     |
| `GET /v1/capabilities`                  | Full generation settings: samplers, schedulers, styles, LoRAs, each model's sizes and options.                                                                                                                                                           |
| `POST /v1/chat/completions`             | Chat with an installed chat model. Streaming is supported. Your `tools` are passed to the model, and `tool_calls` come back for you to run. `rf_attachments` (a list of `name` and base64 `data`) adds text, PDF or DOCX files to the last user message. |
| `POST /v1/images/generations`           | Make images (`prompt`, `model`, `size`, `n`, `response_format` `url` or `b64_json`).                                                                                                                                                                     |
| `POST /v1/images/edits`                 | Edit with JSON `images: [{image_url}]` (a data URL or an earlier result URL; the first is edited, up to 15 more are references) and `prompt`, or as a multipart upload. `mask` is a PNG of the same size whose transparent part is repainted.            |
| `POST /v1/images/upscale`               | Upscale `input_image` with an upscaler `model`.                                                                                                                                                                                                          |
| `POST /v1/images/review`                | A vision model looks at `input_image`.                                                                                                                                                                                                                   |
| `POST /v1/images/histogram`             | A histogram of `input_image`.                                                                                                                                                                                                                            |
| `POST /v1/rf/image-tools`               | The image tools as Chat calls them: needs a chat model that can use tools, and a tool `call`. For a plain utility use `/v1/rf/tools/process_image`.                                                                                                      |
| `GET /v1/rf/workflows?model=image/...`  | The ComfyUI workflows RF can run for an image model, with their options.                                                                                                                                                                                 |
| `/v1/rf/editor/sessions...`             | Editor sessions for multi-step editing: open one with `input_image`, read it, `undo` and `redo`.                                                                                                                                                         |
| `GET /v1/rf/tools`                      | Every MCP tool with its input schema.                                                                                                                                                                                                                    |
| `POST /v1/rf/tools/{name}`              | Run one MCP tool with a JSON body of its inputs; returns `{"content": [...]}` as MCP does. Video, 3D and audio jobs wait for the result.                                                                                                                 |

**Result URLs:** `response_format: "url"` returns `/v1/images/<token>` addresses.
These work without a key and expire after 24 hours, or when RF restarts. RF keeps the newest 256.

**OpenAI clients:** `quality`, `style`, `moderation` and similar fields of OpenAI's image API
are accepted and have no effect. Pictures come as PNG, also when `jpeg` or `webp` is asked for;
`output_format` also takes `exr` and `avif`. `background: "transparent"` and `stream: true` are
refused for pictures: remove the background with `process_image` afterwards. `n` is at most 4,
and a request may take 30 minutes, waiting included. A job that failed or that you stopped
in RF answers with `x-should-retry: false`, so the client does not start it again.

**Video, 3D and audio:** `POST /v1/rf/tools/generate_video` (or `generate_3d`,
`generate_audio`, `list_media_models`) runs the same tool as MCP, with the same
inputs; audio comes back as base64 data in `content`.

## The app's own API (`/api/v1`)

The app's pages use this API, and programs on this computer can too. Its schema is at
`/api/openapi.json`, with documentation at `/api/docs`. It can change between versions; `/v1`
is the stable one.

**Editing a picture:**

1. `POST /api/v1/media/upload` with the file, then `POST /api/v1/editor/sessions` with
   `{"source": "upload", "path": "<the uploaded path>"}`.
2. `POST /api/v1/editor/sessions/{session_id}/run` with `action`, `prompt`, `checkpoint` and
   `strength` (above 0, at most 1). The actions:
   - `edit` (an instruction, or image to image where a model has no edit workflow), `inpaint`,
     `outpaint` (`options`: `left`, `right`, `top`, `bottom`, `feather`), `template` (`options`:
     `template`, a ComfyUI workflow's name);
   - `upscale` (`tool_resource`: the upscale model), `restore-seedvr2`, `rembg` (cut out),
     `generate-background`, `detect`, `segment`, `depth-map`;
   - `adjust-image`, `image-transform`, `image-color`, `image-mask`, `compose`,
     `image-composite`, `image-grid`.

   For `"action": "inpaint"` add `mask_data`, a PNG as a data URL: white, or its
   opaque part, is repainted. A small area is repainted on an enlarged cutout by itself.
   `options` takes `inpaint_denoise` (instead of `strength`) and `inpaint_mask_grow` in pixels.

The call answers when the picture is done, which can take minutes. If your program stops
waiting, the job goes on: `GET /api/v1/generation/jobs` lists it with `"origin": "editor"`, its
progress and, when done, the files. `POST /api/v1/generation/jobs/{job_id}/cancel` ends it; the
waiting call then answers 409.

**Defaults:** `PUT /api/v1/generation/defaults` takes `{"values": {...}}`; reading and saving
both answer with `defaults`.

## Tool server (`/tools`)

An OpenAPI tool server for clients that load tools from a schema:
`/tools/openapi.json`, with documentation at `/tools/docs`. It offers
`available_models`, `generation_settings`, `image_generation`, `image_upscale`
and `image_review`, with the same rules and keys as `/v1`.

## The local Chat model's tools

Inside RF, the Chat model itself calls tools.

**When it has them:**

- Its own chat template must take tools and write tool calls: Qwen 3, 3.5 and
  3-VL, Gemma 4, Ministral 3, GPT-OSS, Llama 3.1, Granite, InternVL, MiniCPM-V,
  Ling and others. Not Gemma 3, Mistral Small 3.1 or phi-4, whose templates take
  no tools.
- A custom `--chat-template` turns them off.
- On each turn the backend console says whether image tools are on and, if not,
  why (`[Chat] Image tools: ...`).

**Which tools:**

- `generate_image` (with the Images page's current settings; the model may name another
  installed image model, and ask for up to 4 pictures);
- `edit_image` and `process_image` when an image is selected;
- `inspect_image` with a vision reviewer;
- `propose_create_prompt` when prompt updates are allowed;
- `generate_video`, `generate_3d` and `generate_audio` for the media switched on
  in Chat.

**Permissions:**

- `image_tool_mode` **text** offers no image tools; **run** makes images; **preview**
  drafts only (Chat's **Draft only** sends `update_create_prompt` instead, so the reply
  carries an applicable `prompt_proposal`).
- `media_tools` lists the video, 3D and audio tools to offer, each on its own, with or
  without images.

**One tool call per turn.** After an image, the model reviews it when **Review** is on:

- A model with a vision projector sees the image.
- A text-only model gets the Vision fallback model's description.
- It says in a sentence or two whether the image matches, with thinking off and at most 400
  tokens. When it does not match, RF makes it again with a better prompt, up to **Review rounds**
  times (0 to 3, 2 by default; Settings → Hardware & Runtime → Chat).

**A model's own picture reader** (vision projector): `GET /api/v1/chat/reader?model=` tells
its `state` (`installed`, `available`, `none` or `unknown`), its file and size, and the
installed `helper` that would describe pictures instead; `POST /api/v1/chat/reader/download`
with `{"model": ...}` downloads it. `own_reader: false` in a completion or load request
never downloads it on the way; the default does.

**Token cost per turn** (measured with Qwen3.5-9B):

- The rules for the offered tools are about 360 tokens. Edit, inspect and prompt
  rules are added only when those tools are offered.
- The video, 3D and audio tools are roughly 300 tokens of rules plus about 100
  per installed model.
- A first turn with all tools was about 2,100 prompt tokens.
- The review was about 1,700 prompt tokens with the image, and about 20 generated.

**Message format across model families:**

- RF replays an earlier image action as an assistant tool call (empty content,
  not null) followed by a `tool` result. Tool-capable templates accept this.
- The review uses plain user and assistant turns, which every family's template
  takes, including Gemma 3, Mistral Small and phi-4, which refuse a `tool` role.

## Media files: conversion, soundtrack, 3D export, freeing the GPU

The app's own routes (`/api/v1`, signed in or with the session token). `path` is a
file inside RF's media folders; a guest may use only its own files and may then open
what it converted. Results go to the cache's `conversions` folder for a day; the
response's `url` serves the file.

| Route                                            | Request                                                                  | Response                                                                                                                                                                  |
| ------------------------------------------------ | ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET /api/v1/media/convert-formats?path=`        |                                                                          | `{"formats": ["mkv", "mp3", ...]}`                                                                                                                                        |
| `POST /api/v1/media/convert`                     | `{"path", "format"}`                                                     | `{"path", "url", "filename"}`                                                                                                                                             |
| `POST /api/v1/media/extract-audio`               | `{"path", "format": "wav"}` (`wav`, `mp3`, `flac`, `ogg`, `opus`, `m4a`) | `{"path", "url", "filename", "format"}`; 400 when the video has no sound                                                                                                  |
| `GET /api/v1/media/mesh-export-formats?path=`    |                                                                          | `{"formats": [{"format", "label", "extension", "textures", "apps"}]}`: `glb`, `gltf`, `obj`, `stl`, `ply` for a GLB; `obj`, `stl`, `ply` for a glTF; none for other files |
| `POST /api/v1/media/mesh-export`                 | `{"path", "format"}`                                                     | `{"path", "url", "filename", "format", "textures": [names in the ZIP], "warnings": [text]}`                                                                               |
| `POST /api/v1/maintenance/unload-models` (owner) |                                                                          | `{"unloaded": ["chat", "audio.cpp", "comfy", "auxiliary"]}` (what was loaded) and `gpu_memory` in GB; 409 while a job runs, is paused or waits                            |

`gltf` and `obj` are ZIP files (`<name>-gltf.zip`, `<name>-obj.zip`).

## Who may do what

|                           | Owner (this computer, or signed in) | Guest account                    | API / MCP key               |
| ------------------------- | ----------------------------------- | -------------------------------- | --------------------------- |
| Images                    | yes                                 | yes, in the browser              | yes                         |
| Video, 3D, audio          | yes                                 | no                               | yes                         |
| Chat                      | yes                                 | no                               | yes, `/v1/chat/completions` |
| Gallery, Models, Settings | yes                                 | no                               | no                          |
| Files                     | all of RF's media                   | only its own uploads and results | only what it sends          |

- **Sign-in attempts:** after five wrong passwords for one name from one address
  (twenty for any names), that address waits five minutes.
- **Browser sign-ins** end after a week unused, or after a month.
