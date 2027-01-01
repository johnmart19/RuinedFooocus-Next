# User guide

RuinedFooocus runs as a native **Tauri** desktop application (or over HTTP/WebSocket via `--listen`) backed by a local FastAPI + ComfyUI + audio.cpp server. The left navigation rail groups creative **Workspaces** (**Images**, **Video**, **3D**, **Audio**) alongside **Library & Tools** (**Gallery**, **Models**, **Chat**, **Settings**). Drag the sidebar's edge to make it a compact icon rail; in windows narrower than 768 px the navigation moves above the workspace.

The list of video, audio and 3D models says what a model must have, for example **Needs an image**. When a model can work from several things, tags under it name them, such as **Text prompt** and **Optional image**.

Each workspace pairs a **Generate** tab with its dedicated processing/editing tab:

- **Images**: **Generate** makes new images from a prompt, a picture or both, while **Edit & Inpaint** opens the interactive mask/painting/upscale/utility Editor (`EditorPage`).
- **Video**: **Generate** configures ComfyUI video models (length in seconds with its number of frames, frame rate, start image, input video/audio dropzones, spatial size, sampling), while **Edit** opens multi-workflow video tools (`Depth Anything 3`, interpolation, inpainting, outpainting, pose, character replacement, ASR).
- **3D**: **Generate** configures 3D generators such as TripoSplat (surfacing a centered input dropzone with inline validation when an image is required), while **Edit** handles 3D mesh texturing workflows (`UltraTex`) with interactive 3D viewport previews.
- **Audio**: **Generate** asks what to make: **Speech** (Kokoro 82M, Fish Audio Drama 3 and other audio.cpp voices) or **Music & sound** (ComfyUI's music models such as ACE-Step and MiniMax Music 3, and audio.cpp's music and sound-effect models). **Edit** works on a recording: transcribe, find speakers, separate, convert the voice, cover a song and more.

Draft prompts, model picks, media inputs, and settings are kept independently for **Images**, **Video**, **3D**, **Speech**, and **Music & sound** so switching between them never overwrites another workspace's work. The middle of the page shows the live preview and the result; the **Prompt** box and the **Generate** button are below it, with a note of what is still missing. Before the first result it says what to write, offers prompts to click under **Try an example**, and asks for the picture, video or audio the model works from; after that these files are in the settings on the right. They stay when you choose another model; one of the same family also keeps the model options it has too. Gallery's **Reuse setup** and **Open in Editor** buttons send the result to the matching workspace and engine. Reuse setup replaces the workspace's workflow and model settings with the result's own, so settings you changed since then do not carry over into a result made on defaults.

## What is stored, and where

Online mode is for downloading models, previews, runtimes and updates. Prompts,
images and chats are never sent anywhere: generation and chat run on this
machine, model lookups send only file hashes, model ids and search words for
model names, the popular-model lists send only the chosen category and
sort order, and telemetry of the underlying libraries is switched off at start.

While something downloads, the sidebar shows a downloads button with the file's
name (or how many files). It opens a list of downloads with their size, speed and
progress, where each can be paused, resumed or stopped. Pause keeps what has
arrived; a plain-HTTP download continues from there, while a Hugging Face Xet
download starts that file again. Stop deletes the partial file. **Clear finished**
removes completed, failed and stopped entries from the list.

Everything you type or produce is disposable and lives in two folders of the
data folder:

- `outputs` holds the generated images. Each image carries its prompt and
  settings in its own metadata; that is the only lasting copy of a prompt.
- `cache` holds everything else from a session: uploads and files shown in the
  interface, Editor sessions and their images, the Gallery index and
  thumbnails, cached Chat sources and the local Chat server's log. Deleting the
  folder removes all of it; the application recreates what it needs.

The last 30 Chat conversations are kept in the browser (or the desktop app's window)
and open again from **Recent chats**; **Memory** notes are files in the settings
profile, and **Import files**
(**Chat settings → Memory → Open notes**) also takes another program's memory files or any
markdown or text file; what fits a message goes to the model with it.
**Save current defaults** saves the model, sampling preset, size (your own; with
**Use model recommended size** on, each model keeps its size), number of images, seed, styles, all LoRAs and their places, Hires Fix, automatic negative prompt and output format, not the prompt or
negative prompt. The
browser keeps the interface language, text size, theme and the page you were
on. Your workspace drafts (prompts and settings per workspace, the audio engine,
Generate or Edit, the Editor's sources) and the Gallery's search, filters,
page and selection last for the open window: they
survive a reload and end when the window closes. Recent results come back from
the backend after a reload. Files you create deliberately stay where you put
them: assistants, wildcard lists and saved PNG settings.

The right inspector of **Images → Generate** has four tabs:

- **Main**: what you set most often comes first: **Image model**, **Size**, **Number of images**, **Seed** and **Model options** (the model's own switches, such as Turbo mode). A model marked **not installed** says what **Generate** downloads first; where your graphics card is too small for it, a smaller version is offered when there is one. Below are sections to open when you need them; closed, several show what is set: **LoRAs** (opens the **Models** tab), **Styles**, **Upscale**, **More detail and faces (Hires Fix)**, **Advanced model options**, **Sampling**, **Workflow**, **Expert settings** (CFG guidance, sampling shift and tiled VAE; for SDXL also PAG and FreeU), **Saved settings (PNG)** and **Output format & defaults** with **Save current defaults**. **Qwen Layered** appears for layered models.
- **Models**: installed **Models**, **LoRAs** (with **Only LoRAs that fit this model** and **Scheduled LoRA**), **Embeddings** and **Components** (the model's text encoders and VAE, **Download missing**, and for SDXL a local YAML recipe, **SDXL Refiner** and **Hypernetwork**). The two buttons beside the search show the list as **Cards** or **Compact**.
- **From image**: **Reference images**, **Image to image & ControlNet**, **Reference adapter** and **GLIGEN Grounded Layout**.
- **Prompt tools**: **One Button Prompt**, **Prompt variations**, **Qwen Image 2.1 prompt enhancement**, **Rewrite with chat model**, **Image to prompt** and **Wildcards**.

**Video**, **3D** and **Audio** have one panel in the same order: the model, the files it needs, **Model options** (**Voice and speech** for speech models), length, size and seed, then **Advanced model options**, **Sampling** and **Workflow**.

A panel shows only what the selected model uses. Sections that can be folded show how many of their settings you changed, with a button that resets them.

**Negative prompt**, under the prompt box, opens a second box for what should not appear. It is there for models that read one.

**Reuse settings from Civitai, Forge or A1111:** copy the generation data and paste it into the prompt box. **Use these settings** then sets the prompt, negative prompt, size, seed, model and sampling. If that model is not installed, the current one stays with its own steps and sampler.

**Make a large picture:** open **More detail and faces (Hires Fix)**, turn on **Enlarge and refine the picture (Hires Fix)** and use the seed of a picture you like. It draws the same picture, enlarges it and refines it. Above about 3 megapixels the refining works in overlapping tiles, so 4096×3072 stays clean and needs no more memory than a smaller one. When the workflow's speed LoRA is installed (Anima has one), the refining uses it with 4 steps: about 1½ minutes in total on an RX 7900 XTX. Use an upscaler made for the kind of picture and a denoise of about 0.3. With Turbo or another model without CFG, RF keeps that refining light, because more would smear the lines.

**Repeating pattern** (under the size, for models that can: FLUX, Krea 2, Qwen Image, Z-Image,
Ideogram 4, MOSS-Image, MiniMax H3 Image) lets the picture's edges fit together, for textures
and wallpapers: on all sides, left and right, or top and bottom. Not together with Hires Fix.

**Refine faces** (in the same section, also without Hires Fix) finds every face, draws it again on its own and blends it back: eyes and lines get sharper, also for small faces in a group. It works for drawings and photos. The face finder (11.5 MB) is downloaded the first time.

**A 3D character from one picture with all sides:** let an image model draw the same person four times in a row (front, side in profile, back, other side) on a plain background, at 1792×896 or larger. The style **Character from all sides** writes that part of the prompt for you (Krea 2 and Ideogram draw it best). Hires Fix with **Refine faces** keeps the small faces sharp. Give that picture to the **Pixal3D** or **Hunyuan3D multi-view** workflow in **3D**: RF finds the figures, tells front, side and back apart, mirrors a missing side and hands them over. It says so when a side is missing. Crop areas you set yourself are kept. Arms held away from the body (an A-pose or T-pose) give the cleanest shape.

**3D quality** (Pixal3D and similar workflows): **High** keeps fine details such as hair, eyes and buckles: 500,000 triangles, an 8K texture and a normal map that carries the finest relief, in a file of about 40 MB. **Best** is for sculpting and 3D printing: 3 million triangles and lossless PNG textures, about 200 MB. Both take 5 to 7 minutes on a 24 GB card; cards under 15 GB get a smaller shape grid. **Standard** is the workflow as published. Values you set yourself under it are kept. Generating again gives another model; the same seed gives the same one.

**Which 3D model?** Take the one marked **Suggested**. RF offers it on the 3D page when your graphics card holds it, with its size and a **Download** button; everything it needs comes with it. Each model says in one line what it gives:

- **With colours and a real face** (SDForcer, 10 GB, for cards with 12 GB or more): the best choice for characters. A character takes 5 to 10 minutes on a fast card.
- **With colours and fine detail** (Pixal3D, TRELLIS.2): also for cards with 10 GB. Pixal3D multi-view builds from a picture that shows several sides.
- **Only the shape** (Hunyuan3D): quick, for smaller cards and 3D printing.
- **Made of coloured dots** (TripoSplat, Idol): lifelike to look at, for the smallest cards, but not for games or printing.

**The best picture** shows one large figure from the front on a plain background, with the arms away from the body and in even light. The larger the face, the better it comes out. The light of a photo is painted onto the model.

**What the options do.** They are set right for most pictures:

- **3D quality**: **Standard** gives a small file, **High** suits games and viewing, **Best** suits printing and sculpting.
- **Better face** (SDForcer): makes the head on its own and joins it to the body, because the face in a full figure is too small to get eyes and a mouth. Takes about twice as long. It is left out for a portrait and when no face looks out of the picture.
- **Prepare drawings**: turns a drawing into a picture of a figurine first, in the same pose and colours, so that its lines do not become wrinkles. This needs a model that edits pictures, such as FLUX.2 Klein; RF offers one to download when there is none. Photos stay as they are.
- **Draw the other sides first** (off at the start): draws the back and the side of a character before it is built. Turn it on only when the back matters most: the shape is cleanest from your picture alone.
- **Match the picture's colors**: paints the finished model with the colours of your picture.
- **Model that redraws** (under **Advanced model options**): the model that prepares drawings and draws the other sides. **Automatic** is right for most pictures; a smaller one needs less graphics memory.

What your picture does not show, such as the back, is a guess. RF paints it three times and keeps what the guesses agree on.

A figure that comes out leaning forward, as drawings seen a little from above do, is stood upright at the end.

**Which model?** **Images → Generate → Image model** lists every installed one, and **More models** all that can be
downloaded. Without any image model, RF offers a few to start with that your graphics card holds, smallest first, each with
its size, the free space and the licence; nothing is downloaded before you click **Download**. Anima and FLUX.2 Klein 4B come
in two sizes, **Full** and **Small**: RF offers **Small** first when your card does not hold the full one. The pictures are
almost the same, and a card with 8 GB holds the small files. With 3 GB they work too, but slowly.

**See what RF is doing:** the progress box at the bottom of the sidebar opens the **Queue**: every running and waiting job with its model, step, live preview and Stop, also jobs from the Editor, Chat or another program.

**Save a size:** type a width and height under **Size**, name it and click **Save size**. It is listed for that model family until you select it and click **Remove saved custom size**.

**Images → Edit & Inpaint** edits an existing image: see [Editing images](#editing-images). In **Video → Edit**, **3D → Edit**, and **Audio → Edit**, choose under **What do you want to do?**; **Model** then lists only the models that do it, installed ones first. For one that is not installed, **Get this model** opens it on the Models page, with its size and what it needs. Open a file with **Upload**, **Gallery** or **Latest generated**, or drop one there; speech recognition shows copyable **Recognized text** below the stage.

When the working area is narrow or text is enlarged, the stage, prompt dock, and inspector stack cleanly and scroll without clipping.
Text size, language and theme apply at once; see [Settings](settings.md) for the rest.
Point at a control to read its hint.

## Image models

- On the **Models** page choose **Installed** or **Download** first, then the kind: Images, Video, 3D, Audio or Chat. **Models → Installed** lists the model files on this PC by type, as **Cards** or **Compact**. **Models → Download** finds new ones from the **Source** on the right: **Recommended** (cards by task, with thumbnails or **Play sample**), **Civitai** for images and video, **audio.cpp** for audio and **Discover** for chat. Each card shows its download size and, where known, its estimated VRAM with **Fits on the GPU** or **Uses system RAM, slower**.
  Card previews are small stills of the publisher's pictures. A model shown only by
  videos or animations gets a frame of one (Civitai renders it; a Hugging Face clip
  is decoded locally). Search and the filters narrow the list. Downloads show their
  progress, can be cancelled and do not activate a model.
  A download brings what the model needs to run, each with its own line in
  **Downloads**: a Recommended card fetches every file its ComfyUI workflow lists;
  an image, video or audio model from Civitai, Hugging Face or a URL queues the parts
  its workflow loads (text encoder, VAE...) as soon as the model file is in; a vision
  chat model brings its projector; an audio.cpp model brings its parts. Parts already
  installed are skipped, and a part already downloading is not fetched twice. Choose the
  model in Images yourself once it is there; **Find a model** there opens this page.
  See [model folders and acquisition](model-folders.md).
- A model is supported when ComfyUI recognises its file and ships an official image workflow
  template for that kind of model, for example SDXL (including Pony, Illustrious and NoobAI),
  Anima (the default), Qwen Image and Qwen Image 2.1, Qwen Image Edit and Layered, Flux 2, Krea 2,
  Z-Image, Lumina 2, Chroma, HiDream, Ideogram 4.6 and MOSS Image. New ComfyUI templates add models
  without an RF update. SD 1.5 and SD 2.x, and families without a ComfyUI template, are not offered.
  See [ComfyUI-native design](comfyui-native-design.md).
- **Models → Download → Recommended** lists every task ComfyUI's templates cover (text to image, image edit,
  inpaint, ControlNet, upscaling, background removal, depth and more). Each task shows the models
  that can do it with their download size: **Download** fetches one, **Use this model** opens it.
- **Model options** in each workspace lists the selected model's own options from its official
  ComfyUI template (for example magic prompt, turbo mode, prompt enhancement); the rarely
  used ones are under **Advanced model options**. They
  apply when Generate runs the template. The **Workflow** list picks any official
  ComfyUI template for the model (for example relight or depth control); images come
  under **From image**. Automatic picks one from the request and names it ("Automatic ·
  Text to image"); only that workflow's options show and are sent, and options you
  set for another of the model's workflows come back when your inputs change back.
  A workflow that reads input images says which are missing and takes you to them.
- Some of these options have their own editors. The settings panel shows a small
  picture with **Edit crops**, **Edit layout** or **Edit curves**, which opens a large
  editor: crops share one canvas (on the source image when it is known), layout
  boxes can be drawn, moved, resized and described, and each tone curve gets a large
  graph with typed points. **Done** keeps the changes, **Cancel** or Esc drops them.
  Colour palettes are edited in place, with exact hex values. On a short window the
  editor shows the canvas and the properties one at a time. Crop and layout canvases
  zoom from 100 to 600 % (the zoom buttons, or Ctrl + wheel at the cursor); **Fit**
  shows the whole canvas again.
- Crops are checked against the actual source image. When a template's crops were
  set for a larger sheet, the editor says so and offers **Fit regions to the
  source**, which scales every region onto your image (stretched, and said so, when
  the shapes differ). Regions outside the image are marked **Outside**, and
  **Done** stays disabled until every crop fits.
- While Automatic works out which workflow to run, its settings wait; if it cannot,
  the message under the model offers **Retry**, and Generate waits until it can.
  When no workflow fits your inputs, **Workflow** says why (for example, that the
  workflow starts from an image) and offers **Add a source image** when that is the
  reason, else **Pick a workflow**; Generate is blocked until the inputs change or you pick a workflow. **Edit & Inpaint** also lists ComfyUI's basic image workflows that need
  no model, such as colour adjustment.
- Generate always uses what the page shows: it waits for a sampling change you just
  made and for the selected workflow's settings to load. If they fail to load, the
  message beside Generate offers **Retry**.
- Generate and the Editor show only the controls the selected model uses. Models that
  sample without CFG (Ideogram 4.6, Flux 2) hide the negative prompt, CFG, Clip skip,
  CFG normalization and guidance modes; PAG and FreeU are for SDXL only; LCM noise appears only with the `lcm`
  sampler; VAE decoding is hidden for pixel-space models; the SDXL refiner export
  shows only for SDXL. **Model options** shows what the
  model's ComfyUI templates offer (for Ideogram 4.6 the magic prompt, and under
  **Advanced model options** its Snapback settings); see [Ideogram 4.6](integrations/ideogram46.md).
- Safetensors and GGUF checkpoints, including UNet-only files. **Images → Models → Components** lists the text
  encoders and VAE the selected model needs, with their sizes; **Download missing** fetches those you do not have.
  The same choices are in **Models → Installed**: select the checkpoint and open **Components**.
  ComfyUI detects checkpoint configuration directly. Each workflow uses its own text encoder and VAE
  when you have them; one built into the checkpoint takes their place, and a component you chose comes
  before both. [What fits and what cannot be replaced](runtime-and-troubleshooting.md).
- Select a checkpoint in **Models → Installed** for **Inspect & check weights** and
  **Create optimized / quantized copy** (FP16, BF16, INT8 or FP8; also under `/api/v1/models/checkpoints/{name}/inspect`,
  `.../quantize-plan`, `.../convert`). Existing destination files are never overwritten.
  **Compare on this PC** draws the same picture with two models of one family and shows time, GPU memory and both
  pictures, so you can see whether a smaller copy is worth it.
- If a checkpoint cannot load, the error names the cause: a missing file, a missing text encoder or VAE, a
  damaged or incomplete download, or a file that is not an image checkpoint.
- Drop a finished model file into `models/autodetect` while RuinedFooocus is running.
  The sorter checks it in the background and moves it to the configured model
  folder once it can identify its category. See [Autodetect](model-folders.md#autodetect).
- Choose other model and output folders in **Settings → Profiles & Storage**; they are kept in `settings/paths.json`
  (on Windows use `/` or `\\` instead of `\` when you edit that file).

## Prompts and styles

- **Images → Main → Styles** opens a list that groups visual styles by category. Select several to apply them in
  order when generating, or add `<style:name>` directly. The closed section names the chosen ones. Search keeps selections in other groups.
  **Bake into prompt** writes the selected styles into the prompt and clears the selection.
  **Undo prompt change** below the prompt takes back a bake, a rewrite or a described picture, until you type.
  Styles come from `settings/styles.csv` and the bundled catalog.
  Category headings are never styles. Custom rows override bundled styles by name; loading styles
  does not rewrite your file, and empty templates keep your prompt intact.
- **Poses**, below **Styles** in **Images** and in the settings of **Video** and **3D** models that read a prompt, shows poses and camera views as pictures and writes the chosen ones into the prompt
  ("standing with both hands on the hips, ..."). The words stay visible and can be changed; another pose replaces them,
  the same one takes them out. It needs no ControlNet and works with every model that reads a prompt. **Video** also has
  movements; small video models follow them only in part (Wan 2.2 5B waved, but did not turn around). Most 3D models start from a picture: make it in **Images** with the A-pose or T-pose, which a skeleton needs.
- Wildcards: type `__name__` to insert a random line from your `wildcards/name.txt`. For a bundled example, use `__words__` from the [packaged word list](../ruinedfooocus/resources/wildcards/words.txt). Official choices ship in `ruinedfooocus/resources/wildcards/`; custom files take precedence. They work in the negative prompt too.
- Change words while the picture is made: `[cat:dog:0.5]` paints a cat for the first half of the steps and a dog after it, `[snow:0.3]` adds snow after 30%, `[fog::0.7]` drops fog after 70%. A number of 1 or more counts steps. It works in the negative prompt too; Ideogram's magic prompt rewrites the whole text and uses the final words.
- **Prompt tools → Prompt variations** makes 1–8 variations of your prompt. Choose the **Variation method**
  (**Similar words** swaps a color, an animal, the light or a place for another; **Wilder ideas (One Button)** changes more freely) and the strength, then **Preview variations**; this makes no images.
  **Apply** puts one variation in the prompt box; **Use all as a batch** puts all of them there, one image each.
  Words and One Button need no image model. Tokens needs the selected model's tokenizer already loaded, and does not
  work with models that have several text encoders. Quoted text, numbers and prompt syntax stay as they are.
- Choose LoRAs in **Images → Models → LoRAs**, or type `<lora:name>` / `<lora:name:0.8>` in the prompt. The name is the
  file name without folder or extension, in any case, or any part of it that matches only one installed LoRA
  (`<lora:realismenhancer>`); an ambiguous name lists the matching LoRAs. A LoRA selected as a card and typed in the
  prompt is applied once, with the prompt's weight. Each chosen LoRA
  (**Images → Models → LoRAs**) offers **Maker's presets**: the looks and outfits its Civitai page names. The one you choose
  goes into your prompt, where you can edit it; what you take out stays out. Its other trigger words are buttons, and
  **Maker's notes** shows the page's text. A new LoRA starts at the maker's strength when the page names one, and the
  looks the page describes (hair, eyes, ears, horns, tail) are kept in any outfit.
  **Add trigger words and character looks when generating** does the choosing for you, so the character stays the
  same in any scene. Your own words win: "red dress" keeps the usual clothes out (they go into the negative
  prompt), "blonde hair" the usual hair. When you name no clothes, the maker's usual outfit is added; choose
  **Character only: your own clothes** to stop that, and write the clothes you want. A LoRA can still draw a piece of
  the outfit it learned: a strength of about 0.65 keeps the character and lets the clothes go. **Turbo mode** often
  keeps the usual outfit whatever the strength, so turn it off for other clothes. Hair pieces, earrings and
  glasses stay with the character.
  **Turbo mode** works together with your own LoRAs. It follows the negative prompt in its first steps; for the most
  reliable hands and for clothes far from the character's own, use the full steps.
- **Several characters in one picture:** choose their LoRAs, then **Place them side by side** (or **Where it draws**
  on each). Every LoRA then acts only on its part of the picture, so faces and clothes do not mix, while the
  characters can still hug, fight or share a table. The prompt describes the scene; each LoRA has its own text for
  what that character does and wears.
- **Several LoRAs of one character** together overdo it at full strength: **Share the strength** lowers them.
- **Prompt tools → One Button Prompt → New random prompt for every image** lets One Button write each image's
  prompt instead of the typed one. **One Button Prompt options → Save preset** keeps your options as a preset.
- Put `---` on its own line to queue several prompts. **Automatic negative prompt** is under **Negative prompt**, below the prompt.
- **Images → Models → LoRAs → Change a LoRA while drawing (Scheduled LoRA)** adds up to eight local LoRAs or
  checkpoints whose effect changes during the drawing: **At chosen moments (keyframes)** (each start from 0, the first
  step, to 1, the last, with its strength), as **A smooth change (interpolated)** or from a **List of strengths**. It
  starts **Off** and applies after the selected and prompt LoRAs. The effect on the picture (model) and on the words
  (CLIP) are separate. Replaying a saved setup restores all of it.
- **Prompt tools** has [One Button Prompt](https://github.com/AIrjen/OneButtonPrompt) for random prompts. Its
  **Generate random prompt** button puts text in the prompt box; the main **Generate** starts the image separately.
  Choose a preset, optionally enter a subject, and set **Insanity** for how wild it gets. The settings button opens
  **One Button Prompt options**.
  Prompt format follows the checkpoint: tags for SD/SDXL, anime tags for Illustrious/NoobAI/Pony, tags with a
  description for Anima, and natural language for Flux, Qwen and similar models.
- PNG metadata records the original prompt and applied styles alongside the final rendered prompt, so
  replay does not apply styles twice.
- **Prompt tools → Rewrite with chat model** rewrites the prompt with a local chat model: **Preview rewrite** shows
  the result, **Apply rewrite** puts it in the prompt box. Rewrite instructions are bundled
  under `ruinedfooocus/resources/prompt_presets`; add your own in `prompt_presets`. Files in `llamas` still work.

## Embeddings

Open **Images → Models → Embeddings** and search by name. Each embedding has its own target (**Automatic**, **Positive**, **Negative**): **Automatic** recognizes negative embeddings such as `lazyneg`, `lazyhand`, `EasyNegative` and `badhandv4`; the others go to the positive prompt. **Activate** adds the embedding to that prompt. To move one, choose another target and press **Activate** again. **Remove** takes it out. Embeddings you typed or edited yourself stay as they are; change those in the prompt.

You can also type an installed embedding's name, for example `lazypos, 1girl` and `lazyneg, lazyhand` in the negative prompt. The explicit `embedding:name` syntax works too.

Card pictures and names come from files beside the model or from the metadata cache. An exact `<filename.ext>.preview.png` file takes priority. A card without a picture shows an icon. In offline mode only what is already on this PC is shown.

Embedding files belong in `models/images/embeddings`. Choose another folder in **Settings → Profiles & Storage → Embeddings**.

For the author's Lazy examples with compatible Illustrious/Noob/SDXL models, add `lazypos` to the positive prompt and `lazyneg` to the negative prompt (`embedding:lazypos` works the same). Pony examples use `lazyup`/`lazydn`; select only installed resources. These are prompt references, not substitutes for model compatibility or a guarantee of image quality.

Textual inversion requires a compatible text encoder and matching embedding dimensions. SDXL
tokenizers support matching embeddings; availability in the browser does not certify compatibility
with every checkpoint or text encoder. Adding a reference edits prompt text only; Generate remains a separate action.

## Image tools

**Images → Edit & Inpaint** and the workspaces' **Edit** tabs hold the tools below.
**Images → From image** has the image inputs of a new generation.

### Editing images

Open an image with **Upload**, **Gallery** or **Latest generated**, drop one on the page, or send one with **Open in Editor**
from Gallery. Before you open one, the Editor shows the newest Gallery image.

**What do you want to do?** sets everything up for the common edits, with a fitting installed model. The panel then
shows the steps to take, and **Run** at its foot starts the edit:

| Choice                       | What you do                                                                                         |
| ---------------------------- | --------------------------------------------------------------------------------------------------- |
| **Change a part**            | Paint over a word, a colour or an object, then say what it should be. Nothing else changes          |
| **Change the whole picture** | Say what changes: light, weather, style, clothes. What you don't mention stays                      |
| **Remove something**         | Paint over it and name it                                                                           |
| **Make it sharp**            | Nothing, or name what must stay: a blurry or small picture is drawn again, large and in fine detail |
| **Add space around**         | Choose the sides and how much; the picture continues there                                          |
| **Enlarge**                  | Pick an upscaler                                                                                    |
| **Cut out the subject**      | Nothing: the background becomes transparent. Paint over something to keep only that                 |
| **Turn into a figurine**     | Nothing, or where it stands: a drawn character becomes a collectible 3D figure                      |

**Quick** and **Best quality, takes minutes** switch between two installed models when there is a choice. You need not
paint exactly: an object that changed only partly under the brush is finished. For a word or a text, always paint the
place: in a whole picture the model often changes the wrong one.

**Example picture (optional)** (Change a part, Change the whole picture) shows the model what the new thing must look like:
a photo of the exact product or person. Without one the model invents it. Describe the new thing too ("the black
phone from the second picture, seen from the back"): "the one in the second picture" alone often keeps the old one.

**All tools and settings** shows every tool; **Back to the simple view** returns to the common edits:

1. Choose an **Image action**. The list is in groups and has a search.
2. Set its options, and paint or click on the image if the action needs it.
3. Click **Run**. The result becomes the current image and the next action works on it.

**Undo** and **Redo** move through the results. They are shown as steps below the image: click one to go to it. The
original file is never changed. **Original** shows the image you started with. **Save to Gallery** and **Download** keep
the current result.

**More**, above the image, has the rest:

- **Send to Generate** uses the picture as the input image of a new generation.
- **Make 3D** and **Animate** save it and hand it to the 3D and Video workspaces.
- **Use as mask** turns a result, such as a cutout, into the mask for the picture before it.
- **Histogram** draws the red, green, blue and brightness curves.

| Group             | Image action                                                 | What it does                                                                                                 |
| ----------------- | ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------ |
| AI Edit           | **Change by prompt**                                         | Changes the whole image as the prompt describes                                                              |
|                   | **Change the painted part**                                  | Changes only what you paint over                                                                             |
|                   | **Add space around**                                         | Adds new picture on the sides you give a margin                                                              |
|                   | **Paint on the picture**                                     | Draws on the image with a brush, colour and eraser; **Apply painting** keeps it                              |
|                   | **ComfyUI workflow**                                         | Runs an official ComfyUI workflow (below)                                                                    |
| Mask & Cutout     | **Remove background**                                        | Cuts the subject out onto transparency                                                                       |
|                   | **Segment (SAM)**                                            | Cuts out, or makes a mask of, what you point at, box or name                                                 |
|                   | **Detect objects (RT-DETR)**                                 | Draws a box around each object                                                                               |
|                   | **Detect objects (WeVisOne)**, **Cut out finely (WeVisOne)** | Finds or cuts out what you describe in words                                                                 |
|                   | **Make or change a mask**                                    | Makes a mask from the image or changes one                                                                   |
| Restore & Upscale | **Enlarge**                                                  | Enlarges it with an upscaler, by its own factor or to a target size                                          |
|                   | **Restore (SeedVR2)**                                        | Repairs a blurred or damaged image                                                                           |
| Adjust & Compose  | **Filters: sharpen, blur, light**                            | Blur, sharpen, brightness, contrast, RGB curves and picture effects                                          |
|                   | **Resize, crop, turn**                                       | Resizes, crops, adds a border, turns, mirrors or straightens                                                 |
|                   | **Colors and text**                                          | Blends with or takes the colours of a second picture, reduces colours, thickens or thins shapes, writes text |
|                   | **Put on a background**                                      | Puts the current image on a background                                                                       |
|                   | **Image grid**                                               | Joins the current image and others into one sheet                                                            |

The AI Edit actions need an **Image model**, except **Paint on the picture** and workflows that bring their own; the others need no image model and no prompt.

**Denoise** sets how much an edit may change: 0.35 keeps the picture and changes its rendering, 0.55 keeps the
composition, 0.8 mostly follows the prompt. Models made for editing (Qwen Image Edit, Flux Kontext and others) follow an
instruction such as "make it night": for them the slider is called **Strength** and stays on **Auto** until you move it. With other models, such as Anima, describe the picture you want to see. Lettering
comes out garbled at low and middle values: paint it out first, or use an edit model.

**Inpainting.** Paint over the area to change. **Mask grow (px)** adds room around it so the edit blends in. **Upload mask PNG** uses a mask you have instead of the brush: white changes, black stays. After
**Remove background**, **Segment (SAM)** or another tool, **More → Use as mask** goes back to the picture before it and
paints that result as the mask; change it with the brush and **Eraser**. The painted mask is cleared after each run.
A small area, such as eyes or a hand, is repainted on an enlarged cutout and put back into the picture, so it gets
full detail and the rest stays untouched. **Stop** ends a running edit.

**Replacing a background.** **Guided workflow**, at the bottom of **All tools and settings**, takes you through it. **New background, then
refine and upscale** cuts the subject out, places it on an image you choose, refines the result with a prompt and
upscales it; **Background from a prompt, then refine and upscale** makes the background first; **Refine and upscale**
does the last two steps. Each step sets the action for you: check it and click **Run**, or **Skip** it. Undo steps back
through them, and **End workflow** keeps the image as it is.

By hand: **Remove background**, then **Put on a background**. Drop the background into **Background image**, click there
to upload one, or take one from the Gallery; your picture goes on top of it. **From the left (px)**, **From the top
(px)**, **Width** and **Height** place it (a width or height of 0 is automatic), **Blend mode** sets how the two mix, and
**Only where I paint** shows your picture only where you paint.

**Upscaling** keeps a cutout transparent. Leave **Width** and **Height** at 0 to enlarge by the upscaler's own factor.

**Segmenting.** **Segment by** chooses how you point at things: **Points** (left-click what to keep, right-click what to
leave out; **Undo point** removes the last one), **Boxes** (drag a box around each object) or **Text (SAM 3)**
(`person` finds everyone, `person:2, dog` at most two people and every dog). **Threshold** is for text: lower finds more. For
boxes and text, **One image per object** returns each on its own. The result is a transparent cutout or a black-and-white mask.

**Detecting.** RT-DETR finds everyday objects: choose one under **What to find** or leave it on **Everything it knows**. WeVisOne finds what
you name, one label per line; its matting returns a cutout, a grayscale matte or an overlay. WeVisOne needs an installed
WeVisOne-VL 2B or 4B encoder.

**Masks.** **Mask operation** offers **Make larger or smaller** (**Tapered corners** rounds it), **Fade out at the picture
sides**, **From one color**, **Make it black and white**, **From a color channel** and **Swap inside and outside**.

**Adjusting.** **Adjustment mode** offers these; all keep the size and transparency:

- **Picture effects**: invert, grayscale, posterize, auto contrast, auto color, levels (black point, white point and
  gamma), reduce noise, sharpen, sepia, saturation, vibrance, exposure, midtones, temperature, tint, hue shift and
  vignette. An amount of 0 changes nothing. Images may have up to 4 megapixels and 4096 pixels per side. Without a
  usable GPU they run on the processor.
- **RGB curves**: a graph each for all colours, red, green and blue. Click to add a point, drag to shape the curve,
  double-click a point to remove it.
- Blur, sharpen, brightness and contrast filters. The radius must be smaller than the image's width and height.

**Only where I paint** changes only what you paint over (not for curves).

**Transforming.** **Transform operation** offers **Resize**, **Crop**, **Crop to the painted part**, **Add a border**,
**Turn**, **Mirror** and **Straighten**. **Crop** cuts out a width and height, starting at **From the left (px)** and
**From the top (px)**. **Add a border** adds the margins you enter; **Soft edge (px)** blends them into the picture, 0
leaves it as it is. **Straighten** turns by any angle and crops so there are no empty corners.

**Colour and text.** Blending and taking colours need a **Second picture**. Text goes at the top or bottom.

### ComfyUI workflows in the Editor

**Image action → ComfyUI workflow** runs any official ComfyUI workflow on the current image:

- Workflows marked **Model** come from the selected image model (edit, style reference, inpaint,
  ControlNet, relight, layers and more). A workflow built on the model's base checkpoint runs
  your selected checkpoint, fine-tunes included; a workflow built on a dedicated model (for
  example Qwen Image Edit) runs that model and names it in the panel.
- Workflows marked **Tool** (upscale, background removal, depth, segmentation...) run as ComfyUI ships them.
- A workflow that is not fully installed shows its download size and fetches the missing files on
  its first run, model and tool workflows alike; workflows built only from ComfyUI nodes need no download.
- A workflow with a prompt enhancer receives your text as its user prompt; the enhancer's
  own instructions stay as ComfyUI ships them.
- Inpainting workflows switch the canvas to mask painting: paint the area to change. Only the
  painted area changes, and the result keeps the source image's size. A workflow that redraws
  the whole picture (Anima's inpaint) is colour-matched to the source before the painted area
  is blended in, so it does not show as a paler box. The prompt, negative
  prompt and mask tools appear only for workflows that use them (an upscaler has none).
- Workflows that take several images show a slot for each extra image; choose or drop them
  before Run, and remove one with its ✕.
- Each workflow's own options (turbo mode, strengths, steps...) appear under it, with
  rarely used ones under **Advanced options**, grouped by the part of the workflow they belong to.
  Settings that only apply with a switch in one state (Turbo mode off, prompt enhancer on)
  appear only in that state.

### Videos, audio and 3D models in the Editor

Open a video, audio clip or 3D model from **Gallery**, with **Edit** above a workspace's result, or with
**Upload**, and the Editor shows it with every installed ComfyUI workflow that takes
that kind of file: for videos upscale, frame interpolation, depth and pose maps,
inpainting, editing and video-to-video; for audio ACE Step editing and music cover;
for 3D models texturing. Pick a workflow, describe the change if it takes a prompt,
add the extra image it asks for, set its options and **Run**. The workflow runs as
ComfyUI ships it with its own models, downloading missing files on the first run.
**Edit this result** continues from the result. Uploads accept videos, audio and 3D
files up to 2 GiB.

The 3D viewer shows models **As painted** by default: the texture exactly as made, without
the viewer's lights, as ComfyUI renders it. Pictures made into 3D already carry their
shading, so lighting them again turns small bumps, such as a face, into dark blotches.
The same button cycles through **Studio** (studio lighting with reflections, shadows and a
lighting preset selector), **Clay** and **Wireframe**. The choice is remembered. For GLB
models, the render menu also saves studio PNG snapshots at **2K** or **4K**, with a light
or transparent background option.

### Mesh tools: smaller files, texture layout, pictures, inspect, STEP/3MF

In **3D → Edit**, open a result and pick a mesh tool under
**What do you want to do?** The first three run as jobs on ComfyUI's own mesh nodes, on the GPU:

- **Make the file smaller**: a lighter, clean mesh that keeps the model's
  look. It welds the mesh, fills small holes, keeps the chosen share of triangles
  (25% by default), lays out new UVs, and carries the look over: every spot takes the colour, metal and
  roughness of the nearest spot of the original, its surface detail becomes a normal map and
  its creases ambient occlusion. **Texture resolution** sets the size of the maps (1024, 2048
  or 4096, the default). **Rebuild as one closed surface** first rebuilds a broken mesh
  (holes, overlapping or inside-out parts) as one watertight solid, as 3D printing
  needs; thin parts may thicken. The GPU path has no triangle limit.
- **New texture layout (UV)**: a new UV layout with the model's look baked onto it, to paint or
  texture it again.
- **Make a picture of it** produces a single view or four views (front, right,
  back, left) up to 4096 pixels. Choose **Texture** to see colours, **Clay** to
  inspect shape, **Surface normals** to check orientation or **Depth map** to see
  how far surfaces sit from the camera. ComfyUI renders views up to 512 pixels
  at twice their final width and height to reduce jagged edges.

The workflow list follows the source format. GLB, OBJ and STL support all
optimizing and render tools. Self-contained glTF also supports unwrap and render. Gaussian
splats can be viewed but have no triangle mesh to optimize.

Turn off **Keep the look** for shape only. Without a GPU these jobs run on ComfyUI
on the processor (baking then takes minutes); shape-only jobs and clay renders use
Sculta there when compatible. Rebuilding a surface, baking textures and renders
above 2048 pixels require ComfyUI even when the GPU runs out of memory.

For characters (GLB files):

- **Match the picture's colors**: paints a model with the colours of the picture it was made
  from, for models made without this step. Choose that picture beside the model.
- **Redraw the face**: sharpens a character's eyes and mouth. An image model you choose redraws
  the head from the front, and the result is painted onto the texture; the shape and the other
  maps stay. Describe the face and style in the prompt ("anime girl, violet eyes"). 0.35 only
  sharpens, 0.5 also mends broken eyes. The character must look forward. When the new face comes
  out worse (dark cracks, no face any more), the model stays as it was and RF says so. It cannot
  mend a face whose shape is broken: make the model again from its picture.
- **Add a skeleton**: adds a skeleton of 19 bones for Blender, Godot, Unity or Unreal, in 10
  to 40 seconds. Arms must be away from the body (an A-pose or T-pose): arms that touch the
  clothes pull them along when they move.

[Sculta](https://github.com/wrong-nebula/sculta) (GPL-3.0-or-later), a small CPU mesh
engine, also provides:

- **Inspect · Sculta**: triangles, vertices, size, volume, surface area, separate
  pieces, open and non-manifold edges, and whether the mesh is a watertight solid.
- **Export as STEP or 3MF · Sculta**: STEP for CAD programs, 3MF for 3D-printing
  slicers, or STL, OBJ and GLB, in millimetres, centimetres, metres or inches.
  **Longest side** scales the model to that length (100 mm by default; 0 keeps the
  generated size, about 2 m for most models). Imported meshes become faceted STEP
  solids, which CAD programs open but cannot edit as features. Sculta opens GLB, OBJ
  and STL files up to 32 MB and 200,000 triangles: optimize larger models first.

Results are saved in the outputs folder with their settings and appear in the
Gallery's **3D** tab (renders under **Images**). Large models open as a light copy that
loads fast; **Full detail** shows the file itself, and exports and downloads always use it. 3MF files open in the viewer; STEP
files show a picture of the mesh and a download button.

Install or update Sculta in **Settings → Hardware & Runtime → Updates and tools → Sculta mesh tools**,
or when a Sculta tool asks. RF downloads the CLI for your OS (about 5 MB) from
Sculta's latest GitHub release into `repositories/sculta`, and checks it against both
the release's SHA-256 digest and its checksum file before unpacking. Sculta reads
only a private copy of the mesh.

### Audio with audio.cpp

**Models → Download → Audio → audio.cpp** looks like the other download pages. A
line at the top shows the installed audio.cpp version, its build and your GPU's
memory, with **Install audio.cpp**, **Update audio.cpp** or **Reinstall**.

Below it, chips filter by kind (Text to speech, Music and sound, Talking video,
Voice conversion, Audio tools, Speech recognition, Speech analysis), a menu picks
the support level, and **Installed** shows only models you have. Each model is a
card with its kind, the version its button downloads, that version's download size and
estimated VRAM, **Fits on the GPU** or **Uses system RAM, slower**, a note when it runs on
the CPU, and **Download**, or **Use this model** once it is installed. A running download shows a
progress bar with bytes, percent and Cancel, and keeps going if you leave the
page. Cards are sorted by where they run, fastest first: ROCm or CUDA, then
Vulkan, then CPU.

Clicking a card opens its details: where it runs here (ROCm or CUDA, Vulkan, CPU), what it
does and where in RF (for example "Voice Cloning · Edit"), its support note, its languages, a **Model** menu when
the family has several models, and every **Version** with its size and VRAM. The
largest version that fits your GPU is marked **Best for your GPU**, and a line
says what its precision costs in quality. Download fetches the chosen version and
the parts it needs (listed under "Includes"); the bin button removes it. **Retry**
restarts a failed or cancelled download. A version whose files Hugging Face does
not have says "Not on Hugging Face".

The support menu has three levels:

- **Supported:** verified on this kind of GPU; every function the app offers
  works. A note says how to use one where it has a set form (a language code, a
  word list for voice design).
- **Experimental:** runs, with its limit stated in the details (for example a
  model that runs on the CPU, or one that needs score files audio.cpp does not
  make). Its card is marked **Experimental**.
- **Not supported:** cannot run on this computer, each with the reason: an
  operation audio.cpp's backend lacks, a model larger than the GPU's memory, or a
  bug in audio.cpp's build for this system. These offer no download.

The tag "audio.cpp: Experimental" is audio.cpp's own rating of the model; the
support level is RF's verification.

On AMD GPUs, RF runs audio.cpp's Vulkan build, which is faster for most models.
AuK, DeFormer, Ditto, SoulX FlashHead, LiveAvatar and SheetSage2 need operations that build
lacks, so RF runs them on audio.cpp's ROCm build instead. RF downloads that build
next to the Vulkan one the first time you use one of these models; their details say
they run on ROCm. The record behind the tabs is
`ruinedfooocus/resources/audiocpp-verification.json`.

While online, starting an audio.cpp job downloads any missing files from its
selected package or selected dependency before generation. It reuses files
already installed. In Offline mode, install those files before running the job.

- **Audio → Generate:** text to speech, voice design, music and sound
  effects. Type the text, set the model's options and Generate. Speech models that
  support it **Play while generating** (on by default): you hear the speech as it
  is made, Stop ends it at once, and the full clip is saved when it finishes.
- **Audio → Edit:** with a clip open, clone its voice,
  edit, separate stems, convert or enhance it, transcribe it (also a video's
  sound), align a transcript, find speakers, voice activity, labels, wake words,
  turns, beats or MIDI, and compare two recordings to see whether they are the same
  voice. Text results show in the panel with timestamps. **Talking
  Video** models (LatentSync, LiveAvatar, FlashHead, TalkingHead, Ditto) animate a
  portrait image or video from the open speech clip and return an MP4 with that
  audio.
- **Subtitles:** after transcribing a recording or a video, **Subtitles (SRT)** and
  **Subtitles (VTT)** save its text as subtitles with the video's name. The model must
  return times: if the buttons are missing, turn on the option the panel names and run
  it again.
- **Keep the closest voice** (voice cloning, with a speaker model such as WeSpeaker
  installed): speaks the text 2, 3 or 5 times and keeps the recording that sounds most
  like the voice. The result says how similar it is.
- **Songs** (**Music & sound**, with a model that sings): describe the sound in the prompt
  and put the words into **Lyrics**. Without lyrics you get an instrumental; YuE2 3B may
  still hum in it, the other models do not.
  - **Lyrics** are sung as you write them, with numbered sections, repetitions and
    (backing vocals). Put `[Verse]`, `[Chorus]` or `[Bridge]` on a line of its own.
    ACE Music and ACE-Step also read short notes in a tag, such as
    `[Verse 1 - soft piano]`. Other models may sing them: a line below the lyrics says
    so and moves such notes to the description when you click it.
  - **Song length**, **Tempo**, **Key**, **Time signature** and **Language** stand on
    **Auto** for ACE Music and ACE-Step 1.5: the model takes them from your description
    ("174 BPM, F minor") or plans them itself, with a length that fits the words. A value
    you set is kept.
  - For YuE2 and MiniMax Music 3, **Song length** is the longest the song may get; most
    songs end with their words. Write tempo and key into the description.
  - **Melody plan** (YuE2): the model writes a melody with chords first and follows it.
    A plan that never ends is written again; if that fails too, RF shortens it.
  - Songs are saved as 24-bit FLAC, without loss.
  - **Styles this model knows** lists the genres a model learned most, to add with a
    click. RF reads them from the pages of the model's makers, so new models need no
    update of RF; a model whose makers publish nothing has no list. Where they publish a
    full word list, a note says when your description names a style the model hardly
    knows, and offers models that know it. The lists are kept for 30 days.
  - **Improve with chat model** lets a chat model on your PC write the description in the
    form the chosen music model was trained on (a short line for YuE2, a caption in three
    parts for MiniMax, a paragraph for the others), write lyrics from an idea, or tidy
    yours without changing your words. Your text and the new one are shown together, and
    nothing changes until **Use this**. Larger chat models write clearly better.
- **Render with YuE2** (ACE Music, with YuE2 installed): ACE Music writes the song and
  YuE2 plays it.
- **Languages:** the model list shows what each model speaks (Irodori:
  Japanese; Kokoro: 9 languages; Fish Drama 3: any language), the full list is
  under the picker, and **Language** is a dropdown of the model's own languages.
- **Several speakers:** dialogue models read speaker-tagged text, and the prompt
  box shows each model's format. **Speaker voices** takes a voice per speaker, in
  the order the text tags them: an uploaded recording, or **a preset voice** (one
  of Kokoro's 54 voices, 49 with the Q8_0 package, which has no Japanese, such as "George · British English, male"; Kokoro 82M must
  be installed, and each preset is recorded once and kept). Add up to the model's
  limit (four; Fish Drama 3 sixteen). Give every speaker a voice: without one,
  VibeVoice may repeat lines and the Fish models speak every line in one voice.
  - VibeVoice: lines like `Speaker 1: …` / `Speaker 2: …`.
  - MOSS-TTSD: `[S1] … [S2] …`.
  - Fish Audio S2 Pro and Fish Drama 3: `<|speaker:0|> … <|speaker:1|> …` (counted
    from 0), with each recording's transcript beside it. Voice Cloning needs no
    separate clip when speaker voices are given.
- **From Chat:** ask for a spoken dialogue ("a woman asks a British man about his
  trip"). Chat picks a dialogue model, writes the text in that model's format and
  chooses a preset voice for each speaker.
- The common settings are under **Voice and speech**, or **Model options** for music and
  sounds. The rest are under **Advanced model options**, grouped as **This run**,
  **Adapter** and **Model settings** (changing these reloads the model). Voices and languages show readable names with their code, for example
  "Heart · American English, female (af_heart)" or "Japanese (ja)". Settings the
  model would ignore for the task are not shown (input-audio settings appear only
  where there is input audio).
- Options marked * are required; a value the model does not accept is marked in
  red before you run. Some models have a setting twice: "(model default)" applies
  to every run and reloads the model, "(this run)" overrides it once.
- A model that needs another (Qwen3-ASR's timestamps need a forced aligner and a
  voice activity model) shows a picker of the installed ones and says what needs
  it.
- **Files:** options that read a data file (a speaker embedding `.npy`, an RVC
  `.index`, a voice state) take only the types the model reads. "Export" switches
  save a file the model writes (a voice state, a speaker embedding) next to the
  result; data a model returns (speaker probabilities) is saved the same way.
- **Adapters:** put a family's audio.cpp adapters in
  `models/audio/audio_cpp/loras/<family>/` (Fish Drama 3: one folder per adapter with
  its `adapter.json` and `adapter.safetensors`); pick one and its strength under
  **Adapter** (None runs the base model). Strength and rank limits appear once an
  adapter is chosen. Where the installed audio.cpp supports it, **Switch adapters
  without reloading** keeps the model loaded and changes adapters between runs;
  otherwise a new adapter reloads the model.
- **Timed results:** transcripts, aligned words, speaker turns and voice activity
  are listed as rows with their time range and, for speakers, a speaker label.

For **YuE2 in audio.cpp**, describe the language, genre, instruments and mood
in the prompt. Leave Lyrics blank for instrumental music. Older jobs with a
**Style override** use the prompt as lyrics if no lyrics were supplied.
Audio rendering starts at 32 steps for 3B or 48 for RS-FTW, which also gets the sampling
and guidance its makers recommend. Lower the steps for
a faster preview. The second stage of ACE Music with YuE2 uses the same defaults.

Results play in the waveform player and keep their settings for Reuse. MIDI
results are in the Gallery under **Music & audio**. They play in the window with a simple
built-in synth, and **Save as WAV** renders them to audio; the MIDI file keeps every
instrument for a music app.
**Update audio.cpp** installs its newest release and model list.

### Making videos, audio and 3D models

The **Video**, **3D** and **Audio** workspaces in the sidebar each list their
installed models. Each shows only what its ComfyUI workflow uses:
video models take a prompt, size, length, frame rate and an optional start image
(asked for in the middle of the page before the first result, then in the settings);
models that can also end on a given picture show an optional **End image** beside it
once there is a start image;
audio models a description, duration, lyrics (ACE Step) and an optional input clip;
3D models an input image and no prompt. In the waveform player, click or drag to seek;
with the waveform selected, Space plays and the arrow keys move by five seconds. It
shows the format, sample rate and channels, and starts at once also with long songs.
Starting a sound stops the one before. Volume, mute, speed and zoom change only what
you hear: files you save keep their original sound. RF remembers the volume.
3D models (glTF, OBJ, STL, PLY, 3MF and Gaussian splats) open in a viewer you
can orbit and zoom.

While a video generates, the stage shows the first frame as it forms, with the step,
speed and time left beside the percentage; audio and 3D jobs show progress and speed
(their models have no picture to preview). The last step says what it is doing, for
example **Decoding and saving the video...**.

- **Save as...** beside **Save a copy** (on the stage and in the Gallery) converts a
  copy of a video to MP4, MKV, MOV or WebM, and audio, or a video's soundtrack, to WAV,
  MP3, FLAC, Ogg, Opus or M4A; the result itself is not changed. **Extract audio**
  writes a video's soundtrack as WAV (or MP3/FLAC) to hand to Audio → Edit; a
  video without sound says so.
- **Export as...** in the 3D viewer writes a GLB result for other 3D tools, textures
  included where the format has them:
  - **GLB** (the file itself) and **glTF + BIN** (ZIP): Blender (File → Import →
    glTF 2.0), Godot, Unreal, Unity with the glTFast package.
  - **OBJ + MTL + textures** (ZIP): Blender, Unity (drag the unzipped folder into
    Assets), Maya, 3ds Max, Cinema 4D. The MTL names the base colour (`map_Kd`),
    normal (`map_Bump`), emissive (`map_Ke`) and the metallic and roughness images
    split from glTF's packed image (`map_Pm`, `map_Pr`; Blender reads them).
  - **STL**: geometry only, Z up, for slicers and CAD.
  - **PLY**: vertex colours, Z up; a textured mesh gets its base-colour image sampled
    into the vertex colours (detail follows the mesh's density).

  FBX, Collada (DAE) and USDZ are not offered: writing them needs the FBX SDK or
  Blender, pycollada and usd-core, which RF does not ship. For FBX, import the GLB in
  Blender and export FBX there. Models compressed with Draco or meshopt are exported
  as GLB only. Gaussian splats have no mesh and keep their own format.
  For CAD (STEP) and 3D printing (3MF), use Sculta's export (see
  [Mesh tools](#mesh-tools-smaller-files-texture-layout-pictures-inspect-step3mf)).

- **Gallery** has tabs for **All**, **Images**, **Videos**, **3D** and **Music &
  audio**. Double-click a result to see it across the page, with the others in a
  strip below, **Full screen**, and the arrow keys to move between them.
  **Back to the grid** returns to the selected card. Closing the details panel
  also closes the large viewer. A search, filter or page change keeps the
  selection only if the file is still on the displayed page.
  A 3D card shows a picture of the model, which the window renders once
  with its 3D viewer and keeps in the cache.

#### What the 3D models make, and Blender

The 3D workflows (Models → Download → 3D) make:

- **Textured meshes** (SDForcer, Pixal3D or TRELLIS.2, one image in): a GLB with UVs and PBR
  textures (base colour, metallic/roughness/occlusion, normal). Blender opens it with
  File → Import → glTF 2.0. **3D quality** sets the number of triangles and the texture
  size. Generated models have no skeleton; **3D → Edit → Add a skeleton**
  adds a 19-bone glTF 2.0 skeleton for Blender, Godot, Unity or Unreal (or rig in Blender
  with Rigify or a service such as Mixamo). A front-facing, A- or T-posed input image helps.
- **Untextured meshes** (Hunyuan3D 2.0/2.1, from one image or several views): shape
  only, for sculpting, printing or texturing with **UltraTex** (3D →
  Edit).
- **Gaussian splats** (TripoSplat, Idol): photo-like point clouds for viewing; they
  have no mesh, so Blender needs a splat add-on to show them.
- **Depth to mesh** (MoGe): a mesh of a photo's or panorama's surface.
- **SAM 3D Body**: a human body mesh from a photo.

For a character, first make a full-body, front-facing picture on a plain background
in Images (for example with Anima), then use it as the 3D input.

#### Moving between models, and Free GPU memory

One heavy runtime holds the GPU at a time. RF frees the previous one when a job
needs another:

- Loading the Chat model stops audio.cpp's server; an audio.cpp job unloads the Chat
  model. Any image, video or 3D job stops audio.cpp.
- ComfyUI's loaded models are freed when the next job is a different kind of work:
  image → 3D model → mesh tools → texturing (UltraTex) → another 3D or video
  template. Two jobs of the same work (a batch, or image after image) keep their
  models loaded, so they start at once.
- A mesh tool that runs out of GPU memory frees ComfyUI's models and tries once
  more on the GPU. If it fails again, Sculta runs it on the processor; the job's
  status line and the result's settings (`mesh_tool_note`) say why, and that
  Sculta's result has no texture or vertex colours.

**Free GPU memory** (Settings → Maintenance → **Unload all models**, and **Free GPU
memory and retry** in the 3D viewer) unloads the Chat model, stops audio.cpp and
frees ComfyUI's and helper models. While a job runs, is paused or waits, it is
refused (the job keeps its models); try again when the job ends.

RF also frees its models on its own, never during a job (`app/resource_monitor.py`,
the memory meter in the sidebar shows what it holds):

- **Another program needs the GPU** (a game, for example): free GPU memory is
  low _and_ other programs' use has grown by 1 GiB or more since RF loaded its
  models. A large model that fills the GPU by itself stays loaded: llama.cpp fits
  it to leave about 1-2 GiB free.
- **A game is running** (Windows): RF's models go one minute after the last job. A
  game is a full-screen program that holds more than 1 GB of the card; it still counts
  while you have switched away. RF also keeps 2 GB of a 24 GB card more free for it,
  uses only a quarter of the processor's threads, and does not load a chat model that
  would not fit on the card: Chat says how much is free. Pictures and videos are
  made in short turns with pauses for the game, so they take about twice as long.
  The environment variable `RF_GAME_SHARE` sets RF's part of the time (0.5 by default,
  1 turns the pauses off).
- **The system is low on RAM** while RF keeps models in system memory.
- **Idle** for the minutes set in **Settings → Hardware & Runtime → Images** (**Free idle
  models after (minutes, 0 = never)**; 15 by default).

### Files, results and the keyboard

- **Drop files** onto the field that uses them (a start image, input video or
  audio, a reference, a saved-settings PNG): only that field is filled, and a file
  of the wrong type is refused with a message. An image dropped anywhere else
  opens in the Editor.
- **The result bar** above a result shows its file name and the prompt that made
  it. **Edit** opens it in the Editor; **Save a copy** asks where
  to save it in the desktop app and downloads it in a browser; **Show in folder**
  appears in the desktop app when the backend runs on the same PC; **Copy the
  prompt used** copies that prompt (not what is in the box now), and **Use this
  prompt** puts it back in the box. **Expand** shows an image full-window; Esc
  closes it.
- **Generate** says what it still needs beside the button; clicking it takes you
  to that field (opening its tab or section). Media inputs say whether they are
  optional or used only together with another input.
- **Keys:** Ctrl+Enter generates and Esc stops this workspace's job (Esc in a
  text field, an open list or a dialog only closes or leaves it). Arrow keys,
  Home and End move between tabs such as the inspector's.
- **Transcripts** and other timed results in the Editor: click a time range to
  play the source recording from there.
- **Leaving a page keeps your work.** Pages you have opened stay as you left them
  while the window is open: the Editor's image, mask, prompt and options, the
  Gallery's search, filters, page, scroll and selection. An Editor run finishes
  while you are elsewhere; a dot on **Images** shows it is working and a message
  says when the result is ready. Media playing on a page you leave stops.
- **Gallery** settings always belong to the selected file, however fast you move
  between files. A finished job refreshes the page you are looking at instead of
  jumping to the first. A file deleted elsewhere says so and offers to refresh.

### Desktop feature coverage

Where to find less common controls:

- Checkpoint tools: **Models → Installed**, select a checkpoint.
- PhotoMaker references: **Images → From image → Reference adapter**.
- YAML checkpoint recipes: **Images → Models → Components**.
- **Chat model diagnostics**, **Documents and RAG**, **Refresh chat runtime** and **Reasoning defaults**:
  **Settings → Hardware & Runtime → Chat**.

The workspaces show each model's own guidance options and hide the ones that do nothing for it:

- **Expert settings:** CFG normalisation (strength, before-CFG), MOSS skip layer guidance,
  HiDream O1 noise scale and seam smoothing. LCM noise options appear while the sampler is `lcm`;
  VAE tile size and overlap appear with **Tiled VAE** (not for pixel-space models).
- **More detail and faces (Hires Fix):** the seed of the second pass, and the latent upscale method with the Latent upscaler.
  The upscaler list includes upscalers you added yourself (`.safetensors`, read once
  to learn their scale). A Hires image saves its Hires settings and both sizes
  (the file's, and the first pass as `generation_width/height`), so **Reuse setup** makes
  the same image again.
- **From image → Image to image & ControlNet:** Canny thresholds for the outlines; for the depth,
  whether the image is a photo (estimate depth with Depth Anything 3 small/base or Lotus, at a
  chosen resolution) or already a depth map. **Kind of ControlNet → One for every guide (Union)** (SDXL, Flux)
  needs only that one file; **Change a part or extend it (AliMama)** (Qwen Image) takes its own
  image and either a mask (white changes, black keeps) or canvas extension per edge.
- **Output format & defaults:** PNG, EXR or AVIF, with bit depth and colour space (EXR HDR and
  linear spaces) and AVIF quality.
- **Upscale:** the factor filter (2× or 4×) lists only upscalers that enlarge by that factor.

Blank number fields mean the model's own value (or Off).

**Models a tool does not have yet.** Each image tool's model picker (upscaler, background
removal, SeedVR2, detection, segmentation, WeVisOne) lists the installed models first, then
every model it could use as **name — Download (size · ~VRAM est.)**. Picking one downloads
it (follow it under Downloads) and selects it when it is in place; upscalers download when
they first run. ComfyUI workflows in the Editor and in Video, Audio and 3D **Edit** show
the same size and estimated VRAM for files they still need, which download on the first
run. The VRAM figure is the weights plus working memory, an estimate.
The same applies across the app: Images' depth model, Lotus, ControlNet (SDXL) and union
choices, Krea 2's style LoRA, a model's missing components (Images → Models → Components, with
the total on **Download missing**), Images' upscalers, and Chat's catalogue models
("Download (15.0 GB)" beside their VRAM). A page or Chat media switch with no model for
it says so and links to the matching Models list; LoRA and embedding lists link to Civitai.
The **SDXL Refiner** (Stability's refiner 1.0), reference adapters (FLUX Redux with its
SigCLIP encoder, under the FLUX.1 [dev] non-commercial licence; PhotoMaker v1 for SDXL),
Chat's Vision fallback captioners (Florence-2, BrainBLIP, the PixAI tagger; CLIP
Interrogator's size is approximate) and the **Documents and RAG** embedding model in Settings show
the same download sizes. No SDXL GLIGEN or hypernetwork is published to download: put
your own file in models/images/gligen or models/images/hypernetworks and it is listed.

- **ControlNet by model family.** Images lists only installed ControlNets the selected model can
  use (read from each file's tensors; a file it cannot tell stays listed), and offers the
  catalogue's ControlNets for that family: SDXL control-LoRAs and union, Flux union (InstantX,
  10 modes) and Union Pro 2.0, Qwen-Image InstantX union and inpaint (the AliMama recipe). The
  Flux ControlNets carry FLUX.1 [dev]'s non-commercial licence.
- **Parts before a Civitai download.** A Civitai checkpoint card shows "+ up to X of parts":
  the text encoder and VAE its workflow loads that are not installed. After the download,
  parts the file already carries (an all-in-one Flux or SDXL checkpoint) are not fetched.

### Inputs, size and output of a new image

- **Size** has buttons for the shapes the model offers: **Square**, **Portrait**, **Tall**, **Landscape** and **Wide**.
  The list below them has the model's recommended sizes and your saved ones; **Width** and **Height** take any other
  size, and the button between them swaps the two. **Use model recommended size** changes the size with the model;
  choosing a size turns it off. PNGs keep the size they were made at.
- **From image → Image to image & ControlNet** starts from an **Input image**. For models with a ControlNet, **What to use of
  the picture** says how it is used:
  - **The picture itself** redraws it. A low **Strength** (0.35) keeps the picture, 0.8 mostly follows the prompt.
    **Size of the result** is as large as the input image, or the size under **Main** with the edges cut or a border
    added.
  - **Its outlines (Canny)**, **Its depth**, **Its light and dark, with new colors** and **It is a sketch to follow** use
    only that of it. **It is a ready-made guide** takes a pose or another finished guide as it is. **Strength**, **Start** and
    **End** set how strongly and in which part of the steps it works. Choose the file under **ControlNet model**; **Auto**
    covers the SDXL guides, other model families need one chosen. ControlNets that do not fit the model are not listed.
    A model with its own ControlNet brings its settings under **Main → Model options**.
- For an instruction such as "make it night" put the picture under **Reference images**, with a model that edits
  pictures (Qwen Image Edit, FLUX.2 Klein, Flux Kontext), or use **Edit & Inpaint**.
- Depth, surface normals, whole-body pose and albedo are ComfyUI workflows under
  **Edit & Inpaint → ComfyUI workflow** (Lotus depth, Depth Anything 3, MoGe, Marigold, SDPose);
  their files download on the first run. A map they make can be the input image, used as
  **It is a ready-made guide**.
- **Upscale** enlarges each finished image. **Any factor**, **2×** and **4×** filter the upscalers; one you do not have
  downloads when it first runs. The size you choose is the size that is generated and upscaling multiplies it, so
  1024 × 1024 at 2× gives 2048 × 2048. With an input image, **Upscale target → Input image only** enlarges that image
  and generates nothing. The API's target size names the final file size instead.
- **Qwen Layered** appears for Qwen Image Layered checkpoints: choose the **Image to split into layers** (required) and
  the **Number of layers**. Layers come out at the official workflow's size (longest side 640 px, the source's
  aspect kept). **Number of images** still controls independent runs. Use PNG or EXR, keep upscaling off and describe the
  overall scene.
- **From image → GLIGEN Grounded Layout** and **Images → Models → Components → Hypernetwork** appear for SDXL models when you
  have put a file in `models/images/gligen` or `models/images/hypernetworks`. A GLIGEN layout is a list of boxes, each with the words
  that belong in it.
- An image dropped anywhere outside a field opens in the Editor.
- **Prompt tools → Image to prompt** describes a picture you upload, or the current one with **Describe the current
  image**. **Apply to prompt** replaces the prompt, **Append to prompt** adds to it. See
  [Image to prompt](image-to-prompt.md).

## Generations and metadata

- **Sampling** lets you edit Steps, CFG, Sampler, Scheduler and Clip skip directly.
  Editing a value switches to **Own settings**. Use the reset button beside a
  changed value to restore its model default. The scheduler **beta57** spends more
  steps on fine texture, for a painterly or realistic look.
- **From image → Reference adapter** adds a separate reference image: Redux for Flux or PhotoMaker for SDXL. Choose
  what it should do (**Keep a person's face** or **Follow a picture's look**); files you do not have are offered as downloads. Redux also needs a vision encoder. PhotoMaker needs
  the word `photomaker` in the prompt, such as `portrait of person photomaker`. The reference does not turn on image to
  image or change the size. **Reuse setup** asks for a new reference.
- **Images → Main → Saved settings (PNG)** reuses a RuinedFooocus PNG's model and LoRAs, sampling and size for each
  generation while keeping your current prompt. Click or drop a PNG, or pick one shown there.
  **Clear**, or **Use my own settings** above the settings it overrides, returns to your own controls. **Save current defaults** instead remembers
  your choices for the next launch.
  Three checkboxes choose what it takes: the model with its LoRAs and parts, the sampling, the size.
- Each PNG carries its full settings. **Reuse setup** in Gallery restores them.
- `Ctrl+Enter` generates; **Stop** or `Esc` stops this workspace's job (`Esc` in a text field,
  an open list or a dialog only closes or leaves it). A job in another workspace or from an API
  client keeps running, shows only in its own workspace and in the sidebar, and doesn't block
  Generate: a new job waits behind it. **Number of images** `0` keeps making images, each with the next seed, until you press **Stop**.
- **Pause**, beside **Stop** while a job runs, holds it at its next sampling step with its
  models still loaded, so nothing else can use that memory meanwhile; **Resume** continues
  where it stopped, and **Stop** still cancels a paused job. The API offers the same through
  `POST /api/v1/generation/jobs/{id}/pause` and `/resume`.
- While a job runs, the desktop app's taskbar button fills with its progress (amber
  while paused) and the window title reads, for example, **42% · RuinedFooocus**; a
  browser tab shows the same title. A finished result says how long it took.
- **Random seed** (the dice) draws a new seed for each run; **Reuse last seed** puts the last one in the box.
- **Pasted settings.** Paste the parameters text other tools write (Civitai's "copy generation data", Forge, A1111 and
  many ComfyUI exports) into the prompt box and click **Use these settings**. RF sets the prompt, negative prompt, steps,
  CFG, sampler, scheduler, seed, size and clip skip, and selects the named model when it is installed, matched by file
  name and, when given, the hash. PNGs that carry such text also work with **Reuse setup**. Hires fix, ADetailer and other
  extensions in the text are ignored, and the same settings do not guarantee an identical image: GPUs, sampler noise and
  the generator's own seeding (for example Civitai's separate "Global Seed") can change details.

### Gallery

**Gallery** lists every result by day, with its prompt as the title, 48 to a page. Search its prompts, models and file
names, choose the kind of file, a folder and the order, and page with **Previous** and **Next**. **Refresh** looks for new
files. The foot of the page names the **Output folder**. It works offline.

Select a result to see its prompt and settings, and use:

- **Reuse setup**: fills the workspace that made it with its prompt, model and settings.
- **Open in Editor**: opens the original file in the Editor. A video, audio or 3D file opens with the tools for its kind.
- **Make 3D** and **Animate** for a picture, **Texture** for a 3D model, **Audio → Edit** for a video's sound.
- **Save a copy**, **Save as...** (video and audio) and **Show in folder** (desktop app).
- **Delete**: asks first, then moves the file to the Recycle Bin (the trash on Linux), where
  you can restore it. On a network or USB drive, which has none, it says that the file is
  gone for good.

**Select** marks several files on the page for one action: click a file to check or uncheck it, Shift+click to check
everything from the last one to it, or press Ctrl+A for the whole page. **Save a copy** puts them into a folder you choose
(desktop app; a file already there is never replaced) or downloads them one after another (browser), **Delete** asks once
for all of them, and **Clear** unchecks them. **Done** or Escape ends it.

**Slideshow** shows the page's results one after another, every 3, 5 or 10 seconds; the arrow keys move, Space pauses.
Clear the thumbnails under [Settings → Maintenance](settings.md#cache-storage).

## Chat

### Finding chat and vision models (Models → Download → Chat → Discover)

- **Chat models** talk, write and use tools; **Vision models** are made to read pictures
  (Qwen-VL, SmolVLM, LLaVA...) and are kept apart, in the vision folder, for Chat's Vision
  fallback and Image to prompt. A chat model can still see: its **Vision** badge says so.
- Feeds: **Curated** (LM Studio's builds, published as lmstudio-community on Hugging Face),
  **Newest**, **Trending**; typing in the search box searches all of Hugging Face's GGUF models.
- Badges come from the model itself: **Tools** when its chat template takes tool calls (Chat
  can then make images, video and audio), **Vision** when the repository ships a vision
  projector, **Reasoning** when the template thinks before answering.
- Opening a model lists every quantization with its size, the memory it needs (weights,
  projector and an 8K-context cache) and whether it fits this PC: on the GPU, partly on the
  GPU (slower), CPU only, or too large. The best quality that fits the GPU is marked
  **Recommended**. Split files download together; a vision model's projector comes along and
  **Vision projector: Auto** (**Chat settings → Model → Advanced**) pairs it (a `.gguf.json` beside the model records the pair).
- Chat's model list groups installed chat models, installed vision models and the two
  catalogues. A catalogue entry shows its size, VRAM and Tools, Vision and Reasoning marks.

- The bar above the conversation holds the chat model with its state (**Ready**, or **Load now**), the assistant with
  **Edit assistant** (pencil) and **Create new assistant** (+), **New chat**, **Recent chats** and **Chat settings**.
  Sending a message loads the selected model when it is not loaded yet.
- **Chat settings** opens a panel beside the conversation: **Model** (load or **Unload** it; under **Advanced** its
  vision projector and its drafter), **Replies** (temperature, **Max tokens**, **Reasoning** and **Sampling**), **Attached pictures**,
  **Context** and **Memory**. Speech has a panel of its own, **Voice settings** (**More options**, the three dots in the
  message box): see [voice chat](chat-preparation.md#voice-chat).
- An empty chat offers messages to click.
- Replies render as Markdown: headings, lists, tables, code and links. HTML that models put in
  replies (for example `<br>` in a table cell) is cleaned first, so a reply cannot run script.
  Reasoning appears in a collapsed **Thinking process** box.
- Attach documents and images with the two buttons in the message box. Documents keep their
  own file name, which the reply cites (`[D1] notes.md`).
- Local GGUF chat models on llama.cpp, using Vulkan, ROCm, CUDA or CPU (**Settings → Hardware & Runtime**).
  Explicit CPU requests skip the device-enumeration preflight.
- **Settings → Hardware & Runtime → Chat → Chat model diagnostics** shows the
  selected and the loaded model and projector, the installed local models and the runtime's details.
  **Refresh chat runtime** reads them again; it loads and downloads nothing.
- Use the plus button or the pencil beside the assistant list, enter a name and system instructions, then **Save**.
  Your conversation, message draft and model stay as they are.
  An avatar is optional; without one, the General chat image is used. **Delete**, in the edit window, asks first.
  General chat can be edited but not deleted. SillyTavern character cards work too.
  Select **General chat** for a conversation without a character. See [assistants](chat-assistants.md).
- **What Chat may make:** the button in the message box that reads **Can make:** and the kinds opens a list of switches:
  **Image**, **Video**, **3D** and **Audio**. With none on, it reads **Can make: text only** and Chat only talks.
  **Image** makes or edits a picture when you ask. With **Draft only** (under **Image** while it is on), Chat writes the
  prompt instead and the reply offers **Apply prompt to Images**. The same list holds **Vision** and **Review**.
- **Changing a message you sent:** the pencil below it opens its text. **Send again** (or Enter) replaces the message,
  removes everything after it and asks the model again; its pictures stay. **Cancel** or Escape leaves it as it was.
- **Chat vision:** attach images with **Attach image** in the message box, or with **Attach latest generated image** or
  **Attach image from Gallery** under **More options** (the three dots) beside it.
  Models with a matching GGUF vision projector inspect images directly; text-only models use the selected
  **Vision fallback** under **Chat settings → Attached pictures** (**Auto**, an installed Vision LLM GGUF, or **Florence-2**,
  **Florence-2 Large**, **BrainBLIP**, **Anime tagger (PixAI)** or **CLIP**). Choose **Standard (1024 px)**
  or **High detail (2048 px)** under **Image detail**.
- **A model's own picture reader:** some models can see, but only with a second file, their vision projector. When you
  attach a picture and that file is not on this PC, Chat asks once per model: **Download its reader** (the model then
  sees every detail itself), or **Let ... describe it** (an installed vision model tells it what the picture shows, at
  once). **Chat settings → Model** offers the reader later too. A model that is not on this PC yet comes with its
  reader unless you take the tick away there or under **Models → Download → Chat**. Models without a reader (GPT-OSS)
  always use the **Vision fallback**, which also reads scanned PDFs for them: up to 12 pages, the ones you ask about
  first. For small print a model with its own reader is more exact.
- **Which models can make images:** any Chat model whose own chat template takes tools (Qwen 3.5,
  Gemma, Mistral, GPT-OSS and others), also one RF has no profile for and after a llama.cpp
  update. A custom `--chat-template` keeps tools off. The console says on each turn whether image
  tools are on and, if not, why (`[Chat] Image tools: ...`).
- **Review:** with **Review** on (below **Vision**; it needs **Image** without **Draft only**, **Video** or **3D**),
  after Chat makes an image the model looks at
  it and says in a sentence or two whether it matches your request and, if not, the one change that
  would fix it. A model with a vision projector sees the image itself (it is loaded again with its
  projector, even after a text-only message); a text-only model gets the **Vision fallback** model's
  description; with neither, there is no review. When the review finds a mismatch, RF
  regenerates with an improved prompt up to **Review rounds** times (0 to 3, 2 by default;
  **Settings → Hardware & Runtime → Chat**). The review adds one model load after the image.
- **Video, 3D, music and speech from Chat:** with **Video**, **3D** or **Audio** on and a Chat model
  that supports tool calls (GPT-OSS, Qwen 3.5 and others), Chat can also start a video, a 3D
  model or audio (music, sound or speech) when you ask for one. It is told which models are
  installed for each and what each needs (a prompt, a picture, or both), picks one and writes
  its prompt; for speech the prompt is the exact words. A model that needs a picture uses the
  picture attached to your message, or the latest generated image. The job shows in the reply
  as it runs, then as a player or 3D viewer with **Open in Editor**. Each kind is offered only
  while its switch is on; the tool describes a bounded set of the installed models (all of them
  can still be named), so many installed models do not fill a small context. Assistants
  connected over MCP get the same tools by the same names (`generate_video`, `generate_3d`,
  `generate_audio`), sending a picture as `image_base64`; MCP never uses your latest image.
- **Attach document** takes `.txt`, `.md`, `.csv`, `.json`, `.pdf` and `.docx` files, up to four per
  message (PDF and DOCX up to 64 MB). With a chat model that sees pictures, the PDF pages your question is about are
  shown to it, tables and drawings included: name the page if you know it. The document stays attached until you
  remove it, and the reply lists the pages and passages it used.
- **Chat settings → Replies → Reasoning** sets how much the model thinks for this conversation: Auto, Low, Medium or High.
- **Settings → Hardware & Runtime → Chat → Loading chat models**: **Fast (64 GB RAM or more)** copies chat
  models to the card about 30% faster (measured: 17 GB in 8 s instead of 11 s, 12 GB in 6 s instead of 8 s). It needs
  64 GB of RAM or more and an NVMe drive. **Gentle (little RAM, slower)** reads the model from the disk as it is
  needed. **Auto** suits every PC. Image models need no such option: they stay in free
  RAM, and switching between two of them took 4 to 7 s.
- **Settings → Hardware & Runtime → Chat → Advanced llama.cpp options → Enable MoE CPU cache sharing**
  is on by default with a **MoE CPU cache share (0-1)** of **0.5**. It works only with
  `--moe-cache-mib` in **Extra llama.cpp arguments**. Changes apply when Chat loads its model again.
  The installed llama.cpp must support the option; it does not move experts to RAM or choose a cache size, and does
  nothing when the whole model is on the GPU. See the [MoE cache contract](integrations/llama-moe-cache.md).

## Settings and access

In the desktop app, dropping an image file onto the window opens it in the Editor.
Starting the app again while it runs brings the open window forward instead of
starting a second backend. The window keeps its size and position between
launches, and a finished or failed generation shows a system notification while
the window is in the background.

- Defaults for the UI in `settings/settings.json`, custom resolutions in `settings/resolutions.json`, custom
  performance presets, UI themes and [UI translations](localization.md).
- **Images → Main → Output format & defaults → Save current defaults** stores the selected model, sampling preset, size,
  number of images, seed, styles, all LoRAs and their places, Hires Fix, automatic negative prompt and output format for the next launch. It never stores prompts, uploads
  or a generated image.
- **Settings → Hardware & Runtime** has four tabs. **Processor** lists the detected GPUs, chooses what runs image generation, Chat and background removal, and has the **Use CPU for everything** switch; **Images** and **Chat** set memory and speed; **Updates and tools** has component versions and Sculta.
- **Auto** follows the native device, memory and precision policy. Explicit CPU
  choices remain authoritative. Image adjustments say why they ran on the CPU, and a
  failure on the graphics card can be tried once more on the CPU. That does not change
  your saved choice.
  Captioning and Chat text embeddings explain their CPU route
  separately in auxiliary fallback reasons.
- Model weights load on demand. **Settings → Hardware & Runtime → Images → Preload image model** reads
  the start model, its text encoder and VAE into free RAM after RF has started, so the first
  picture need not wait for the disk. It uses no graphics memory, and reads nothing when less
  than a quarter of the RAM would stay free, beside a game or with **Fast model loading** set to Enabled.
- **Settings → API & Security** opens RF to your network, turns on the API and MCP, and manages
  accounts (owner or guest), API keys, live connections and blocked addresses. For a single run,
  `--listen` with `--auth user/password` (or `RF_UI_AUTH`) does the same for the network, `--guest`
  starts a restricted, generation-only page, and `--nobrowser` skips opening a browser.
- The OpenAI-compatible API (`--api` or the setting) needs a key when listening beyond localhost:
  create one in API & Security, or pass `--api-key` (or `RF_API_KEY`). Native REST endpoints live under `/api/v1/*` alongside `/api/openapi.json` and `/api/docs`.
  Invalid `/v1` and `/tools` requests return one
  `field — problem` message without echoing the request.
  Request bodies are capped at about 101 MiB for Chat and 96 MiB for image generation
  under both mounts. Other API POST routes use a 71,048,576-byte cap. Image edits
  also enforce their existing per-file limits. A request over its body limit
  returns HTTP 413.
- Reinstall, repair and PyTorch freeze markers are described in [runtimes and troubleshooting](runtime-and-troubleshooting.md).

## Preview without generating

The local `/last_image` preview preserves image dimensions by default. Supply
`w` or `h` to resize proportionally, or both to crop to the requested frame.
Preview sizes are limited to 16,384 pixels per side and 16,777,216 pixels overall.
The `format` parameter selects PNG (default), JPEG, WebP, AVIF, GIF, BMP, TIFF or ICO.

To check text and settings before you generate:

1. **One Button Prompt:** choose a preset, optionally enter a subject and click **Generate random prompt**. It fills the prompt box and makes no image.
2. **Styles:** select some, then **Bake into prompt** to see the text they add.
3. **Prompt variations:** **Preview variations** lists them; **Apply** changes the prompt only.
4. **Gallery:** select a result to read its settings; **Reuse setup** fills the workspace without generating.

See [prompt data](prompt-data.md) for the files behind them.
