### 01.01.2027

**New: Poses**

- **Poses**, below **Styles** in Images, Video and 3D: pick a pose and a camera view from pictures. RF writes it into the prompt as plain words, so it needs no ControlNet and no extra model. Video has movements, 3D the T-pose and A-pose.

**Chat memory**

- **Import files** (**Chat settings → Memory → Open notes**) takes the notes of other programs as they are: Claude Code's memory files, a CLAUDE.md, any markdown or text file.
- Chat now uses its notes much better. RF adds the passages that fit your message, so small models no longer have to look for them: of 24 test questions the default model answered 24 from the notes, up from 9. Messages with attached documents go without.
- "Remember..." and "Forget..." with the default model showed raw code in the reply. RF now says itself what it saved or forgot.

**Long chats**

- Shortening a long chat works in Chinese, Japanese and other languages, in code and in tables. With a small context it failed there.
- It keeps far more of what you said: 70 of 72 facts in a test with the default model, up from 31.

**Images**

- A picture that you pause for more than 8 seconds goes on where it was. It started again from the first step.
- The first picture after a start comes sooner: 11 instead of 21 seconds in a test with Anima. Pictures with the same seed stay the same.
- Ideogram 4.6 writes its image description once for a prompt and a shape, not again for another size or after another model. That saves 26 to 45 seconds each time.
- A depth map or a mask can be made of a picture whose background was removed.

**Memory**

- **Unload all models** frees everything the first time. After a 3D model 2.3 GB of graphics memory and 5.5 GB of RAM stayed in use.
- Finished chats and jobs no longer stay in RAM with their pictures.
- A long download no longer keeps idle models on the graphics card.

**Other fixes**

- RF starts again after its `venv` folder was deleted, and installs what is missing.
- The first chat message after **Load** could load the model a second time.
- A finished download could show as still running.

The times were measured on a Radeon RX 7900 XTX; other cards differ.

### 31.12.2026

**NVIDIA cards**

- **Audio on older cards:** GTX 10 and older, and GTX 16 and RTX 20 with a driver before 610, got a build of audio.cpp that cannot run on them. They now get one that fits, or the Vulkan one. If audio did not work on your card, install or update audio.cpp once under **Models**.
- Drivers 525 to 559 now get a current PyTorch on cards up to RTX 40. Images ran on the processor before, or on a much older PyTorch.
- RTX 30, 40 and 50 can use the CUDA build for Chat from driver 580 on.
- Audio uses an NVIDIA card also when images are set to the processor.

These NVIDIA changes follow NVIDIA's rules and were tested with simulated cards, not on real ones. Please report what you see.

**Image to prompt**

- The first download of a model shows its progress and has a **Stop** button. Other jobs no longer wait for it.

**Other**

- The search library txtai is updated to 9.16.0.

### 28.12.2026

**Fixed**

- **Model Library works again.** In 27.12.2026 every scan ended with an error.
- Rewriting a prompt with a small chat model rarely ends in an error now. **Fill placeholders** fills them, and text in quotes stays as you wrote it.
- The Windows icon is no longer stretched.

**Music**

- **Songs follow what you ask for.** ACE-Step 1.5 made every song in one tempo, one key and English. Now tempo, key, language and length come from your description, from the new controls, or from the model. In our tests speech recognition understood more than 80 % of the words, instead of about 25 %.
- ACE models fit the length to the words on their own; **Song length** sets it yourself.
- YuE2 keeps the tempo and key you name, and a song with much repetition no longer ends in an error.
- Music without words stays without a voice in most models; YuE2 3B still hums in some pieces.
- **Improve with chat model** writes in the form each music model was trained on. Your text stays beside the new one until you choose.
- A new player: starts at once, plays one sound at a time, and has volume, speed, repeat and keyboard control.
- Chat, MCP and the API can make songs with your lyrics.

**Look**

- A new logo, sharp at every size.

### 27.12.2026

**Chat**

- New default model: **LFM3 1.7B for RuinedFooocus**, trained for RF's own tools (1.1 GB). It chose the right tool, with the asked details, in 87 % of our test requests; the earlier default did in 63 %. If you have the earlier one, it stays your default until you download the new one. The uncensored build is still in the list. [About the model](https://huggingface.co/johnmart19/LFM3-1.7B-RuinedFooocus-GGUF).
- Small models understand requests in every language of RF. "Entferne den Hintergrund" or "Haz un vídeo de olas" got no tool before.
- "Make a video game character" makes a picture, not a video. "A picture of two boats" is one picture, not two.
- When a larger model only writes a made-up tool call as text, RF asks it again for a real one.
- Files can be dropped into the chat, and sending never downloads a model without telling you. Long answers are drawn more smoothly.

**3D**

- New suggested model: **SDForcer**, for cards that hold it. RF makes a character's head as a model of its own and joins it at the neck, so eyes, nose and mouth are really there.
- A drawing becomes an evenly lit figurine first. Any installed model that edits by words can do that.
- Long hair meets behind without a step, and fewer stains are painted on the sides your picture does not show.
- No more ribs, blocks and black patches at high quality on cards below 16 GB.
- Each 3D model says in plain words what it gives.

**Music**

- The page shows the styles a model knows, to add with a click, and says when your description names one it hardly knows. New models bring their own list.
- **Improve with chat model** describes the sound in detail, writes lyrics from an idea, or tidies yours without changing the words.
- One **Song length** for every model that sings, 4 minutes by default.
- On AMD cards MiniMax Music 3 makes songs longer than 82 seconds, and ACE Music V1 Flash works at all.
- Music is saved without loss as FLAC with 24 bits, and gets quieter instead of being cut off when it is too loud.
- YuE2 FTW v2 is the suggested song model.

**Smaller graphics cards**

- Anima and FLUX.2 Klein 4B come in a smaller version too. A card that does not hold the full one is offered the smaller one first.
- An 8 GB card is offered a video model that fits (Wan 2.1 1.3B): RF expected too much memory for it.
- A picture that does not fit at the last step is finished in smaller pieces.
- Beside a full-screen game the 3D steps pause too.

**Every page**

- Simpler: the next step first, plain names, and one sentence for each option. 214 texts nobody needed are gone.
- Without a model, Images makes one offer instead of two.
- **Image to prompt** says how much it downloads before it starts.
- **Automatic negative prompt** is beside the negative prompt.
- On small windows and with large text nothing overlaps or is cut off.
- Offline, download buttons say **Go online**.

**Fixed**

- FLUX.2 Klein 4B under another file name failed to edit, or downloaded a second copy of itself.
- Models in a folder of your own were listed twice.
- When another or a damaged file is in the way of a download, RF names it instead of failing again and again.

**Good to know**

- ComfyUI moves to a newer tested revision at the first start.
- The new chat model is built on LiquidAI's original LFM3, so it may refuse things the uncensored one answers.

### 26.12.2026

**A clearer app**

- Every page is new: it shows the next step, common choices first, expert options folded with their values visible.
- **Images, Video, 3D, Audio** start with example prompts, sizes are five shapes to click, and a start picture is asked for once.
- **Edit & Inpaint** numbers its steps, keeps its tools in one searchable menu, and earlier steps under the picture can be clicked.
- **Chat** has one bar on top. What Chat may make is a list of switches at the message box, each with an explanation.
- **Gallery** shows prompts instead of file names, grouped by day. **Models** says what fits your graphics card.
- **Settings** has one setting per row, says when a change takes effect, and finds settings by plain and technical names.
- Edit pages show the tools that work now; those that need a model are under **More tools, with a download**. A page without a model shows how to get one.
- Models can be deleted directly or set aside, and have plain names ("Pixal3D" instead of "pixal3d int8 convrot").
- Select several Gallery items to save or delete them together.
- Every search finds words in any order.
- Offline without the model's files, Generate says so before it starts, with **Go online** beside the model.
- Starts about twice as fast, up to the moment **Generate** can be clicked.
- ComfyUI workflows run with exactly the values their authors set: about 30 used old leftovers, for example FLUX.3 Klein with 15 steps instead of 50, MiniMax H3 pictures with 8 instead of 30, H3 videos of 2 seconds instead of 5. Choices in drop-down lists that work by position now have an effect (picture adjustments, Bernini, Wan Dancer).
- AMD on Windows: whatever runs on the processor computes many times faster (a layer in 2.5 ms instead of 114 ms), for example with **Use CPU for everything** or when a part does not fit on the card.
- 14 new themes, 9 dark and 5 light, with your own accent color, background glow, corners and spacing. They can follow the light and dark mode of Windows.
- Text is larger, and every theme reaches the contrast of WCAG 2.2.

**Beside a game (Windows)**

- RF notices a full-screen game, works in short turns with pauses and leaves it graphics memory. In a test with GTA V a picture cost 6 % of the frame rate instead of 43 %, and takes about twice as long.
- A chat model that does not fit beside the game is not loaded; Chat says how much is free.

**Images**

- Without a model, Images, Video, 3D and Audio offer a few to download, those your graphics card holds first, with their size and the graphics memory they need.
- **Repeating pattern**, under the size, makes pictures whose edges fit together, for textures and wallpapers. It shows only for models that can do it.
- The scheduler **beta57** is available without an extra node pack. It leaves more of the steps for fine texture.
- Reference images work: they go to the model's edit workflow. Models that cannot read them, such as Anima and SDXL, say so.
- **Hires fix** starts with an installed upscaler at a low strength, which keeps the face. Values you set yourself stay.
- AMD FSR upscaling is removed. Saved FSR choices use the general RealESRGAN enlarger.
- Enlarged pictures stay within 64 megapixels, and Images and the Editor show the size before you start.
- 16-bit PNG and EXR results keep the full precision of the model's decoder and show on the page.
- An empty negative prompt no longer brings words from a workflow's example picture, such as "color" or "anime", that work against yours.
- Your own text encoder and VAE are used by every model family. A file that does not fit is refused with the reason.
- **Prompt variations** swap a color, animal, light, place or clothes for another of its kind instead of random words. The "Tokens" variation is gone from the page.
- One Button Prompt no longer damages words such as "mansion", and never changes the subject you typed. Wildcards work in the negative prompt too.

**LoRAs**

- **Character only: your own clothes** keeps more of the character: marks, sidelocks, hairstyle and hair pieces. RF says that turbo mode often keeps the usual outfit; the normal mode lets it go more easily.
- A LoRA without trigger words says so, and shows the tags its file knows.
- A speed LoRA you pick yourself brings its own steps and CFG, so pictures no longer come out burnt.
- RF tells you when a LoRA was made for another model family. LoRAs in the diffusers spelling count as fitting again.

**Editor**

- 15 more edit workflows take a negative prompt.
- Settings you make for one model no longer reach another one: FLUX.2 Klein edits came out burnt.
- The Editor asks what you want to do: change a part or the whole picture, remove something, make it sharp, add space, enlarge or cut out. It then sets up the tool and a fitting model.
- When a task needs a model you do not have, the Editor offers it with its size, graphics memory and licence in place of **Run**.
- Edits by instruction can be limited to a painted area, have a strength that works, and **Change only what I describe** keeps the detail of the rest.
- An example picture can show the exact product or person you want in the edit.
- **Turn into a figurine** makes a collectible 3D figure out of a drawn character and keeps its face, clothes, pose and colors.
- Outpaint continues the picture without gray bars or a visible edge. You choose the sides and the amount.
- **Remove something** takes large things away whole. The Editor says when something is still there or nothing changed.
- The open picture, prompt and painted area survive a reload, and Editor runs show in the Queue with progress and Stop.
- Tools and filters have plain names and show only the settings they use. Text overlay writes Cyrillic, Japanese and other letters.
- Qwen Image Edit keeps the whole picture instead of zooming in.

**3D**

- A 3D character from one drawing: RF turns it into a figurine first, so ink lines no longer become wrinkles, and paints the finished model in the picture's own colors. Needs FLUX.2 Klein; about 7.5 minutes on a 24 GB card. A drawing that shows all sides works the same way, in about 4.5 minutes.
- Loose blocks beside the figure are gone, and generating again gives another model.
- **Add a skeleton** prepares a character for Blender, Godot, Unity and Unreal. **Match the picture's colors** repaints a model you already have.
- The viewer has studio light, clay and wireframe views and saves pictures up to 4096 pixels.
- A 3D figure keeps the character's own face: the figurine made from a drawing gives only the shape, and the paint is your picture.
- Figures are built from your picture alone, which gives the cleanest shape, and stand straighter. **Draw the other sides first** is there for when the back matters more, and is off at the start.
- A sheet that shows all sides keeps long hair whole and uses a drawn right side instead of a mirrored one.
- The viewer shows shape and sharp textures, plays animations, zooms at once towards the mouse, and opens large models as a light copy first.
- Results have 500,000 triangles instead of two million. STL files are 100 mm on their longest side, so slicers no longer see a tiny figure.

**Chat**

- Change a message you sent: the pencil on it, then **Send again**.
- Chat reads real PDFs with tables, drawings and scans, up to 64 MB and 1000 pages, and finds the page you ask about. A protected PDF asks for its password.
- When a model needs a second file to see pictures, Chat asks: download it, or let another installed model describe the picture.
- Stop works at once and keeps the model loaded. Videos, 3D models and sound made in Chat have a Stop button too.
- A video or 3D model uses the picture of the chat, and Chat can make a video again when its own check finds it wrong.
- A chat model that was pushed off the graphics card is loaded again when there is room.
- The optional xllamacpp engine is removed; Chat runs on llama.cpp only. Profiles that used it go on with llama.cpp.

**Video and Audio**

- A video can go from a first to a last picture (**End image**), with Wan 2.2 14B, VACE, LTX and MiniMax H3.
- Your own video, music and 3D models are used. Before, the workflow's stock file ran instead.
- Generating again gives another result in every workflow, and two-stage LTX videos have the size you chose.
- Speech recognition uses the language you choose, Kokoro speaks eight languages with the small package too, and voice cloning asks for the transcript a model needs.
- Editing a song with ACE-Step or Stable Audio uses your recording.
- A video takes the shape of its start picture until you choose a size, and its length is set in seconds.
- **Cancel** also ends a video while it is being decoded, and Turbo on the Video page really runs 4 steps.
- Audio asks what to make, **Speech** or **Music & sound**. Editing sound, video and 3D starts with your goal, then lists the models that can do it.
- Transcripts can be saved as SRT or WebVTT subtitles, and voice cloning can keep the best of several takes.

**Speed and memory**

- AMD cards: the Windows desktop freezes far less while pictures are made, models load about twice as fast, and SDXL, Anima, Krea 2, Ideogram and FLUX.2 need 9 to 18 % less sampling time at 1024x1024 (with **Attention implementation** on Auto).
- Chat models start faster on Radeon cards under Windows: on an RX 7900 XTX, gpt-oss answers after 0.8 seconds instead of 2.6.
- Models that do not fit on the card stay in RAM instead of being read from the disk at every step, on PCs with 24 GB or more.

**Models and downloads**

- **Create with this model** or **LoRA** starts from the Models page, and searching installed models is instant.
- **Show mature content** is one switch in Settings, off at first. Until then mature previews are blurred.
- Every model folder can be changed separately for Images, Video, Audio and 3D.
- A small library update no longer downloads PyTorch and ROCm again, and interrupted downloads go on where they stopped.

**App and files**

- ComfyUI's working files now stay in RF's cache. Previews are cleared when a run ends, leftovers of stopped runs at the next start, and **Settings → Maintenance** clears them at once.
- **Delete** in the Gallery moves files to the Recycle Bin, or the trash on Linux. A drive without one says that the file is gone for good.
- The first start works without Git, repairs an interrupted install, and falls back to the processor when an AMD or Intel card cannot be used.
- The desktop app asks before it closes while something runs, offers **Restart** when its backend stops, and can connect to RF on another PC.

**API and security**

- Ordinary OpenAI clients work with the API, and jobs from other programs show in the Queue, where you can stop them.
- Other web pages cannot use RF through your browser. For a domain name of your own, set `RF_ALLOWED_HOSTS`.
- Guests see only what works for them, and no longer the work of the person signed in before.

**Fixes**

- **Open in Editor** opens the picture you asked for, not the last one.
- A longer video or larger batch is no longer taken for a full graphics card and started twice.
- Deleting the profile RF started with no longer removes the sign-in accounts and API keys in use.
- On a PC with two graphics cards, a program on the other card no longer limits RF.
- Updating a Git copy through `RuinedFooocus.bat` no longer starts RF a second time.
- After a graphics driver failure RF says to restart instead of hanging.
- ComfyUI updates are no longer rejected because of RF's own nodes.
- Linux with an AMD card starts again after its first install.

### 22.12.2026

**LoRAs**

- Characters keep their hair, eyes, ears, horns and accessories in any outfit: RF uses the looks, trigger words and strength their maker gives on Civitai.
- The maker's looks and outfits are presets you can edit. The usual outfit is added only when your prompt names no clothes, and **Character only: your own clothes** turns it off. Some LoRAs still show parts of their outfit; a lower strength (about 0.65) helps.
- Several characters in one picture: each LoRA gets its own side and its own text, so faces and clothes no longer mix.
- RF says when two LoRAs draw the same character and offers to share the strength.

**Images**

- Pictures up to 4096x3072: Hires fix refines them in tiles, without blotches, wobbly lines or seams. A 4096x3072 anime picture took about 85 seconds on an RX 7900 XTX.
- 256 styles, 65 of them new (64 anime looks and "Character from all sides"), each with a new preview picture. The list shows all of them.
- Artify styles name their own style and no longer send unfilled placeholders to the model.
- Refine faces (off by default) draws every face again on its own, which sharpens small faces.
- Words can change while the picture is made: `[cat:dog:0.5]`.
- Models run with their maker's recommended steps, CFG and sampler.
- Paste another picture's generation settings into the prompt box to use them. Save your own sizes.
- Image to prompt writes for the model you choose (Ideogram, Anima, SDXL, Illustrious, Flux, Qwen Image and others) and recognises anime characters.
- Turbo follows the negative prompt in its first steps: better hands and less made-up text. Before, it ignored the negative prompt.
- Hires fix with Turbo draws clean lines instead of jagged or blotchy ones.
- A workflow's Turbo LoRA is applied once, also when you choose it yourself.
- **Undo prompt change** takes back baked styles, a rewrite or a described picture.
- A saved PNG gives what you tick: the model with its LoRAs, the sampling, the size.
- **Save current defaults** also keeps styles and LoRAs.
- One Button Prompt can write a new prompt for every picture, with your own presets. Image number 0 keeps generating until you stop it.

**Edit & Inpaint**

- **Use as mask** turns a result, such as a cutout or a segment, into the mask for inpainting; the brush can correct it.
- Crop to a painted part works, crop has a position, and pad shows its margins and feather.
- Face landmarks is gone: it did not make a better picture.

**3D**

- A 3D character from one picture that shows all sides: RF finds the front, side and back itself (Pixal3D, Hunyuan3D multi-view).
- 3D quality: High and Best keep hair, buckles and eyes, with an 8K texture. Best takes about 6.5 minutes on a 24 GB card.
- Redraw the face, in Process & Texture, repairs smeared eyes. Thin dark lines can stay near the eyes.

**Video**

- Wan 2.2 5B has a Turbo mode: a 2 second clip in about 45 seconds instead of 3.5 minutes on an RX 7900 XTX. Decoding is sized to the free video memory, so the desktop no longer freezes.

**Chat**

- Voice chat: speak to Chat, hear its replies, or talk hands-free, in every app language.
- Conversations survive a reload, with Recent chats. A context meter, automatic compaction and memory notes keep long chats working, also with small models and a 4K context.
- Chat reviews the pictures, videos and 3D models it made and can make them again. It no longer shows another job's result as its own.
- Faster: speed settings per graphics card, Auto context, drafter models, and tool turns that cost about half the tokens.
- Edit pictures by instruction with FLUX.2 Klein, MOSS and other edit models.
- Choose the assistant Chat starts with. RF asks before it deletes an assistant.

**Models and downloads**

- Settings has a Model Library: every model file, what it belongs to, and a cleanup that can be undone.
- Model detection recognises LyCORIS, hypernetworks, upscalers, text encoders and split chat models, and says why it kept a file.
- Pages offer the parts a model lacks, with size and memory use. Downloads keep their owners after a restart, can be retried, and have a speed limit.
- Offline mode refuses every way to start a download.
- **Compare on this PC** draws the same picture with two models and shows time, GPU memory and both results.
- One model type can use several folders: add, reorder or remove them in Settings.
- Ideogram LoRAs no longer show for every model.

**App**

- A queue panel shows every running and waiting job with its preview, also on a phone.
- Edit models are on Edit & Inpaint and video upscalers on Process.
- Damaged settings files and broken web answers no longer stop RF.
- The anime tagger runs on AMD, NVIDIA and Intel graphics cards when there is room: 0.35 seconds instead of about 2.5 on an RX 7900 XTX.
- Faster start, and pages that fit a phone.
- Template titles, style names and option texts are translated into all 16 languages.

**First start, audio and Intel graphics**

- A new install says what the first Generate downloads, and a downloaded model brings the text encoder, VAE or projector it needs.
- audio.cpp: 162 model families verified on an RX 7900 XTX, sorted into Supported, Experimental and Not supported. Families that Vulkan cannot run use audio.cpp's ROCm build on AMD.
- Intel integrated graphics (Iris Xe, UHD) make images through OpenVINO: Anima, SDXL, SDXL Turbo and PixelDiT.
- RF brings its own workflows for Cosmos, Mochi, Stable Cascade, PixArt, HunyuanDiT and SVD.
- Chat, MCP and the API share one set of tools and one access policy.
- The backend console can be docked, floated and filtered. Maintenance clears every cache and the logs.

### 16.12.2026

- **Preset speaker voices:** a dialogue speaker can be one of Kokoro's 54 voices instead of a recording; Chat picks them when asked for a spoken dialogue, and MCP's `generate_media` takes them as `speakers`. Fish Drama 3 takes up to sixteen speakers.
- **Several speakers in one clip:** audio.cpp dialogue models (VibeVoice, MOSS-TTSD, Fish Audio S2 Pro, Fish Drama 3) get **Speaker voices**: a recording per speaker (with its transcript for Fish), in the order the text tags them, and the prompt box shows each model's tag format. The Audio model list shows the languages each model speaks, and Language is a dropdown of the model's own languages.
- audio.cpp model downloads are written to the disk before they are installed; a crash right after one left a damaged Fish Audio S2 Pro.
- **Chat makes video, 3D, music and speech:** with Auto images selected, a Chat model with tool calls can start these with any installed model, using the attached or latest picture where a model needs one. The job shows in the reply, then as a player or 3D viewer. MCP has the same as `list_media_models` and `generate_media`.
- The 3D viewer shows models **As painted** by default (the texture as made, unlit); **Lit** lights them. Lit shading made image-to-3D faces look blotchy.
- Hunyuan3D 2.1 is listed in the 3D model list and runs from it; Process & Texture starts UltraTex with the model's own picture; **More models** in the Video, 3D and Audio pickers opens their downloads.
- The desktop app shows 3D textures (its security policy blocked them) and opens Draco- and meshopt-compressed models.
- The Windows installers now carry the app itself and unpack it on first start; an update replaces only the app files and keeps the installed runtime, models and settings. setup.exe speaks all 16 interface languages.
- **Settings → API & Security:** API and MCP switches, network access, owner and guest accounts (guests can generate with any installed model, LoRA and embedding), API keys with their last use, live connections, and blocking an address. MCP offers three tools: list models, show settings, generate an image.
- **Model folders by medium:** `models/images`, `video`, `audio`, `3d` and `chat`, each with its own checkpoints, LoRAs, upscalers and other parts. Downloads go to the right one. Files dropped into `models/autodetect` are moved automatically, recognised by their ComfyUI workflows, Civitai's base model or their own weights (a renamed Anima model is still Anima). Existing folders are sorted on first start; **Settings** can turn automatic moves off. Custom model folders get the same layout, and Windows long paths are handled.
- **Models page:** Images, Video, 3D, Audio and Chat tabs, each with its own model types and download sources.
- **Gallery:** All, Images, Videos, 3D and Music & audio tabs; a large viewer (double-click) with full screen; 3D cards show a picture of the model. The 3D viewer opens meshopt- and Draco-compressed GLB files and says when GPU memory is too full to show textures, with **Free GPU memory and retry**.
- **3D:** Hunyuan3D 2.1 cuts the subject out of its picture first; UltraTex textures meshes without a viewport. Pixal3D from a clean full-body picture is close to commercial image-to-3D results.
- **3D mesh tools:** optimize a model into a lighter mesh with its colours, materials and detail baked on, new UVs and textured studio renders, on ComfyUI's mesh nodes. [Sculta](https://github.com/wrong-nebula/sculta) (installed from **Settings → Hardware & Runtime**) inspects meshes and exports STEP and 3MF, and does the mesh work on the CPU when there is no GPU. Optimizing a 142,000-triangle model takes about 1½ minutes on an RX 7900 XTX.
- Each model keeps its own sampling settings; turbo models such as Krea 2 run their own steps. Profiles that still named SDXL or SD 1.5 as the default switch to Anima.
- The API refuses fields it does not know and names the right one, instead of ignoring them.
- The sidebar's downloads button opens a list of downloads with each file's name, progress and speed, and **Pause**, **Resume** and **Stop**, instead of switching to Models. Stop deletes the partial file. Hugging Face downloads run in their own process so Pause and Stop end them at once.
- Downloads are written to the disk before they appear in the models folder, so a crash or power loss right after a download no longer leaves a damaged model. When a workflow fails, RF checks the model files it used and names any that are damaged.

### 15.12.2026

- First release of the **desktop app**: a Tauri window (`RuinedFooocus.exe`) with a React interface over RF's FastAPI backend, replacing the browser interface. Windows downloads: an installer (`.msi` or `-setup.exe`), or the portable zip, which now carries `RuinedFooocus.exe` next to `RuinedFooocus.bat`.
- Workspaces for Images, Video, 3D and Audio, each with Generate and an Editor. Every model runs on ComfyUI's own official workflow; audio also runs on audio.cpp (speech, voice cloning, recognition, music, effects and more).
- Workflow settings that need a picture have their own large editors: crop regions (checked against the real source image, with **Fit regions to the source**), box layouts, tone curves and palettes, with zoom for precise placement.
- Automatic says when no workflow fits the inputs and why, and takes you to the missing input. Reference images without an input image are refused instead of being dropped.
- The Editor runs ComfyUI tool workflows that save several images (the colour adjustment showcase), keeping the result of the settings you changed.
- **Settings → API & Security:** turn on the API, MCP and network access; add owner and guest accounts; create API keys; see active connections and signed-in browsers; sign them out or block an address. The desktop app can ask for an owner password when it opens.
- A page that fails shows its own error with **Reload this page**; the rest of the window keeps working.
- Each image family was checked on an RX 7900 XTX for this release: Anima, NovaAnime, Ideogram 4.6, Krea 2, SDXL, Qwen Image and Qwen Image 2.1.
- Release builds now come from GitHub Actions (`.github/workflows/desktop-release.yml`).

### Desktop app history

- Replaced the Gradio web UI with a native **Tauri v2 + React 19 / TypeScript / Tailwind CSS v4** frontend (`frontend/`) backed by a reworked **FastAPI + WebSocket** server (`ruinedfooocus/server/`).
- Restored full Create, Editor, Gallery, Models, Chat (`llama.cpp` / `xllamacpp` + vision projectors + attachments), and Settings parity over REST (`/api/v1/*`) and real-time WebSocket events (`/api/v1/ws`), including ComfyUI workflow options, sampling dropdown choices, Hires fix, ControlNet / Reference Adapters / Scheduled LoRA / Hypernetwork / GLIGEN, Prompt tools, and Online/Offline mode switching.
- Restored project-folder asset & output behavior: automatic Gallery background/initial scan of `outputs/`, normalized Windows folder filtering and sorting, working ComfyUI template `.webp` and installed/catalogue artwork serving, resolved project paths in Settings, and resilient stage preview loading (`init_image.png` + preloaded step previews).
- Matched the original RuinedFooocus visual identity (`#141414`/`#1b1b1b`/`#1e1e1e`/`#262626` obsidian charcoal + `#e05a1b` accent, diamond `RF2` stone logo, segmented inspector tabs, custom dark `RfSelect` dropdowns, and the **Supported on this PC** interactive hardware matrix for ROCm / CUDA / XPU / CPU / Vulkan / ONNX Runtime).
- Current verification state and remaining hardware/Tauri acceptance tasks are documented in `docs/tauri-migration.md`.

### 13.12.2026

- Images are now made by ComfyUI's own official workflow templates, run inside RF. RF picks the template for the selected model's class, fills in the prompt, size, seed and your options, and downloads any file the template needs. New models and features arrive with ComfyUI updates. RF's own image pipeline is gone.
- Models without an official ComfyUI template are no longer offered: Stable Cascade, SD 2.1 unCLIP, InstructPix2Pix, AuraFlow, PixArt, Hunyuan-DiT, HunyuanImage 2.1, Cosmos Predict2, PiD and the stable-diffusion.cpp engine. SDXL derivatives (Illustrious, Pony, NoobAI) run on ComfyUI's SDXL template.
- Background removal uses ComfyUI's BiRefNet instead of ONNX models.
- Create's **Model options** come from the model's workflows: each option (for example Ideogram's magic prompt or Anima's turbo mode) appears once and applies to every mode that has it, with the model's own settings under Advanced.
- **Model defaults** runs the workflow's own sampling; **Own settings** applies yours. The buttons for saving, refreshing and removing per-model sampling recommendations are gone, because workflows never used them.
- The progress bar follows the workflow's own steps. A magic prompt shows "Writing the prompt · N tokens" while it writes, instead of a bar crawling against its token limit.
- Saved images record the sampling the workflow actually ran, so **Reuse full setup** reproduces the image. Gallery's **Use prompt** and **Reuse full setup** fill Create, which settles in about 3 seconds.
- Chat loads the selected model when you send the first message; there is no separate Load step.
- More options: **Native layout and attention** is now **Layout boxes and hypernetwork**. Saved power-up presets for tools that no longer exist are removed when the app starts.

### 06.12.2026

- This is the first stable release, published on the `main` branch, which replaces `development`. A checkout still on `development` with automatic updates turned on keeps updating from `main`; to switch by hand, run `git fetch` then `git switch main`.
- Add a Windows portable download: extract it and start `RuinedFooocus.bat`, with no Python or Git to install. It carries python.org's Python 3.12.10, and the first start installs the image runtime for your GPU into its own folder. The folder can be moved afterwards.
- Every catalogued image model now runs with its own Model Defaults. Each was downloaded at its pinned checksum and generated on the GPU, and the recipe records where its settings come from: WD 1.5, both WD 1.5 UnCLIP variants, InstructPix2Pix SD 1.5 and SDXL, PixArt Alpha and Sigma, HunyuanDiT 1.0 and 1.1, HunyuanImage 2.1 and its refiner, Zeta-Chroma, Flux Kontext, Flux Fill and PiD.
- Fix PixArt Sigma images coming out burnt and noisy: it now decodes with the SDXL VAE it was trained on (Alpha keeps the SD 1.5 VAE).
- Fix WD 1.5 and both UnCLIP checkpoints failing with a shape error when Dynamic VRAM is on. These files leave out a text-encoder layer they never use, and ComfyUI created the missing weight in the wrong orientation.
- InstructPix2Pix now uses the publishers' image guidance (1.5) as well as CFG. SDXL InstructPix2Pix used to ignore the source picture almost completely.
- Flux Kontext and Flux Fill now get the guidance their workflows use (2.5 and 30); before, both ran at 1. The CFG range now goes up to 30.
- PiD restores a picture to four times its size (1024 to 4096), and a recipe can set the sampling shift, which Zeta-Chroma needs (8).
- Every catalogued upscaler now has a verified size and SHA-256, so a damaged or swapped download is refused before it loads. Uploads older than a day are cleared when an account's upload space is full, the last-image API returns a clear error for unreadable images, Chat URL contexts must be http(s) and UTF-8, and malformed request sizes are rejected.
- The download catalogue now lists image models first, then LoRAs and other add-ons, supporting components and Chat models. Entries whose publisher provides no picture no longer look identical: the placeholder is dimmed and names what the entry is (the model family for image models, the factor for upscalers, otherwise the category). Publisher pictures also arrive sooner. Only about one publisher repository in five contains a picture, so many entries will keep a placeholder.
- Start much faster: a launch that took 46 seconds on a warm disk now takes about 20 (measured on Windows with an RX 7900 XTX). The interface is now built once instead of being rebuilt each time a part of it was added, the check of the installed PyTorch packages is remembered until those packages change, and background removal loads its library on first use. Startup also says when it is loading the image runtime, so the quiet phases no longer look stuck.
- Fix image tools failing to load in a brand-new data folder that has no settings folder yet.
- Benchmark pair now also reports the GPU memory in use with each file. On a second model (JANIMA) the INT8 copy was about 6% faster, used 2.4 GB less GPU memory and gave almost the same picture.
- Pin FastAPI and python-multipart in the base install to the releases the API extras name, so enabling `--api` can no longer disagree with what is installed.
- Fix `--api` refusing to start offline in a current environment: its FastAPI and python-multipart pins were older than the releases the interface already installs (now 0.165.0 and 0.0.34 on Python 3.11 and later).
- Prompts are no longer written to the profile: Save current defaults stopped saving the prompt and negative prompt into settings and clears text saved there before. After a review of every storage location and outbound request, prompts exist only in an image's own metadata and in the disposable cache folder, and nothing sends them over the network. The user guide lists what each folder holds.
- Finish the Editor side of the panel rework: the Editor's Generate action is now Power-ups and runs the tool chosen there on the image, and it no longer starts a new image from a prompt alone (it asks for a tool or points to Create). Choosing an edit action keeps the Edit tab open instead of jumping to the generation settings, and Power-ups now sits next to Models in the tab row.
- Add GPU-optimised model copies: Checkpoint tools can write an INT8 copy of a transformer image model (Anima, Flux, Qwen and similar) for the INT8 kernels the runtime has for AMD and NVIDIA GPUs, and Benchmark pair times it against the original on your machine. On an RX 7900 XTX the Anima copy was about half the size and about 7% faster; the same seed gives a different image with it. The original file is always kept.
- Rework the Create and Editor side panels. Create now has Main (model, size, an Upscale switch that shows its options and the resulting size, then the model's settings, styles and the rest), Models (the installed-model browser with previews, LoRAs and embeddings, moved here from the Models page), Power-ups (image to image, guides and other additions, previously Editor-only), Prompt tools and Details. The Editor opens on a new Edit tab holding its image source buttons, actions and tool options. A size chosen in Create is now the size that is generated and upscaling multiplies it, for example 1024 × 1024 becomes 2048 × 2048 at 2×.
- Rewrite all 118 bundled styles so they work on current models, not only SDXL: each now leads with the medium, describes the look in plain words and uses the tags Anima and Illustrious models know. Checked image by image on Anima and Flux 3 Klein; styles such as pixel art, watercolor, isometric, comic book, manga, stained glass and the papercraft set now change the picture where they used to do little.
- AMD FSR 2, 3 and 4 now set themselves up on first use: the application downloads the pinned AMD FidelityFX SDK files from AMD's repository, verifies them and builds its helper once (needs the Visual Studio C++ build tools; FSR 1 needs nothing). Fix plain HTTPS downloads failing as incomplete when the server compresses the transfer.
- Switching the image model or the interface language now updates the panels in fewer, combined requests (a model switch went from 64 requests to 43).
- Fix automatic model downloads being rejected after completing ("Transport returned an artifact outside its staging directory") when the data folder has a long path.
- Update the AMD image runtime to ROCm 10.2 with Torch 2.15.0 (the same Torch line as the other runtimes). It needs AMD Software 26.11.2 or newer on Windows; `--rocm10` installs or repairs it.
- Prepare a Gallery page's thumbnails on several threads, so a first visit with large images loads several times faster.
- Fix online starts being refused with "Native runtime is imported" whenever a numpy update was pending, choose the only installed Stable Cascade Stage B automatically, fix the layered-image path failing on a ComfyUI circular import, and make step previews and PNG saving cheaper for large outputs.
- Clicking Generate in the Editor while an image tool is active now leaves the tool; the click used to do nothing because Generate was already highlighted.
- Show an image tool's options in about two seconds instead of six or seven after it is picked in the Editor: the panels that react to the selection now update in a few combined requests instead of one request each.
- Show the selected download and its button above the model cards instead of below the grid, and list Settings search results by matching field before falling back to a matching section.
- Interface audit: the saved language now applies from the first frame, the Gallery no longer lists the worker's live preview files (and they are removed after each run), a rewrite preview that comes back unchanged is reported instead of offered, Model Defaults shows a readable table in the narrow panel, the Details tab labels its metadata box, and Settings search shows button names correctly.
- Use six desktop sidebar destinations: Create, Editor, Gallery, Models, Chat and Settings. Keep the shared image draft, group optional upscaling and advanced Create controls, and separate Installed models from Download.
- Preview available themes immediately and Save the profile choice for later launches; keep Settings profile actions at the page end with a desktop bottom bar, expose the host folder dialog beside in-page folder browsing, and use derived Gallery thumbnails while retaining originals for image actions.
- Bound the derived Gallery thumbnail cache, add its Maintenance size/clear controls, and keep active copies safe from cleanup. Preserve image orientation and original files.
- Keep Gallery image actions tied to the latest page and selection when requests overlap.
- Use sentence-case labels and the Gallery name consistently in Create, Gallery, Settings and maintenance messages, and keep the Create/Editor side tab bar in justified rows.
- Size the phone image viewer to the screen width, name the Chat assistant portrait for assistive technology, and align the Gallery search row with other controls.
- Run background removal, upscaling and depth maps from Gallery and Editor without an installed image model, fill the frame when composing with Crop framing, explain a missing image model or Chat model in plain words, and hide the prompt-processing switch on actions that ignore the prompt.
- Fix the AMD driver timeout in SeedVR2 restoration on Windows ROCm, use Depth map results for guided editing with an automatically chosen installed depth ControlNet, show the next step after a background is selected or generated, and offer the default image model download on Create when none is installed.
- Add photo adjustments to image effects (Saturation, Vibrance, Exposure, Midtones, Temperature, Tint, Hue shift, Sepia, Vignette) and AMD FSR as a resize interpolation with a version choice: FSR 4, 3 and 2 through AMD's own runtime on supported GPUs, and FSR 1 on any device.
- Add Auto contrast, give mask-by-colour a tolerance so it works on photos, and stop asking for a manual ControlNet choice before using a map for editing.
- Add a paint canvas with brush, eraser, layers and crop handles whose result is an undoable Editor step, Straighten by any angle, Levels, Auto color, noise reduction and AMD RCAS sharpening.

- Keep image-only CPU selection separate from global CPU through bootstrap, avoid reloading Chat after sharing the selected model, refresh backend install states automatically, and show certified Windows ML alternatives on failure. Real DirectML/Bria and WSL ROCm Chat checks passed; Windows ML MIGraphX/Bria still times out and recovers on CPU.
- Show a **Supported on this PC** table in Hardware & backends and choose backends for ComfyUI, llama.cpp, xllamacpp, ONNX Runtime and Windows ML, filtered to the detected GPU and OS; install vendor ONNX Runtime builds (CUDA, OpenVINO, MIGraphX) and the selected xllamacpp wheel from Settings; detect AMD and Intel GPUs on WSL through the Windows host; keep an installed Intel XPU build instead of reinstalling it on every start; fix saving the XPU image backend.
- WSL with AMD: keep image generation (ROCm 10.1) and llama.cpp (ROCm 10.0) on the GPU, enable DXG detection for older ROCm runtimes, and stop offering the xllamacpp ROCm 7.2 wheel beside ROCm 10 PyTorch, where it crashes.
- Support Intel Arc and Core Ultra GPUs: pinned PyTorch XPU wheels selectable in Hardware & backends, recognised XPU installs, the official SYCL llama.cpp build for Chat, and no startup failure on laptops with an AMD GPU plus a Core Ultra iGPU.
- Translate every tab name, card list and status line when the UI language changes, including Settings tabs opened later.
- Add a **Settings → Hardware & backends** tab showing detected GPUs and active runtimes, with hardware-filtered backend choices for image generation, Chat (`llama.cpp`) and background removal, a reversible **Use CPU for everything** switch, and explicit runtime install/switch actions that respect CLI and environment overrides.
- Accept short LoRA names in prompts (`<lora:realismenhancer>`, optional weight, any case or unique part of the file name) and in the API; apply a LoRA selected as a card and typed in the prompt only once.
- Send negative embeddings (lazyneg, lazyhand, EasyNegative, ...) to the negative prompt on card activation; pick up new embedding files and trigger words without a restart; keep double-click activation from being dropped.
- Make the same prompt, seed and LoRA give the same image regardless of the previous job by settling LoRA-patched text encoders under DynamicVRAM.
- Style Generate/Settings Save as primary and Stop/remove as stop actions, explain LoRA and embedding names in the browser help, and fix the LoRA list crashing with an empty search.
- Keep Library actions on screen on phones with a labelled Slideshow button, give accordion headers and image toolbars touch-sized targets, and stop truncating prompt tool choices in narrow layouts.

- Keep Random Prompt and configurable One Button separate, preview changes before applying, restore indexed nine-candidate variations and preserve explicit prompt generation from replacement switches.
- Cache immutable prompt datasets and artist indexes, preserve custom override ordering and seeded choices, and remove the duplicate token dictionary without changing canonical data.
- Save settings and folder profiles with recoverable paired-file transactions; expose startup preferences, native compute provenance and distinct Save as / Use next launch actions.
- Add client-local UI language selection, validated English fallback and five draft core translations without changing prompts or model identifiers; prevent native toolbar translation markers leaking into accessible labels.
- Discover textual-inversion embeddings in configurable folders, including existing models/embedding files; use native ComfyUI loading and avoid inheriting the preceding LoRA's weight.
- Deduplicate overlapping Library folders; add maintained user, settings, prompt-data, localization and developer guides.

- Separate UI panels, launcher activation and legacy retirement in feature history; retain packaged prompt/wildcard data and restore Canny threshold regression coverage
- Recognize direct launch.py instances during port-conflict handling; correct stale tool imports and prompt-variation hints

- Honor offline/install-skip settings in optional ONNX installation and native CUDA builds; reject incomplete performance commands without saving partial presets
- Include bundled templates, language data and images with their consuming features; validate resource prerequisites and isolate CPU feature tests

- Pin Pillow 12.3.0 with Gradio 6.31.0; document Pillow 13's pending security fixes and Gradio's upper bound, retaining compatible Python and GPU environments

- Keep original uploaded files in Create's main preview and gallery instead of silently converting transparency, palettes, grayscale or 16-bit pixels to RGB

- Use neutral borders for explicit-size fitting to avoid stretched-edge streaks, preserving source framing and unpainted inpaint padding
- Preserve standalone upscale PNG/EXIF/ICC metadata; retain native ComfyUI alpha processing
- Honor CPU/GPU/NPU during explicit Windows ML provider acquisition, preserve old explicit provider choices and show initialization failures during CPU recovery; keep vendor automatic selection and compiled-model cache reuse disabled
- Record bounded AMD image/native-comparison results separately from semantic quality and driver stability; defer heavy additional qualification while power is limited

- Honor explicit image output sizes with uniform fitting/padding instead of implicit cropping; add the same framing option to the UI and keep source/mask geometry aligned

- Add explicit isolated Windows ML catalogue acquisition and CPU/GPU/NPU device selection for AMD, Intel, NVIDIA and Qualcomm providers; retain CPU recovery, exact device identities and offline policy, with automatic vendor selection/cache reuse disabled until qualified
- Deprecate DirectML and remove ONNX DirectML from automatic fallback selection; retain explicit legacy choices without downgrading modern runtimes
- Expose restart-bound native precision/attention/compiler controls with Auto defaults and CLI precedence; reuse ComfyUI task cleanup so CPU tasks never probe CUDA

- Make the 25 source-reviewed language weights and their 19 exact vision projectors selectable in Chat; preserve previous download identities, selected models and explicit-download behavior

- Stop native CPU Chat requests from running accelerator device enumeration; retain CPU offload flags and GPU-request validation

- Reuse one checksum-aware payload-total helper for Chat and conditional image components; distinguish published/local sizes, preserve unknown totals and embedded-component behavior, and replace the eight-column inventory/880px minimum with a compact sidebar view and collapsed source details

- Explain the active image backend, compiled HIP/CUDA component, ROCm wheel SDK and initialized/requested compute state in Runtime settings without extra device probes

- Show refreshable Chat model/conditional-projector file presence and unique missing payload totals, keep unknown or mismatched sizes unresolved, and fit evidence columns inside the sidebar

- Align AMD installer targets with published bundle extras and current platform matrices: add gfx1153 APUs and Linux MI100/MI200/MI350, retain experimental/platform exclusions, and remove the obsolete RDNA 4 roadmap warning

- Limit the wide-head ROCm attention workaround to gfx11 and unknown architectures, keyed by the tensor device; retain native SDPA on other recognized AMD GPUs

- Preserve RGB at soft background-removal edges using native straight alpha; retain explicit matting/cutout options and the transparent-input guard

- Bind the qualified rembg Bria preprocessing dimensions consistently for native, CPU-recovery and isolated ONNX sessions, without changing the selected model or uploaded image dimensions

- Reuse the pinned ComfyUI automatic CUDA allocator policy before Torch initialization, including its legacy-device blacklist and autotune handling; preserve explicit allocator settings and WSL ROCm protection

- Stop fresh automatic torch-directml selection from downgrading the main environment; retain explicit legacy selection and declared-compatible installed packages, without changing ONNX DirectML fallback

- Expose verified Chat-default opt-out and blank-preserving sampling overrides in Runtime settings, shared by Chat, image review and prompt enhancement; retain saved values when the form reloads

- Add selection-preserving Chat model filters and attributed model/bundle evidence; retain exact quantization when dismissing the model menu or switching filtered library views

- Add bounded opt-in 2048-pixel PNG vision transport beside Chat reference/review controls and in the review API; preserve Standard defaults, source pixels/metadata and proportions, share the review encoder, and fix in-memory EXIF orientation handling

- Load Chat vision projectors only for explicit image or persistent-vision requests, include load mode and file identity in reuse checks, snapshot settings during loading, verify automatic projector pairs, and restore the previous mode after temporary review

- Share content-verified Chat sampling and task-specific reasoning across UI/API/completion/rewrite/enhancement routes, retain explicit zero/false overrides and native tool templates, and remove filename-only LFM3 defaults

- Preserve exact Chat model/quantization selections across refresh and library views, include vision language weights without projectors, explain source-qualified runtime/task support, and check actual GGUF architecture before loading; automatic projector pairing requires verified content identity and reuses the shared hash cache

- Centralize runtime bundle versions, update modern CUDA 13.2 to publisher-compatible Torch 2.15 / vision 0.29.2 / audio 2.11.1, and add explicit `--legacy` NVIDIA selection with offline safeguards; preserve the matched AMD bundle

- Repair the Qwen3 4B encoder binary URL and pin the historical Heretic-v2 weight/projector pair while preserving local filenames and installed copies

- Add lazy source-bound model annotations outside the download catalogues, with distinct language weights/components, proposed artifacts and attributed benchmark protocols; metadata cannot replace downloads or certify GPU execution

- Restore responsive Library thumbnail grids with complete images and bounded desktop action panels; use supported Gradio gallery column/row values in Library, saved setups and LoRAs. Let slider values and reset buttons grow with enlarged text

- Refresh compatible Python/runtime and formatting dependencies while preserving the AMD Torch bundle and older-platform markers; remove unused DiskCache. Retain Gradio-compatible Pillow, MCP and Pydantic versions

- Preserve dirty native backend checkouts and use safe checkout for pinned updates, including concurrent-edit conflicts

- Move advanced encoder/VAE overrides from Settings to the Models component inventory with their own profile save action; retain independent automatic sampling-shift reset in Settings

- Decouple settings storage from app/UI imports, isolate mutable profile defaults, preserve saved values and use neutral styles for fresh generation profiles; retire the unused advanced-mode default while retaining legacy LoRA migration

- Move prompt variation into Prompt tools with separate preview and apply actions; retain Words/One Button choices without automatic generation, image-count changes or unrelated CLIP-subword mutation

- Package official wildcards and the example generation preset under resources, retain custom/legacy precedence, cache wildcard choices by file identity and correct the GFPGAN restoration folder guidance

- Use official LFM3 1.7B Q4_K_M as the small shared Chat/prompt default with first-use download, overridable sampling/reasoning defaults and retained advanced/saved model choices; structured enhancement additions keep original text, strip prefilled reasoning and reject altered quoted labels. Use supported-language examples instead of Ukrainian-specific regression fixtures

- Clearly label creative rewrite presets and keep the rendering-detail preset faithful to literal input instead of teaching it to invent actions or settings

- Preserve distinct local GGUF identities across configured folders, reject ambiguous filenames, exclude projector files and recommend GPT-OSS for unconfigured Chat profiles without changing saved model selections

- Replace GPT-2 Flufferizer and standalone T5 SuperPrompt enhancement with the selected local Chat model; migrate legacy selections once per request, keep enhancement off by default, preserve downloaded weights, and remove obsolete engine assets/tests while retaining UTF-8 and prompt-preservation coverage

- Update native llama.cpp to b12110 and its optional isolated CUDA build toolchain; validate migrated CUDA labels, use native reasoning templates, honor offline installation policy, and install XLlamacpp only when selected with upgrade-safe backend markers outside package metadata

- Refresh pinned ComfyUI and GGUF image backends with matching comfy-kitchen support; retain required CPU/DirectML and bounded-prefill compatibility, and expose actionable warnings instead of suppressing every user warning

- Share wildcard discovery between autocomplete and expansion; accept scalar or list roots and resolve relative user paths against `RF_DATA_DIR`, with deterministic user overrides

- Add `--skip-dependency-install` consistently to both launch paths, retain the hidden old alias, preserve pending repairs and allow supported Linux XPU selection

- Add Library prompt/full-setup reuse and original-image edit/inpaint/upscale/background-removal handoffs; isolate page selections per session, validate cached model/LoRA identity, clear stale references, preserve denoise and restore preset-hidden controls

- Group styles under non-selectable categories; keep filtered selections, apply styles on Generate, separate prompt processors, and add preview/bake/undo with original prompt and style provenance in PNG metadata

- Move Models beside Generation inside Create; use cached publisher names and versions while keeping file identities, and reject stale gallery selections

- Keep category headings out of style selections, preserve prompts with empty templates, and load custom style overrides without rewriting user files

- Put image model selection directly above Saved settings (PNG) in Generation; explain reusable PNG recipes and name their selectable setting groups clearly

- Image-first Create layout: preview above the prompt/Generate controls, image model selection at the top of the right sidebar, and stacked controls on narrow screens

- Source ZIP builder records exact source/backend revisions and excludes user data and weights; archive launches skip Git updates, source updates preserve local work, and runtime caches/reinstall requests follow the writable data directory
- Fresh installs show missing checkpoints clearly and provide an explicit default-model download; refreshing files updates the Create model selector without losing its current selection
- Include the moved One Button presets/style dataset and preserve bundled PNG preset discovery with separate user data, without overwriting custom files

- Pinned developer formatting for owned Python, Markdown, JSON, CSS, HTML and JavaScript; executable Python and JSON values checked for preservation, with model/tokenizer/data/vendor files excluded

- Task-based Create, Chat, Library, Models and Settings navigation; model/prompt controls first, grouped preferences, browser-specific text sizing, explicit generation-default saving and opt-in startup weight loading
- Prompt rewrite and enhancement share the serial local chat worker; rewrite preview/apply/undo protects user edits, and Chat exposes its per-message image-tool permission
- Organize source by feature and backend under `ruinedfooocus`; separate bundled assets/defaults from user content, with legacy assistant/rewrite preset overrides preserved and explicit writable-data paths
- Installers for NVIDIA CUDA, AMD ROCm 10.1 (Windows, Linux and WSL), DirectML and CPU, with validated PyTorch bundles and `RuinedFooocus.bat`/`RuinedFooocus.sh` launchers
- Removed obsolete upstream portable setup helpers, their test/wrapper, the embedded-Python builder and Conda environment file; PyTorch switch/reinstall/freeze instructions are inline in the readme
- Local chat models run on native llama.cpp with a Vulkan, ROCm, CUDA or CPU backend; chat bots gained vision, image generation with an optional reference and a browser Python runner
- Rewritten chat bots that work offline, and new prompt-rewrite presets for local chat models
- Prompt enhancement uses the Chat bots model and keeps your prompt; Erniehancer is replaced by the "Local chat model" style
- One Button Prompt formats follow the checkpoint: SD/SDXL tags, Illustrious/NoobAI/Pony tags, Anima and natural language
- Renamed the bundled Weird Hats preset, migrating its old saved name without replacing custom preset edits
- Preserve distinct custom presets when both old and new names exist, and tolerate missing bundled anime defaults
- Native image edit in Image tools, chat and the API on edit-capable checkpoints, with image-to-image as the fallback
- Checkpoint tools: inspect, check weights and create FP16 copies; clear messages when a model cannot load
- Keep checkpoint conversion destinations protected from overwrite on no-link filesystems and remove partial copies after write failures
- Removed unused merge-recipe handling, legacy YAML checkpoint configs, style-model/merge-cache placeholders and merge artwork; native ComfyUI loading and checkpoint tools remain
- OpenAI-compatible API (`--api`) and a restricted guest page (`--guest`)
- Responsive UI for phones, laptops and 4K screens, and modernised HTML pages
- Many fixes for ComfyUI integration, image, video and prompt handling

### 26.10.31

- [Fibo 2.0](https://huggingface.co/briaai/Fibo-2.0-dev) support
- [Flux3](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy) support
- [MOSS Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) support

### 26.09.02

- [LTX 2.5](https://huggingface.co/Lightricks/LTX-2.5) support
- [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) support
- Updated torch version for NVIDIA gpus
- Bugfixes

### 26.07.26

- [Mage Flow/Mage Flow Edit](https://huggingface.co/microsoft/Mage-Flow) support
- Esc to toggle "edit mode"
- Button in Image browser to copy metadata to Prompt.
- GGUF support for Krea 2 [models](https://huggingface.co/molbal/krea2-gguf)
- New settings for wildcards, preset behaviour and metadata comment.

### 26.06.27

- [Krea 2](https://huggingface.co/Comfy-Org/Krea-2) support

### 26.06.21

- Limited [Ideogram4](https://huggingface.co/ideogram-ai/ideogram-4-fp8) support
- [Boogu-Image](https://huggingface.co/Boogu/Boogu-Image-0.1-Base) support

### 26.05.30

- [PixelDiT](https://huggingface.co/Comfy-Org/PixelDiT/tree/main/diffusion_models) support
- Support for manual [torch installation](https://github.com/runew0lf/RuinedFooocus/wiki/Installation#torchruntime-and-torch-version)

### 26.05.12

- [HiDreamO1](https://huggingface.co/Comfy-Org/HiDream-O1-Image) support

### 26.04.29

- [LTXV 2.3](https://huggingface.co/Lightricks/LTX-2.3) support
- Code cleanup

### 26.04.15

- [Ernie Image](https://huggingface.co/unsloth/ERNIE-Image-GGUF) support ([Turbo](https://huggingface.co/unsloth/ERNIE-Image-Turbo-GGUF))
- Erniehancer

### 26.04.13

- Fixes and help files

### 26.04.02

- Gradio 6.10.0 & Torchruntime 2.8.0
- Fixes for Flux2 models and chatbots

### 26.03.16

- [Anima](https://huggingface.co/circlestone-labs/Anima) support
- Gradio 6.9.0
- Bumped ComfyUI and GGUF version
- Bugfixes

### 26.01.13

- Gradio 6.3
- Bugfixes

### 25.12.20

- NewBie Image support

### 25.11.29

- Z-Image Turbo support
- Changed to ComfuUI-GGUF

### 25.11.26

- Flux.2 Dev support
- RF Linux
- Fixes

### 25.10.14

- AuraFlow support
- CosmoPredict2 support
- QwenImage support
- HiDream support
- SD1.5 (gguf/unet) support
- PixArt (gguf/unet) support

### 25.10.07

- Updated xllamacpp, gradio and transformers
- Warnings if inbox has already downloaded models
- Support character cards for the chatbots
- Enable "context shift" to allow long llama-input
- Small bugfixes

### 25.08.31

- Support WAN 2.2 5b
- Switch from NexaAI to XLlamaCPP

### 25.07.28

- Bump gradio version
- Workaround for Nexa modules
- Links to civitaiarchive for missing models
- Fixes

### 25.07.13

- Chatbots can now have access to a image generation tool

### 25.06.27

- Flux.1 Kontext support
- Fix Florence
- Clear gradio cache at start
- Locking seeds
- Remove diffusers pipeline
- Smarter model loader

### 25.06.01

- Removed MergeManager
- Preset images
- First steps to enable internationalization

### 25.05.14

- LTXV support
- Cleanup and fixes
- --mcp to start MCP server
- Hashbang-commands to simplify some tasks
- Shift attention, specify ranges of weights
- Use last image as input if generating multiple images with img2img

### 25.04.27

- Settings tab
- Add preview for WAN and Hunyuan Video

### 25.04.11

- Multiple Fixes
- Added torchutils to add support for all gfx cards/systems
- Added models/inbox for models to get sorted
- Code cleanup

### 25.03.17

- Improve model loading
- Initial support for WAN 2.1 t2v and i2v models

### 25.03.09

- Initial support for Hunyuan Videos models

### 25.03.05

- Support different pip requirements files
- Support cpu-only
- Support some of the ComfyUI args about vram usage

### 25.02.23

- Chatbots can have embeddings and read markdown from github

### 25.02.21

- Support Lumina2 safetensors
- Bump ComfyUI and GGUF versions

### 25.02.12

- Bugfixes

### 25.02.06

- Fix for browser high CPU usage
- Code cleanup

### 25.02.02

- Fix for StabilityMatrix

### 25.01.30

- Borrow llama_cpp_python from oobaboga
- Update ImageBrowser DB during generation
- List for "archive_folders" in settings
- Chatbots

### 25.01.25

- Image Browser
- Inpainting works again

### 2.0.1

- Post-upgrade bugfixes
- llama and image generation API

### 2.0.0

- RF2!

### 1.58.0

- Support SD1
- Fixes when loading gguf-models

### 1.57.0

- Added BrainBlip interrogator
- StabilityMatrix compatibility
- Added Llama 3.2 button

### 1.56.0

- Support for Flux GGUF unet models
- RemBG
- Img2STL
- Florence as default Interrogator

### 1.55.0

- Pixart and Flux oh my!

### 1.53.0

- MergeMaker

### 1.52.0

- Merge-recipes for checkpoints

### 1.51.0

- Bugfixes
- Now works with the SD3 LARGE model.
- OBP Update!!!

### 1.50.0

- SD3 BBY

### 1.40.1

- Support animated thumbnails

### 1.40.0

- New LoRA selection
- Updated OBP

### 1.39.0

- New model selection with model previews!

### 1.38.1

- Minor Fixes

### 1.38.0

- Added HyperPrompt to styles / OBP
- Added handy hints!

### 1.37.1

- Fixed missing clip skip in some performances

### 1.37.0

- Updated Comfy Version
- Tidied Code
- Added CLipSkip

### 1.36.0

- Added search pipeline, Type "search:" in prompt to get todays images

### 1.35.0

- Added LayerDiffuse to create transparent images with an optional background image `Powerup Tab`
- Artify Update: NMake sure you check the style selection for a TON of new styles to try
- OBP Update

### 1.34.0

- Added llyasviel's prompt tokenizer model for improving prompts, This can be used by adding the `Flufferizer` style

### 1.33.1

- Moved upscale to its own pipeline
- Various Bug Fixes

### 1.33.0

- Updated to latest comfy version
- Now supports Playground 2.5 model!

### 1.32.0

- Various Bugfixes
- Adds the ability to upgrade to a newer torch and xformers, just create a blank `reinstall` file in the RF directory

### 1.31.0

- Added presets / custom preset for OBP
- Various Bugfixes

### 1.30.0

- The OBP Update
- added "the tokinator" mode
- Fintetunes on autonegative prompt: -- Landscape removed
- Added list of artist shorthands (like van gogh)
- Added secret sauce mode (mixing OBP + SDXL styles). Happens more on lower insanity levels
- Added more consistency on lower insanity levels
- EVO with OPB variant works better:
- Small prompts now work
- (almost) always changes something
- Fix for line ends creeping into EVO + OPB Variant
- Added loads of new styles into the lists
- Added loads of more fictional characters into the lists (finally, harley quinn is in :p)

### 1.29.0

- Automatic Negative prompt, save yourself the heartache and hassle of writing negative prompts!

### 1.28.2

- Fixed some dodgy regex to support wildcards with `-` in the name

### 1.28.1

- Added better error descriptions for the civit api

### 1.28.0

- Automatically grabs lora keywords from civit on startup

### 1.27.0

- Advance prompt editing - See [Wiki](https://github.com/runew0lf/RuinedFooocus/wiki/Features#advanced-prompt-editing)
- Moved Evolve to the `Powerup` tab to be cleaner
- Bufixes

### 1.26.1

- Changed so loras with triggerwords textfiles dont automatically get added, instead displays trigger words to add manually

### 1.26.0

- Fixed issue with controlnet caching
- Custom resolutions can now be saved directly, just select custom from the resolution dropdown (Lavorther)
- re-enabled comfy messages

### 1.25.5

- Make Custom option for Performance Mode copy last selected mode's setings (Lavorther)

### 1.25.4

- Fixed an issue with wildcards and strengths getting stuck in Catastrophic backtracking

### 1.25.3

- Changed a lot of os.path to pathlibs
- Worked on backend code for future extensibility
- Added support for --auth

### 1.25.2

- Fixed an os.path issue by replaceing with pathlib

### 1.25.1

- Now displays 🗒️ at the end of the loraname if it has a keyword .txt file

### 1.25.0

- Prompt Bracketing Now works ie `[cat|dog]`
- Updated comfy version

### 1.24.2

- More Tidying and tweaks
- Autoselect LCM lora if Lcm is selected from the quality or sampler dropdowns

### 1.24.1

- Code Tidying and tweaks

### 1.24.0

- Added Evolve which generates variations on your generated picture.
- Fixed wild imports
- Added instant One Button Prompt
- Added keybind of `ctrl+shift` to toggle `hurt me plenty`` mode
- Code Cleanup
- Fixed Issue with dropdown box's being case sensitive when sorting

### 1.23.2

- Adds token count (thanks Lavorther)
- Fixed lora keywords only working the first time the lora is loaded

### 1.23.1

- Use OneButtonPrompt with infinite mode, simply put a tick in `BYPASS SAFETY PROTOCOLS`

### 1.23.0

- Inpainting Update: Adds inpainting to the powerup tab

### 1.22.0

- Now comes with a built in clip interrogator, just drag your image onto the main image to generate the prompt

### 1.21.0

- Π Time - Click the small Π symbol to get a fullscreen image of your last generation great for slideshows
- updated comfy version, NEW SAMPLER TIME

### 1.20.0

- Added wildcard helper, just start typing __ and your wildcards will display
- Added slideshow

### 1.19.5

- Fixed old bug of switching models when the stop button is pressed (old code from OG-F)

### 1.19.4

- Old experimental lcm-pipeline removed
- Generate forever if Image Number is set to 0
- Updated comfy version to latest
- Nested wildcards now supported

### 1.19.3

- Random styles now correctly applying to each image

### 1.19.2

- Gradio Rollback to v3 until v4 is fixed

### 1.19.1

- WildCard Fixes
- Automatcially downloads LCM Models
- Now checks subdirectories for models

### 1.19.0

- Gradio update to V4

### 1.18.0

- New Random Style Selection
- Adding one button prompt overrides in wildcards now
- Added wildcards official
- Other stuff i'll have to get arljen to explain

### 1.17.2

- Limit seeds to 32 bits
- Sort model dropdowns
- Use caches better

### 1.17.1

- removed groop and faceswap as it was causing dependency issues on some systems

### 1.17.0

- Changed minimum cfg scale to 0
- Updated to latest comfy and diffusers (Now supports LCM Loras)
- You NEEED to set the custom settings to use lcm and sgm_sampler, steps of 4 and REALLY low config (between 0 and 1.5)

### 1.16.0

- Facewapping
- Groop

### 1.15.1

- Updated Comfy Version

### 1.15.0

- Different pipelines supporting lcm and sdxl/ssd
- Let async_worker handle model preload
- Lots of small fixes
- fixed metadata bug when stopped

### 1.14.1

- Fixed small issue with metadata not updating

### 1.14.0

- Added Metadata Viewer for Gallery items (Viewable in `Info` Tab)
- Refresh Files now also reloads your `styles.csv` file

### 1.13.0

- Automatically download 4xUltrasharp Upscaler
- Added the ability to upscale images wth upscaler of your choosing
- Changed Powerup Settings so if there is a missing key from defaults it adds it to your custome settings.

### 1.12.1

- Refactored backend code to allow for future pipeline changes

### 1.12.0

- Automatically read triggerwords from <lora_filename>.txt

### 1.11.0

- Updated Comfy Version
- Added support for [SSD-1B Models](https://huggingface.co/segmind/SSD-1B)

### 1.9.0

- Removed ref redundant code.

### 1.8.2

- Update Comfy version and fix changes :D

### 1.8.1

- Improved image2image and allowed settings to be changed when "custom" is selected form the PowerUp Tab.

### 1.8.0

- Added the basics for image 2 image
- Renamed Controlnet to PowerUp
- Now uses `powerup.json` as default

### 1.7.2

- Wildcards can now use subdirectories
- Fixed issue where if you placed 2 placeholders with the same name, you got the same results, a new one is now chosen
- Updated status to show model loading / vae decoding

### 1.7.1

- Update to one button prompt (provided by [Alrjen](https://github.com/AIrjen/OneButtonPrompt))

### 1.7.0

- Custom Controlnet Modes
- minor bugfixes
- moved the controlnet tab to its own ui file.

### 1.6.1

- Added sketch controlnet!

### 1.6.0

- Updated gradio version
- Added recolour controlnet!

### 1.5.2

- Restored gallery preview on all images
- renamed more variables to make sense
- bugfixes

### 1.5.1

- Added all the settings/customization to their own `settings` folder **NOTE:** you will need to move / copy your settings into the new directory
- Bugfix where clicking stop mid-generation stopped working
- code cleanup and some renaming
- inference model speed up
- now only shows gallery when needed

### 1.5.0

- removed metadata toggle, it will now always save metadata
- save your own custom performances
- tidied ui
- fix crash when failing to load loras
- hide all but one lora dropdown showing "None"

### 1.4.2

- change fooocusversion.py to version.py for easier updating
- Moved controlnet to its own tab for easier updates
- updated gradio version
- minor wording changes

### 1.4.1

- `paths.json` will now be updated if there are any missing defaults paths

### 1.4.0

- Now supports controlnet

### 1.3.0

- Updated onebutton prompt so you can now add multiple random prompts by clicking the `Add To Prompt` button

### 1.2.2

- Update comfy version - Lora weights are now calculated on the gpu so should apply faster

### 1.2.1

- Bug fixes and backend updates
- changed `resolutions.csv` to `resolutions.json`
- updated readme

### 1.2.0

- Prompt now splits correctly using `---`
- added the ability to change styles in the prompt by using <style:stylename>

### 1.1.7

- Added init image

### 1.1.6

- Fixed issue with wildcards if file not found.

### 1.1.5

- Fixed sorting on subfolders, so directories are displayed first

### 1.1.4

- Allowed main image window to recieve drag and drop
- Added a gallery preview underneath that will activate image window.

### 1.1.3

- Added support for subdirectories with models/loras so you can get all organised!

### 1.1.2

- showed imported image in gallery
- moved `---` split into prompt generation
- correctly updates progressbar
- fixed importing of width / height

### 1.1.1

- In the json prompt, setting a seed of `-1` allows you to generate a random seed

### 1.1.0

- Render different subjects so you can process a whole list of prompts. Seperate each prompt by placing `---` on a new line

### 1.0.0

- New Beginnings. The official start of the updates!
