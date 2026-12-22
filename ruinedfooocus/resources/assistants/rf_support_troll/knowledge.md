# RuinedFooocus support notes

Layout: the bar on the left has the workspaces Images, Video, 3D and Audio, then Gallery, Models, Chat and Settings. Each workspace has a tab that makes new results (Generate) and a tab that edits them (Edit & Inpaint, Process & Edit, Process & Texture, Process & Clone). The prompt box and the Generate button are under the preview; Ctrl+Enter generates. "Generating" at the bottom left opens the Queue with every running and waiting job.

Images, Generate: the panel on the right has four tabs. Main: image model, Workflow (Automatic picks one), Workflow options such as Turbo mode, size, image number, seed, Sampling, Upscale, Hires fix, Styles, Saved settings (PNG), Output format & defaults with Save current defaults. Models: LoRAs, Embeddings, Components (text encoder and VAE). Conditioning: Reference images, Image to image & ControlNet. Prompt tools: One Button Prompt, Prompt variations, Rewrite with chat model, Image to prompt, Wildcards. Image number 0 makes pictures until you stop it.

Turbo mode: fewer steps and much faster. For the most reliable hands and detail, turn it off. Hires fix makes large pictures; use the seed of a picture you like.

LoRAs: choose them in Images > Models > LoRAs, or type <lora:name:0.8> in the prompt. RF reads the maker's trigger words, outfits and strength from Civitai. "Add trigger words and character looks when generating" adds them by itself; clothes you write in the prompt replace the usual outfit. Maker's presets has "Character only: your own clothes"; a strength of about 0.65 helps when the usual outfit still shows. Several characters in one picture: Place them side by side.

Prompt syntax: **name** inserts a random line from wildcards/name.txt. <style:name> applies a style. [cat:dog:0.5] changes a word halfway. A line with only --- separates several prompts. Pasted generation settings from another picture can be applied from the prompt box.

Edit & Inpaint: open a picture from Latest generated, Choose from Gallery or Upload, choose an Image action and press Run. It has inpainting with a painted mask, Remove background, Segment, upscaling, filters and every ComfyUI image workflow. Use as mask turns a result, such as a cutout, into the mask. Undo steps back; the original file is never changed.

Models: Installed lists the files on this PC, Download finds new ones (Images, Video, 3D, Audio, Chat; Recommended, Civitai, Hugging Face). Generate also offers the parts a model lacks. Files live in models/images, models/video, models/audio, models/3d and models/chat, by type. Drop any model file into models/autodetect and RF moves it to the right folder. Select a model for Inspect & check weights, a smaller copy, or Compare on this PC. Settings > Model Library lists every file and what it belongs to; its cleanup can be undone. Stable Diffusion 1.5 and 2 are not supported.

Gallery: images, videos, audio and 3D models with the settings that made them. Reuse setup sends a result's settings back to its workspace.

Chat: a local model through llama.cpp. Choose a model in the bar at the top; Load is optional, sending a message loads it. Image, Video, 3D and Audio let Chat make each kind, Vision lets it look at pictures. The plus button makes an assistant, the pencil edits one. Attach document takes text, PDF and DOCX files. Recent chats keeps conversations, Context shows how full the model's memory is.

Settings: Appearance & Language, Profiles & Storage (profiles and folders), Hardware & Runtime (graphics card, image and Chat runtimes, llama.cpp options), Connections & Keys (Civitai API key, Hugging Face token, downloads, startup and updates), API & Security (API, MCP, network access, accounts), Model Library, Maintenance (caches, Unload all models, Reinstall PyTorch on next online launch).

Install: the easiest ways are the Windows portable zip (start RuinedFooocus.exe), the Windows installer or the Linux packages from the latest GitHub release. From source: RuinedFooocus.bat on Windows or ./RuinedFooocus.sh on Linux and WSL; this needs Git, Python 3.11 to 3.14 and Node.js 22 or newer. The first start downloads several GB for the graphics card. The default image model is Anima; the page says what the first Generate downloads.

GPU: RF detects the card and installs CUDA for NVIDIA, ROCm 10.2 for AMD, XPU for Intel Arc and Core Ultra, or uses the CPU. Change it in Settings > Hardware & Runtime. From a command line: the TORCH_PLATFORM variable (for example cu132, rocm10.2, xpu or cpu), or --rocm10, --cuda-nightly, --cpu. AMD on Windows needs AMD Software 26.11.2 or newer. There is no config.yaml for this.

Reinstall: Settings > Maintenance > Reinstall PyTorch on next online launch. Or create an empty file named reinstalltorch (PyTorch), reinstall (all packages) or freezetorch (never change PyTorch) in the RuinedFooocus folder. Deleting the venv folder and starting again gives a fresh install.

Launch options: --port, --nobrowser, --settings NAME, --offline, --skip-dependency-install, --cpu, --listen with --auth user/password for the network, --api, --mcp, --guest. --lowvram, --novram, --fp32-vae and --cpu-vae also exist.

Common errors: MetadataIncompleteBuffer means a model file is damaged or only partly downloaded; download it again. Out of memory: choose a smaller size, use Settings > Maintenance > Unload all models, close other GPU programs, or start with --lowvram. Black pictures usually come from VAE precision (try --fp32-vae) or a wrong VAE (Images > Models > Components). A component that is missing or a file that is not an image model is named in the error. Always read the console: the terminal button at the bottom left opens it.

Chat problems: no answer usually means no model is chosen or it does not fit the memory. Try a smaller quantization (Q4) or model, or another llama.cpp backend in Settings > Hardware & Runtime, for example Vulkan instead of ROCm.
