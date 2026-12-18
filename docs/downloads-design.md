# Download pages: one design for every source

Models → Download shows models from several sources. They share one layout, one
card, one filter bar and one set of states, so moving between sources never feels
like a different app. Each source only supplies data.

## Layout

```
[Images | Video | 3D | Audio | Chat]               media tabs (what the model makes)
[Recommended] [Civitai] [Hugging Face] [audio.cpp] [Components]   sources for that medium
[type chips ............] [For model ▾] [Sort ▾] [Period ▾] [Mature]   filter bar
┌card┐ ┌card┐ ┌card┐ ┌card┐                         grid of cards
```

- **Media tabs** are the same as Installed's. A source appears only where it has
  something: Civitai in Images and Video, audio.cpp in Audio, Hugging Face in Chat.
- **Recommended** is ComfyUI's own catalogue, grouped by task (the former "By
  task"). The old Bundled Catalogue is gone: ComfyUI's catalogue replaces it, and
  Chat's curated models become Chat's Recommended.
- **Components** lists the files workflows need (text encoders, VAEs...) in the same
  card style, compact, without pictures.

## Filter bar

- **Type chips**, in Civitai's names and order: Checkpoint, LoRA (LoRA, LyCORIS and
  DoRA together), Embedding, VAE, ControlNet, Upscaler, Workflows. Only types the
  source has are shown.
- **For model**: an installed base model. Lists only what runs with it: Civitai is
  asked for the base models of its ComfyUI class.
- Sort, period and Mature where the source supports them.

## Card

```
┌──────────────────────┐
│ picture / medium icon│  no stand-in picture of another model
│ [FAMILY] [TYPE]      │
├──────────────────────┤
│ Name                 │  a display name, never a file path
│ 6.1 GB · ~8 GB VRAM  │  size and estimated VRAM where known
│ [variant ▾]          │  quantizations (audio.cpp, Hugging Face GGUF)
│ [ Download ]  Info ↗ │  one action area, see states
└──────────────────────┘
```

States, the same everywhere: **Download** · **Queued** · **Downloading 42% · 61 MB/s**
(Pause, Stop) · **Paused** (Resume) · **Installed** · **Paid on Civitai** · **Needs a
Civitai login** · **Not for this GPU**. Clicking a card opens its details: description,
files, the components it needs, the workflows that use it and, for a base model, the
LoRAs made for it.

## Base models and LoRAs

- An installed base model's card has **Find LoRAs**: it opens Civitai's LoRAs filtered
  to that model.
- In the workspaces, the LoRA list shows only LoRAs that fit the selected model.
  Fit is read from the files with ComfyUI's own LoRA key map: a LoRA fits when its
  layers are the model's layers. Where a file cannot be read that way, the base model
  Civitai (or the LoRA's own metadata) names decides. LoRAs that cannot be checked
  are listed apart as "Not checked"; "Show all" lists every LoRA.
