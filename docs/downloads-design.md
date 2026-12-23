# Download pages: one design for every source

Models → Download shows models from several sources. They share one layout, one
card, one filter bar and one set of states, so moving between sources never feels
like a different app. Each source only supplies data.

## Layout

```
[Installed | Download]  [Search models...]            [Download from URL]
[Images | Video | 3D | Audio | Chat]      Source [Recommended | Civitai]
[type chips ............] [For any model] [Sort by] [Period] [Mature] [Paid]
┌card┐ ┌card┐ ┌card┐ ┌card┐
```

- **Installed** and **Download** come first, then the kinds: what the model makes. The kinds are the
  same in both.
- **Source**, on the right, appears only where there is a choice: **Recommended** and **Civitai** for
  Images and Video, **Recommended** and **audio.cpp** for Audio, **Discover** and **Recommended** for
  Chat. 3D has **Recommended** only.
- **Recommended** is ComfyUI's own catalogue, grouped by task; for Chat it is RF's list of models.

## Filter bar

- **Type chips**, for Civitai's types. Recommended has chips for tasks, audio.cpp for kinds.
  Only what the source has is shown.
- **For model**: an installed base model. Lists only what runs with it: Civitai is
  asked for the base models of its ComfyUI class.
- **Sort by**, **Period**, **Mature** and **Paid** for Civitai.

## Card

```
┌──────────────────────┐
│ picture / medium icon│  no stand-in picture of another model
│ family or kind       │
├──────────────────────┤
│ Name                 │  a display name, never a file path
│ 6.1 GB · ~8 GB VRAM  │  size and estimated VRAM where known
│ Fits on the GPU      │  or "Uses system RAM, slower"; "Installed"
│ [ Download ]         │  one action area, see states
└──────────────────────┘
```

The button reads **Download**, or **Use this model** for an installed model from **Recommended**. Files
Civitai restricts say **Needs a Civitai login** or **Paid on Civitai**. **Downloads** shows the state of a
running one: **Queued**, percent and speed with **Pause** and **Stop**, or **Paused** with **Resume**.
Clicking a card opens its details: description, files, estimated VRAM and, where a model has several,
its versions.

## Base models and LoRAs

- The details of an installed base model have **Find LoRAs for this model**: it opens Civitai's LoRAs filtered
  to that model.
- In Images, **Only LoRAs that fit this model** hides the LoRAs that do not fit the selected model.
  Fit is read from the files with ComfyUI's own LoRA key map: a LoRA fits when its
  layers are the model's layers. Where a file cannot be read that way, the base model
  Civitai (or the LoRA's own metadata) names decides. LoRAs that cannot be checked
  are marked **Not checked**.
