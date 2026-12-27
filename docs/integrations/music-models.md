# Music models

How RF runs each music model, what its makers recommend and where RF differs from
ComfyUI's own workflow. Checked against the pinned ComfyUI and the makers' repositories in
December 2026. Update it when a pin changes.

## What each model takes

| Model                     | Description                              | Tags in lyrics                            | Length                   | Tempo and key             |
| ------------------------- | ---------------------------------------- | ----------------------------------------- | ------------------------ | ------------------------- |
| ACE-Step 1.5 (SFT, Turbo) | paragraph or tags                        | `[Verse 1]`, `[Chorus - anthemic]`        | planned, 10 to 600 s     | planned, or as stated     |
| ACE Music V1 Flash        | paragraph or tags, 30 to 600 letters     | with notes: `[Verse 1 - soft piano]`      | planned, up to 600 s     | planned, or as stated     |
| YuE2 3B, RS-FTW 4.6B      | one line: language, genre, voice, key    | `[Verse]`, `[Chorus]`, `[Bridge]`         | ends itself, up to 7:59  | read from the description |
| MiniMax Music 3           | caption in three parts, 180 to 450 words | `[Intro]`, `[Verse]`, `[Solo]`, `[Outro]` | ends itself, up to 360 s | read from the description |

`song_helper.py` holds the makers' formats for **Improve with chat model**.

## ACE-Step 1.5

RF replaces ComfyUI's `TextEncodeAceStepAudio1.5` with `RFTextEncodeAceStepAudio`
(`backends/comfy/song_nodes.py`), after `acestep/llm_inference.py` and the ACE team's
newer `acemusic/backend/step15`:

- The language model writes the plan (tempo, caption, length, key, language, metre) before
  the music codes. ComfyUI needs these from the user, and a workflow keeps its author's
  values: every song was asked for at 120 BPM in E minor, in English.
- The assistant's turn stays open before the codes. ComfyUI closes it with `<|im_end|>`.
- The unguided side is the text `NO USER INPUT` with an empty plan, as in training.
- Codes that stop moving on (20 seconds of a few codes, 30 seconds that copy an earlier
  passage) are written again with another seed, at most three times.
- Base and SFT use the projected guidance they were released with (`RFSongGuidance`; APG,
  momentum -0.75, norm 2.5, over time). Turbo has no guidance.

Settings: SFT 50 steps, guidance 7, shift 3. Turbo 8 steps, guidance 1, shift 3.

## ACE Music V1 Flash

ComfyUI writes the longest length into the plan as the song's length, so a few lines of
words are stretched over it. `RFAceMusicPlan` lets the model choose the length (at least
30 seconds) unless one is set, and puts a stated tempo, key or metre into the plan.
15 steps of `ab3`.

## YuE2

The model writes a score (ABC), then 25 music tokens a second, then the sound.

- **Score** (`song_plan.py`): one that never ends is stopped once 1200 tokens only repeat,
  and written again. A score that ends by itself is used however much it repeats. After
  three tries RF takes the unfinished score up to where it only repeats, or none.
- **Tempo, key and metre** that the description states go into the score's header (`Q:`,
  `K:`, `M:`) before the model writes the notes. Without that it drifts: 112 became 117.
- **Without words** the description starts with `Instrumental` and ends with `no vocals`, and the melody moves from
  the singer's voice of the score to the instruments', as in the makers' own guide
  (`skills/yue2-music/instrumental`).
  YuE2 3B still hums in some pieces; RS-FTW and the ACE models do not.
- **RS-FTW** (`yue2_music.py`): its makers' values are not in the model's own settings file,
  which is the 3B's. Score 0.98 / 0.95 / 50; music 0.92 / 0.95 / 100 with a repetition
  penalty of 1.3 over 100 tokens and at least 30 seconds; guidance 1.6. **Lyrics guidance**
  can differ from **Style guidance** (their preset: 1.6 and 2.4), which needs 2 GB more for
  eight minutes; cards under 11 GB always use one strength.
- **audio.cpp** gets the same values for RS-FTW (`FTW_DEFAULTS`). Its steps are midpoint
  steps, two model calls each; ComfyUI's `dpm_2` and `heun` also call twice, `dpmpp_2m`
  and `ab3` once.
- The makers' larger decoders (RS x3, the 256 chain) do not load in ComfyUI yet
  ([#17697](https://github.com/Comfy-Org/ComfyUI/issues/17697)).

## MiniMax Music 3

ComfyUI's own workflow: 30 steps, guidance 1.7. Without words it often sang anyway or ended
after a few seconds; `song_plan.py` then gives it `[Intro]`, `[Instrumental]`, `[Solo]` and
`[Outro]` as its structure and a `Vocal Details` line that says nobody sings. It follows a
stated tempo only roughly.

## Testing

`tests/test_song_facts.py`, `test_song_plan.py`, `test_song_text.py` and
`test_song_helper.py` run without a model. A change to sampling needs real songs: the same
words and seed before and after, at least two seeds. Speech recognition tells how many
words are understood, but it hears singing badly, and it says nothing about how a voice
sounds. Tempo estimators mix up 2:3; test the asked tempo's beat grid instead. Whether an
instrumental is free of singing shows a vocal separator: a voice lies 1 to 10 dB below the
whole, silence 50 dB and more.
