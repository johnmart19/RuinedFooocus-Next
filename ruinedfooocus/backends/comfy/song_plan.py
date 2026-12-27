"""A song's plan (YuE2 writes melody and chords first, as ABC notation), checked before use.

A tempo, key or metre the description states goes into the score's header: left alone, YuE2
plays 117 where 112 was asked for. Music without words gets its melody in the instruments'
voice, as the makers' own guide does it (skills/yue2-music/instrumental): in the singer's
voice it is hummed.

Now and then the model never finds the end: the last bars come again and again up to the token
limit, and the song made from it repeats a few syllables. Such a plan is written again. A plan
that ends by itself is used as it is, however much it repeats: choruses, riffs and dance music
do."""

import re

TRIES = 3
# So many tokens that only repeat what stands up to LAG tokens before: no way out any more.
# A whole song takes 2000 to 3000 tokens.
REPEATED, LAG = 1200, 400
FEWEST_BARS = 8


def has_words(lyrics):
    """Whether lyrics hold words to sing, not only tags."""
    return bool(re.sub(r"\[[^\]\n]*\]", "", str(lyrics or "")).strip())


def instrumental(style):
    """YuE2's description of music without singing: it begins with the language or this word,
    and the makers' examples end so."""
    style = str(style).strip()
    if "instrumental" not in style.lower():
        style = f"Instrumental, {style}"
    return style if "no vocals" in style.lower() else f"{style.rstrip(' .,')}, no vocals"


def stuck(tokens):
    """Whether the last tokens are one short passage over and over."""
    import numpy as np

    if len(tokens) < REPEATED + LAG:
        return False
    last = np.asarray(tokens[-(REPEATED + LAG) :])
    now = last[LAG:]
    return any(
        (now == last[LAG - lag : len(last) - lag]).mean() > 0.97 for lag in range(1, LAG + 1)
    )


_HEADER = re.compile(r"(?s)\A.*?^K:[^\n]*\n", re.M)


def header_with(header, facts):
    """A score's header with the tempo, key and metre in ``facts``."""
    if bpm := facts.get("bpm"):
        header = re.sub(r"(?m)^Q:[^\n]*", f"Q:1/4={bpm}", header)
    if key := facts.get("keyscale"):
        root, scale = key.split()
        header = re.sub(r"(?m)^K:[^\n]*", f"K:{root}{'m' if scale == 'minor' else ''}", header)
    if beats := facts.get("timesignature"):
        metre = {6: "6/8"}.get(beats, f"{beats}/4")
        header = re.sub(r"(?m)^M:[^\n]*", f"M:{metre}", header)
    return header


_CHORD = re.compile(r'("[^"\n]*")')
_VOICE = re.compile(r"^V:\s*(Vocal|Ins)\s*$")
_NOTE = re.compile(r"[\^=_]*[A-Ga-g][,']*")


def _bars(line):
    """A line's bars; "Z3" is three bars of rest."""
    found = []
    for bar in line.rstrip().removesuffix("|").split("|"):
        rests = re.fullmatch(r"\s*Z(\d*)\s*", bar)
        found += ["Z"] * int(rests[1] or 1) if rests else [bar]
    return found


def _silent(bar):
    """A bar with rests in the place of its notes; its chords stay where they are."""
    parts = _CHORD.split(bar)
    parts[::2] = [_NOTE.sub("z", part).replace("-", "") for part in parts[::2]]
    return "".join(parts)


def for_instruments(plan):
    """The score with the singer's melody played by the instruments, bar by bar: the singer
    keeps the chords and rests."""
    lines, voice, sung = str(plan).split("\n"), None, None
    for number, line in enumerate(lines):
        if found := _VOICE.match(line.strip()):
            voice = found[1]
        elif "|" not in line or voice is None or re.match(r"[A-Za-z]:|%", line):
            continue
        elif voice == "Vocal":
            sung = number
        elif sung is not None:
            above, below = _bars(lines[sung]), _bars(line)
            for place, bar in enumerate(above):
                melody = "".join(_CHORD.split(bar)[::2])
                if _NOTE.search(melody):
                    if place < len(below):
                        below[place] = melody
                    above[place] = _silent(bar)
            lines[sung], lines[number] = "|".join(above) + "|", "|".join(below) + "|"
            sung = None
    return "\n".join(lines)


def usable(plan):
    """A score has a key line and music after it."""
    return re.search(r"(?m)^K:[^\n]*\n[^|]*\|", str(plan)) is not None


def shortened(plan):
    """An endless plan up to its last whole line that is new, or "" when too little is left."""
    lines, seen, end = str(plan).splitlines(), set(), 0
    for number, line in enumerate(lines, 1):
        plain = line.strip()
        if "|" in plain and plain not in seen:
            seen.add(plain)
            end = number
    kept = "\n".join(lines[:end])
    kept = kept[: kept.rfind("|") + 1]
    return kept + "\n" if usable(kept) and kept.count("|") >= FEWEST_BARS else ""


def written(write, seed):
    """The first finished score of a few tries. ``write(seed)``: (score, end is missing).

    Without one, the longest unfinished score up to where it only repeats; YuE2 also makes a
    song from no score at all."""
    unfinished = []
    for number in range(TRIES):
        plan, endless = write((seed + 1009 * number) % 2**64)
        if usable(plan) and not endless:
            return plan
        print(f"[Music] The song's plan did not end: try {number + 1} of {TRIES}", flush=True)
        unfinished.append(shortened(plan))
    best = max(unfinished, key=len)
    print(f"[Music] Going on {'with a shortened plan' if best else 'without a plan'}", flush=True)
    return best


class RFSongPlan:
    """ComfyUI's YuE2 Generate ABC with that check."""

    CATEGORY = "RuinedFooocus/audio"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("abc",)
    FUNCTION = "plan"

    @classmethod
    def INPUT_TYPES(cls):
        import nodes

        given = nodes.NODE_CLASS_MAPPINGS["YuE2GenerateABC"].INPUT_TYPES()
        return {"required": {**given.get("required", {}), **given.get("optional", {})}}

    def plan(self, clip, style, lyrics, seed, mode, max_abc_tokens, penalty_window=100, **values):
        import comfy.model_management
        import comfy.ops
        import torch

        from ruinedfooocus.backends.comfy import song_facts, yue2_music

        limit = int(max_abc_tokens)
        encoder = clip.cond_stage_model
        tokens = clip.tokenize(style, lyrics=lyrics, cot=mode, max_tokens=limit)
        encoder.reset_clip_options()
        clip.load_model(tokens)
        device = clip.patcher.load_device
        encoder.set_clip_options({"execution_device": device})
        whole = comfy.model_management.should_use_bf16(device)
        start = len(tokens["prefix"])
        room = encoder.config.max_position_embeddings - start

        facts = song_facts.stated(style)

        def generate(prefix, seed, longest):
            with (
                comfy.model_management.cuda_device_context(device),
                comfy.ops.use_quantized_matmul(encoder, device),
            ):
                return yue2_music.generate(
                    encoder, [prefix], [1.0], seed % 2**63, longest,
                    torch.bfloat16 if whole else torch.float32, phase="abc", stuck=stuck,
                    penalty_window=int(penalty_window), min_tokens=min(32, longest), **values,
                )  # fmt: skip

        def write(seed):
            head, prefix = "", tokens["prefix"]
            if facts:  # The model's own header first, then its music under the stated one.
                found = _HEADER.match(clip.decode(generate(prefix, seed, min(160, limit))[0]))
                if found:
                    head = header_with(found[0], facts)
                    prefix = prefix + clip.tokenizer.tokenizer.encode(head).ids
            ids, endless = generate(prefix, seed, min(limit, room - (len(prefix) - start)))
            plan = head + clip.decode(ids)
            head = " ".join(re.findall(r"(?m)^[MQK]:[^\n]*", plan)[:3])
            print(f"[Music] Plan: {len(ids)} tokens, {head}", flush=True)
            return plan, endless

        plan = written(write, int(seed))
        return (plan if has_words(lyrics) else for_instruments(plan),)


def _text(prompt, value):
    """(node, input) that holds a text an input takes, over its links."""
    for _ in range(4):
        node, name = value
        text = prompt[node]["inputs"].get(name)
        if not isinstance(text, list):
            return value
        source = str(text[0])
        if "value" not in (prompt.get(source) or {}).get("inputs", {}):
            return None
        value = (source, "value")
    return None


# MiniMax Music 3 follows its tags, and sings where neither they nor the caption say otherwise.
WITHOUT_WORDS = "[Intro]\n\n[Instrumental]\n\n[Solo]\n\n[Instrumental]\n\n[Outro]"
NO_VOICE = "Vocal Details: Purely instrumental, no vocals, no singing, no voice."


def _without_words(prompt, key):
    """MiniMax's caption and tags for music without singing."""
    caption, lyrics = (_text(prompt, (key, name)) for name in ("caption", "lyrics"))
    if not caption or not lyrics:
        return
    words = prompt[lyrics[0]]["inputs"]
    if has_words(words[lyrics[1]]):
        return
    if not str(words[lyrics[1]] or "").strip():
        words[lyrics[1]] = WITHOUT_WORDS
    said = prompt[caption[0]]["inputs"]
    if "vocal details" not in str(said[caption[1]]).lower():
        said[caption[1]] = f"{str(said[caption[1]]).rstrip()}\n{NO_VOICE}"


def check_plans(prompt):
    for key, node in prompt.items():
        kind = node["class_type"]
        if kind == "MiniMaxMusic3TextEncode":
            _without_words(prompt, key)
        if "YuE2" in kind and "style" in node["inputs"]:
            style, lyrics = (_text(prompt, (key, name)) for name in ("style", "lyrics"))
            if style and lyrics:
                words = prompt[lyrics[0]]["inputs"][lyrics[1]]
                inputs = prompt[style[0]]["inputs"]
                if not has_words(words):
                    inputs[style[1]] = instrumental(inputs[style[1]])
        if kind == "YuE2GenerateABC":
            node["class_type"] = "RFSongPlan"
