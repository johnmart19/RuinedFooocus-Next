"""The song writers of ACE-Step 1.5 and ACE Music as their makers run them.

ACE-Step 1.5: ComfyUI's own node closes the assistant's turn before the music codes, leaves the caption and
the language out of the plan and needs a tempo, key and metre from the user. The original keeps
the turn open, lets the model write what the user did not state and guides away from the
prompt "NO USER INPUT" it was trained with (acestep/llm_inference.py).

ACE Music: the length in ComfyUI's plan is always the longest one asked for, so a few lines of
words are stretched over it. Its makers let the model choose the length that fits the words."""

import math

from ruinedfooocus.backends.comfy import song_facts

AUTO = "Automatic"
_INSTRUCTION = "Generate audio semantic tokens based on the given conditions:"
_THINK_END, _TEXT_END = 151668, 151669  # "</think>", and where the audio codes begin.
_RATE = 5  # Codes per second.
_TRIES = 4


def _chat(user):
    return (
        f"<|im_start|>system\n# Instruction\n{_INSTRUCTION}\n\n<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    )


def _next_seed(seed, number):
    return (seed + 1_000_003 * number) % 2**63


def _given(caption, bpm, keyscale, timesignature):
    """What the user stated: in the fields first, then in the description."""
    given = song_facts.stated(caption)
    if bpm >= 30:
        given["bpm"] = int(bpm)
    if keyscale != AUTO:
        given["keyscale"] = keyscale
    if timesignature != AUTO:
        given["timesignature"] = song_facts.METRES[timesignature]
    return given


def _fact_inputs():
    return {
        "bpm": ("INT", {"default": 0, "min": 0, "max": 300}),
        "keyscale": ([AUTO, *song_facts.KEYS], {"default": AUTO}),
        "timesignature": ([AUTO, *song_facts.METRES], {"default": AUTO}),
    }


class RFAceMusicPlan:
    """ACE Music's plan before the score and the music. ``max_seconds`` 0: the length the
    model finds right for the words, else that length."""

    CATEGORY = "RuinedFooocus/audio"
    RETURN_TYPES = ("STRING", "FLOAT")
    RETURN_NAMES = ("plan", "seconds")
    FUNCTION = "plan"
    SHORTEST = 30  # As in the makers' program, for a length the model chooses.

    @classmethod
    def INPUT_TYPES(cls):
        text = ("STRING", {"multiline": True})
        return {
            "required": {
                "clip": ("CLIP",),
                "caption": text,
                "lyrics": text,
                "max_seconds": ("FLOAT", {"default": 0, "min": 0, "max": 600, "step": 1}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**64 - 1}),
                **_fact_inputs(),
            }
        }

    def plan(self, clip, caption, lyrics, max_seconds, seed, bpm, keyscale, timesignature):
        import comfy.model_management
        import comfy.ops

        given = _given(caption, bpm, keyscale, timesignature)
        if max_seconds > 0:
            given["duration"] = max(1, round(max_seconds))
        # The score comes from the plan's own node, whose prompt says so.
        tokens = clip.tokenize(caption, lyrics=lyrics, use_abc=True)
        encoder = clip.cond_stage_model
        encoder.reset_clip_options()
        clip.load_model(tokens)
        device = clip.patcher.load_device
        encoder.set_clip_options({"execution_device": device})

        def write(text, number):
            with (
                comfy.model_management.cuda_device_context(device),
                comfy.ops.use_quantized_matmul(encoder, device),
            ):
                ids = encoder._run_stage(
                    tokens,
                    f"{tokens['chat']}<think>\n{text}",
                    "plan",
                    1024,
                    _next_seed(seed, number),
                )
            return clip.decode(ids, skip_special_tokens=False).split("</think>")[0]

        found = song_facts.written(write, given, caption)
        if found is None:  # ComfyUI's own planning then, with a common length.
            return "", float(given.get("duration") or 180)
        plan, text = found
        seconds = given.get("duration") or max(self.SHORTEST, plan["duration"])
        print(f"[Music] Plan: { {k: v for k, v in plan.items() if k != 'caption'} }", flush=True)
        return text.strip(), float(seconds)


class RFTextEncodeAceStepAudio:
    """TextEncodeAceStepAudio1.5 with the original's prompt and an automatic plan."""

    CATEGORY = "RuinedFooocus/audio"
    RETURN_TYPES = ("CONDITIONING", "FLOAT")
    RETURN_NAMES = ("conditioning", "seconds")
    FUNCTION = "encode"

    @classmethod
    def INPUT_TYPES(cls):
        import nodes

        given = nodes.NODE_CLASS_MAPPINGS["TextEncodeAceStepAudio1.5"].INPUT_TYPES()["required"]
        inputs = {name: value for name, value in given.items() if name != "duration"}
        choices = lambda name: _choices(given[name])  # noqa: E731
        inputs["song_seconds"] = ("FLOAT", {"default": 0, "min": 0, "max": 600, "step": 1})
        inputs.update(_fact_inputs())
        inputs["language"] = ([AUTO, *choices("language")], {"default": AUTO})
        return {"required": inputs}

    def encode(
        self, clip, tags, lyrics, seed, song_seconds, bpm, keyscale, timesignature, language,
        generate_audio_codes=True, cfg_scale=2.0, temperature=0.85, top_p=0.9, top_k=0, min_p=0.0,
    ):  # fmt: skip
        caption = tags.strip()
        words = lyrics.strip() or "[Instrumental]"
        given = _given(caption, bpm, keyscale, timesignature)
        if language != AUTO:
            given["language"] = language
        elif found := song_facts.language_of(lyrics):
            given["language"] = found
        if song_seconds > 0:
            given["duration"] = min(600, max(10, math.ceil(song_seconds)))
        plan = self._plan(clip, caption, words, given, seed, temperature, top_p)
        seconds = plan["duration"]
        print(f"[Music] Plan: { {k: v for k, v in plan.items() if k != 'caption'} }", flush=True)
        facts = {
            "bpm": plan.get("bpm"),
            "keyscale": plan.get("keyscale"),
            "timesignature": plan.get("timesignature"),
        }
        tokens = clip.tokenize(
            plan.get("caption") or caption,
            lyrics=words,
            duration=seconds,
            language=plan.get("language") or "unknown",
            generate_audio_codes=generate_audio_codes,
            cfg_scale=cfg_scale,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            **{name: value for name, value in facts.items() if value is not None},
        )
        text = "".join(song_facts.line(key, plan[key]) for key in sorted(plan))
        user = f"# Caption\n{caption}\n\n# Lyric\n{words}\n"
        ids = clip.tokenizer.qwen3_06b.tokenize_with_weights
        tokens["lm_prompt"] = ids(
            f"{_chat(user)}<think>\n{text}</think>\n\n", False, disable_weights=True
        )
        tokens["lm_prompt_negative"] = ids(
            f"{_chat('NO USER INPUT')}<think>\n\n</think>\n\n", False, disable_weights=True
        )
        for number in range(_TRIES):
            tokens["lm_metadata"]["seed"] = _next_seed(seed, number)
            conditioning = clip.encode_from_tokens_scheduled(tokens)
            codes = (conditioning[0][1].get("audio_codes") or [[]])[0]
            if not song_facts.stuck(codes):
                break
            print(f"[Music] The song got stuck: try {number + 1} of {_TRIES}", flush=True)
        return conditioning, float(seconds)

    def _plan(self, clip, caption, words, given, seed, temperature, top_p):
        """The user's values with the model's own for the rest."""
        import comfy.model_management
        import comfy.ops
        from comfy.text_encoders import ace15

        encoder = clip.cond_stage_model
        writer = getattr(encoder, str(encoder.lm_model), None)
        tokenizer = clip.tokenizer.qwen3_06b
        chat = _chat(f"# Caption\n{caption}\n\n# Lyric\n{words}\n") + "<think>\n"
        plan = None
        if writer is not None:
            encoder.reset_clip_options()
            clip.load_model()
            device = clip.patcher.load_device
            encoder.set_clip_options({"execution_device": device})

            def write(text, number):
                [prompt] = tokenizer.tokenize_with_weights(chat + text, False, disable_weights=True)
                with (
                    comfy.model_management.cuda_device_context(device),
                    comfy.ops.use_quantized_matmul(writer, device),
                ):
                    ids = ace15.sample_manual_loop_no_classes(
                        writer, [[token for token, *_ in prompt]], cfg_scale=1.0,
                        temperature=temperature, top_p=top_p, top_k=0,
                        seed=_next_seed(seed, number), max_new_tokens=768,
                        audio_start_id=0, audio_end_id=_TEXT_END, eos_token_id=_THINK_END,
                    )  # fmt: skip
                return tokenizer.decode(ids)

            found = song_facts.written(write, given, caption)
            plan = found[0] if found else None
        if plan is None:
            plan = {"duration": 120, "language": "unknown", "caption": caption, **given}
        return plan


class RFSongGuidance:
    """The guidance ACE-Step 1.5 Base and SFT were released with: projected (APG), over time
    for each channel. Plain guidance of 7 pushes the sound past full scale."""

    CATEGORY = "RuinedFooocus/audio"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    MOMENTUM, LARGEST = -0.75, 2.5

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    def patch(self, model):
        state = {"sigma": None, "average": None}

        def guide(args):
            # ComfyUI gives x - x0, which is the velocity times sigma.
            sigma = args["sigma"].view(-1, 1, 1).clamp_min(1e-6)
            wanted, plain = args["cond"], args["uncond"]
            if args["cond_scale"] == 1.0:
                return wanted
            now = float(args["sigma"].max())
            if state["sigma"] is None or now > state["sigma"]:
                state["average"] = None  # Another song.
            state["sigma"] = now
            step = projected(wanted / sigma, plain / sigma, state, self.MOMENTUM, self.LARGEST)
            return wanted + (args["cond_scale"] - 1) * step * sigma

        model = model.clone()
        model.set_model_sampler_cfg_function(guide)
        return (model,)


def projected(wanted, plain, state, momentum, largest):
    """The part of the guidance across what the prompt already gives, not longer than
    ``largest`` per channel."""
    difference = wanted - plain
    if state["average"] is not None:
        difference = difference + momentum * state["average"]
    state["average"] = difference
    length = difference.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    difference = (difference * (largest / length).clamp_max(1.0)).double()
    along = wanted.double()
    along = along / along.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    difference = difference - (difference * along).sum(dim=-1, keepdim=True) * along
    return difference.to(wanted.dtype)


def _choices(entry):
    kind, *rest = entry
    if isinstance(kind, (list, tuple)):
        return list(kind)
    return list((rest[0] if rest else {}).get("options") or [])


def adapt(prompt):
    """Puts RF's nodes in the place of ComfyUI's; the latent gets the planned length."""
    _plan_ace_music(prompt)
    for key, node in list(prompt.items()):
        if node["class_type"] != "TextEncodeAceStepAudio1.5":
            continue
        inputs = node["inputs"]
        if isinstance(inputs.get("duration"), list):
            continue
        inputs.pop("duration", None)
        inputs.update(
            song_seconds=0, bpm=0, keyscale=AUTO, timesignature=AUTO, language=AUTO, lyrics=""
        )
        node["class_type"] = "RFTextEncodeAceStepAudio"
        for other in prompt.values():
            if other["class_type"] == "EmptyAceStep1.5LatentAudio":
                other["inputs"]["seconds"] = [key, 1]
        for name, sampler in list(prompt.items()):
            guided = sampler["class_type"] == "KSampler" and sampler["inputs"].get("cfg", 1) != 1
            if guided:
                prompt[f"{name}:guide"] = {
                    "class_type": "RFSongGuidance",
                    "inputs": {"model": sampler["inputs"]["model"]},
                }
                sampler["inputs"]["model"] = [f"{name}:guide", 0]


def _plan_ace_music(prompt):
    for key, node in list(prompt.items()):
        if node["class_type"] != "AceMusicFlashGenerateABC":
            continue
        inputs = node["inputs"]
        length = inputs["duration"]
        if isinstance(length, list):  # The author's 60 seconds: the model finds the length.
            prompt[str(length[0])]["inputs"]["value"] = 0
        name = f"{key}:plan"
        prompt[name] = {
            "class_type": "RFAceMusicPlan",
            "inputs": {
                **{part: inputs[part] for part in ("clip", "caption", "lyrics", "seed")},
                "max_seconds": length,
                **dict.fromkeys(("keyscale", "timesignature"), AUTO),
                "bpm": 0,
            },
        }
        for part in [part for part in inputs if part.startswith("plan_mode")]:
            del inputs[part]
        inputs.update({"plan_mode": "use supplied plan", "plan_mode.plan": [name, 0]})
        for other in prompt.values():
            if other is not prompt[name] and other["inputs"].get("duration") == length:
                other["inputs"]["duration"] = [name, 1]
