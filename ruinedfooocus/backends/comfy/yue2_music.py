"""YuE2's music tokens with the settings FTW's makers give for it.

ComfyUI's node guides style and words by one strength, looks 50 tokens back for repetition and
lets a song end after 8 seconds. The makers of RS-FTW look 100 tokens back, keep the first 30
seconds and can guide style and words apart (INTEGRATION.md, "Dual guidance")."""

import logging

RATE = 25  # Music tokens per second.
# Below this much memory the third prompt's cache (2 GB for 8 minutes) has no room: style and
# words then share one strength, as in the makers' own program.
ROOM_FOR_THREE = 11 * 1024**3


def streams(cfg_scale, lyrics_guidance):
    """The weight of each prompt's logits: the full one, the one without words, the bare one.

    U + music * (S - U) + words * (C - S)"""
    if lyrics_guidance == cfg_scale:
        return {"full": cfg_scale, "bare": 1 - cfg_scale} if cfg_scale != 1 else {"full": 1.0}
    found = {
        "full": lyrics_guidance,
        "wordless": cfg_scale - lyrics_guidance,
        "bare": 1 - cfg_scale,
    }
    return {name: weight for name, weight in found.items() if weight}


def generate(
    encoder, prefixes, weights, seed, max_tokens, dtype, *, penalty_window, phase="semantic",
    stuck=None, **sampling,
):  # fmt: skip
    """ComfyUI's ``YuE2TEModel._generate`` for any number of weighted prompts. ``stuck(tokens)``
    ends it early. Returns the tokens and whether the end is missing."""
    import comfy.model_management
    import comfy.model_prefetch
    from comfy.text_encoders import yue2
    from comfy.text_encoders.llama import FixedKV, rope_matrix
    import comfy.utils
    import torch

    device = encoder.execution_device
    generator = torch.Generator(device=device).manual_seed(seed)
    longest = max(map(len, prefixes))
    logits, cache, mask = encoder._prefill(prefixes, longest + max_tokens, dtype)
    fixed = isinstance(cache[0], FixedKV)
    positions = torch.tensor([[len(prefix)] for prefix in prefixes], device=device)
    decode = (
        torch.empty((len(prefixes), 1, encoder.config.hidden_size), device=device, dtype=dtype),
        rope_matrix(encoder.model.compute_freqs_cis(positions, device)),
    )
    share = torch.tensor(weights, device=device, dtype=torch.float32)[:, None]
    recent = torch.full((1, penalty_window), yue2.EOD, device=device, dtype=torch.long)
    tokens = torch.empty((max_tokens,), device=device, dtype=torch.long)
    place = torch.zeros((), device=device, dtype=torch.long)
    history = []
    end = yue2.MUSIC_END if phase == "semantic" else yue2.ABC_END
    label = "YuE2 music sampling" if phase == "semantic" else "YuE2 ABC sampling"
    progress = comfy.utils.ProgressBar(max_tokens)

    def head():
        guided = logits if len(prefixes) == 1 else (logits.float() * share).sum(0, keepdim=True)
        scores = yue2.distribution(guided, recent, step, phase, **sampling)
        if sampling["temperature"] == 0:
            chosen = scores.argmax(-1, keepdim=True)
        else:
            chosen = torch.multinomial(scores.softmax(-1), 1, generator=generator)
        tokens.index_copy_(0, place.view(1), chosen.view(1))
        recent.scatter_(1, (place % penalty_window).view(1, 1), chosen)
        place.add_(1)
        decode[0].copy_(
            encoder.model.embed_tokens(chosen.expand(len(prefixes), 1), out_dtype=dtype)
        )

    prefetch = comfy.model_prefetch
    embed = encoder.model.embed_tokens
    options = {"prefetch_dynamic_vbars": encoder.model.prefetch_dynamic_vbars}
    try:
        for step in comfy.utils.model_trange(max_tokens, desc=label, unit="token"):
            comfy.model_management.throw_exception_if_processing_interrupted()
            if fixed:
                prefetch.malloc_graph_begin(device)
            queue = prefetch.make_prefetch_queue([embed], device, options)
            prefetch.prefetch_queue_pop(
                queue, device, embed, dtype, core=head, generator=generator, malloc_scope="head",
                enable_graph=step >= sampling["min_tokens"],
            )  # fmt: skip
            prefetch.prefetch_queue_pop(queue, device, None, malloc_scope="head")
            progress.update_absolute(step + 1)
            seen = mask[:, : longest + step + 1] if mask is not None and not fixed else None
            output = encoder.model(
                None, embeds=decode[0], past_key_values=cache, dtype=dtype, attention_mask=seen,
                position_ids=positions, decode_buffers=decode,
            )  # fmt: skip
            logits.copy_(encoder.model.lm_head(output[0][:, -1]))
            cache = output[2]
            del output
            if fixed:
                prefetch.malloc_graph_end()
            positions.add_(1)
            if (step + 1) % 16 == 0 or step + 1 == max_tokens:
                for token in tokens[len(history) : step + 1].tolist():
                    if token == end:
                        return history, False
                    history.append(token)
                if stuck is not None and (step + 1) % 256 == 0 and stuck(history):
                    return history, True
    finally:
        prefetch.cleanup_prefetch_queues()
    logging.warning("%s reached its longest length before the end.", label)
    return history, True


class RFYuE2Music:
    """ComfyUI's YuE2 Generate Music with those three settings."""

    CATEGORY = "RuinedFooocus/audio"
    RETURN_TYPES = ("CONDITIONING", "FLOAT")
    RETURN_NAMES = ("conditioning", "seconds")
    FUNCTION = "write"

    @classmethod
    def INPUT_TYPES(cls):
        import nodes

        given = nodes.NODE_CLASS_MAPPINGS["YuE2GenerateMusic"].INPUT_TYPES()
        inputs = {**given.get("required", {}), **given.get("optional", {})}
        guidance = {"min": 0.0, "max": 20.0, "step": 0.1}
        inputs["cfg_scale"] = (
            "FLOAT", {"default": 1.6, "display_name": "style guidance", **guidance}
        )  # fmt: skip
        inputs["lyrics_guidance"] = ("FLOAT", {"default": 1.6, **guidance})
        inputs["penalty_window"] = ("INT", {"default": 100, "min": 1, "max": 1000})
        inputs["min_seconds"] = ("FLOAT", {
            "default": 30, "min": 1, "max": 600, "step": 1, "display_name": "shortest song",
        })  # fmt: skip
        return {"required": inputs}

    def write(
        self, clip, style, lyrics, seed, mode, max_duration, temperature, top_p, top_k,
        repetition_penalty, abc="", cfg_scale=1.6, lyrics_guidance=1.6, penalty_window=100,
        min_seconds=30,
    ):  # fmt: skip
        import comfy.model_management
        from comfy.text_encoders import yue2

        mode = mode if abc.strip() else "off"
        budget = max(1, round(max_duration * RATE))
        encoder = clip.cond_stage_model
        if comfy.model_management.get_total_memory(clip.patcher.load_device) < ROOM_FOR_THREE:
            cfg_scale = lyrics_guidance = min(cfg_scale, lyrics_guidance)
        weights = streams(cfg_scale, lyrics_guidance if lyrics.strip() else cfg_scale)
        full = clip.tokenize(
            style, lyrics=lyrics, cot=mode, seed=seed, abc=abc, max_tokens=budget,
            cfg_scale=cfg_scale,
        )  # fmt: skip
        wordless = clip.tokenize(style, lyrics="", cot=mode, abc=abc)
        score = [] if mode == "off" else full["abc_ids"]
        after = [*score, yue2.ABC_END, yue2.MUSIC_START]
        prefixes = {
            "full": full["prefix"] + after,
            "wordless": wordless["prefix"] + after,
            "bare": full["negative"]
            + ([yue2.MUSIC_START] if mode == "off" else [yue2.ABC_START, *after]),
        }
        chosen = [prefixes[name] for name in weights]
        original = encoder._music_tokens

        def music_tokens(tokens, prefix, dtype):
            room = encoder.config.max_position_embeddings - max(map(len, chosen))
            # The sound needs one place more for each token.
            whole = (encoder.config.max_position_embeddings - len(prefix) - 3) // 2
            longest = min(tokens["max_tokens"], room, whole)
            if longest < 1:
                raise ValueError("The style and lyrics leave no room for music. Shorten them.")
            return generate(
                encoder, chosen, list(weights.values()), seed, longest, dtype,
                penalty_window=penalty_window, temperature=temperature, top_p=top_p, top_k=top_k,
                repetition_penalty=repetition_penalty,
                min_tokens=min(round(min_seconds * RATE), longest),
            )  # fmt: skip

        encoder._music_tokens = music_tokens
        try:
            conditioning = clip.encode_from_tokens_scheduled(full)
        finally:
            encoder._music_tokens = original
        return conditioning, conditioning[0][1]["yue2_frames"] / RATE


# What the makers of RS-FTW give for it; ComfyUI's workflows carry the values of YuE2 3B.
FTW_VALUES = {
    "temperature": 0.92,
    "repetition_penalty": 1.3,
    "cfg_scale": 1.6,
    "lyrics_guidance": 1.6,
    "penalty_window": 100,
    "min_seconds": 30,
}
_VALUES_3B = {"temperature": 1.0, "repetition_penalty": 1.2}


def adapt(prompt):
    """RS-FTW in a workflow made for YuE2 3B (a cover): its own values, where nobody set others."""
    for node in prompt.values():
        if node["class_type"] != "YuE2GenerateMusic":
            continue
        loader = prompt.get(str((node["inputs"].get("clip") or [None])[0])) or {}
        name = str((loader.get("inputs") or {}).get("ckpt_name") or "").lower()
        if "ftw" not in name:
            continue
        inputs = node["inputs"]
        for key, value in FTW_VALUES.items():
            if key not in inputs or inputs[key] == _VALUES_3B.get(key):
                inputs[key] = value
        inputs.setdefault("abc", "")
        node["class_type"] = "RFYuE2Music"
