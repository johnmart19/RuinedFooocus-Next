"""A song's plan (YuE2 writes melody and chords first, as ABC notation), checked before use.

Now and then the model falls into a loop: the plan never ends, and the song made from it
repeats a few syllables from start to end. Such a plan is thrown away and written again."""

import re

# A whole song of 4 to 5 minutes took under 3000; one in a loop goes on to any limit.
MOST_TOKENS = 5000
TRIES = 3
# So many bars, and fewer than this share of them different: a loop as well.
BARS, DIFFERENT = 64, 0.12


def bars(plan):
    """The bars of a plan without its header lines ("K:Am") and words ("w: ...")."""
    music = [line for line in str(plan).splitlines() if not re.match(r"\s*[A-Za-z]:|\s*%", line)]
    return [bar.strip() for bar in re.split(r"[|:\[\]]+", " ".join(music)) if bar.strip()]


def variety(plan):
    """The share of different bars, 1 for a plan too short to judge."""
    found = bars(plan)
    return len(set(found)) / len(found) if len(found) >= BARS else 1.0


def broken(plan, tokens, limit):
    return tokens >= limit or variety(plan) < DIFFERENT


def written(write, seed, limit):
    """The first whole plan of a few tries. ``write(seed)``: (plan, its tokens). When every
    try loops, the most varied one."""
    tries = []
    for number in range(TRIES):
        plan, tokens = write((seed + 1009 * number) % 2**64)
        print(f"[Music] Plan: {tokens} tokens, {variety(plan):.0%} different bars", flush=True)
        if not broken(plan, tokens, limit):
            return plan
        print(f"[Music] The song's plan ran in a loop: try {number + 1} of {TRIES}", flush=True)
        tries.append(plan)
    return max(tries, key=variety)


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
        limit = min(int(max_abc_tokens), MOST_TOKENS)

        def write(seed):
            tokens = clip.tokenize(
                style, lyrics=lyrics, cot=mode, seed=seed, max_tokens=limit,
                penalty_window=penalty_window,
            )  # fmt: skip
            ids = clip.generate(tokens, max_length=limit, seed=seed, **values)
            return clip.decode(ids), len(ids)

        return (written(write, int(seed), limit),)


def check_plans(prompt):
    for node in prompt.values():
        if node["class_type"] == "YuE2GenerateABC":
            node["class_type"] = "RFSongPlan"
