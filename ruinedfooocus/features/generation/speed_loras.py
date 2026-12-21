"""Few-step LoRAs that make a video model fast: one table for Chat and the Video page.

Wan 2.2 5B runs 20 steps with two passes each. With Turbo (4 single passes) a 2-second
1280x704 clip took 40-47 s instead of 210 s on an RX 7900 XTX, and looked better. FastWan
(3 steps) came out blurry, so it is not listed."""

import re
from pathlib import Path

STRENGTH = 1.0
SPEED_LORAS = (
    {
        "model": r"wan2[._]2.*ti2v.*5b",
        "lora": r"wan2[._]?2.*ti2v.*5b.*turbo.*lora",
        "steps": 4,
        "cfg": 1.0,
        "download": {
            "url": "https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/LoRAs/"
            "Wan22-Turbo/Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors",
            "filename": "Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors",
            "path_key": "path_loras",
            "media": "video",
            "sha256": "0ace5244e3d1256f884662c261b017249796cf5b95f05d5ed93cc02a478967b8",
            "size": 332348584,
        },
    },
)


def for_model(model, loras):
    """{lora (its installed name or None), strength, steps, cfg, download} for a model the
    table knows, else None. A checkpoint with such a LoRA merged in needs none."""
    name = Path(str(model or "").replace("\\", "/")).name
    if re.search("turbo|fastwan|distill|lightning", name, re.I):
        return None
    for entry in SPEED_LORAS:
        if not re.search(entry["model"], name, re.I):
            continue
        lora = next((f for f in loras if re.search(entry["lora"], Path(f).stem, re.I)), None)
        return {
            "lora": lora,
            "strength": STRENGTH,
            "steps": entry["steps"],
            "cfg": entry["cfg"],
            "download": None if lora else entry["download"],
        }
    return None


def job_fields(model, loras):
    """The job settings that run ``model`` with its installed speed LoRA, or {}."""
    speed = for_model(model, loras)
    if not speed or not speed["lora"]:
        return {}
    return {
        "loras": [{"name": speed["lora"], "strength": speed["strength"]}],
        "steps": speed["steps"],
        "cfg": speed["cfg"],
    }
