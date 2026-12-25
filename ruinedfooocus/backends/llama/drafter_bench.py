"""Find the fastest drafter for one chat model on this PC (Chat > Drafter > Find fastest).

Whether a drafter speeds a model up depends on the model, the GPU and the
backend, so RF measures instead of guessing. Measured on an RX 7900 XTX with
Vulkan: Muse Glimmer 1.5 ran 2.1x faster with its DFlash drafter, Qwen4 1.4x with
its MTP head, but gpt-oss-20b ran 207 tok/s without its EAGLE3 drafter and at
most 195 with it at any depth or confidence threshold.

Each option gets its own llama-server (the build and backend Chat uses), a
warm-up, then the same short prompts at temperature 0. The fastest wins when it
beats no drafter by more than 5 %; the result and the choice are saved in
Settings (llm_drafter_bench, llm_drafter_choice) and apply on the next load.
"""

import json
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

from ruinedfooocus.core.child_process import start_process

PROMPTS = (
    "Write a Python function that merges two sorted lists into one sorted list, "
    "with a docstring and two test cases.",
    "Write a vivid 80-word image-generation prompt for a rainy night street in Tokyo.",
    "Rewrite this prompt to be more vivid, keeping every element: a knight in silver "
    "armor on a hill at sunset, a castle behind him, banners in the wind.",
)
TOKENS = 256
MIN_GAIN = 1.05
STATE = {"running": False, "model": None, "done": 0, "total": 0, "result": None, "error": None}
_LOCK = threading.Lock()


def ended(error=None):
    """The measurement's task is over. One that was stopped while it waited never ran, so
    nothing else would clear ``running`` and every later start would be refused."""
    with _LOCK:
        if STATE["running"]:
            STATE.update(running=False, current=None, error=error)


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


# This PC only: a proxy set in Windows would be asked for 127.0.0.1 too.
_open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open


def _post(port, body):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with _open(request, timeout=600) as reply:
        return json.load(reply)


def _measure(executable, environment, arguments, check):
    port = _free_port()
    command = [str(executable), *arguments, "--host", "127.0.0.1", "--port", str(port)]
    # Tied to RF: when RF is killed, the engine and its graphics memory go with it.
    process, job = start_process(
        command,
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            check()
            if process.poll() is not None:
                return None
            try:
                with _open(f"http://127.0.0.1:{port}/health", timeout=2) as reply:
                    if json.load(reply).get("status") == "ok":
                        break
            except Exception:
                time.sleep(0.5)
        else:
            return None
        ask = {
            "max_tokens": TOKENS,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "low"},
        }
        _post(port, {**ask, "max_tokens": 32, "messages": [{"role": "user", "content": "Hi."}]})
        speeds, accepted, drafted = [], 0, 0
        for prompt in PROMPTS:
            check()
            timings = _post(port, {**ask, "messages": [{"role": "user", "content": prompt}]}).get(
                "timings", {}
            )
            speeds.append(timings.get("predicted_per_second") or 0)
            accepted += timings.get("draft_n_accepted") or 0
            drafted += timings.get("draft_n") or 0
        return {
            "tokens_per_second": round(sum(speeds) / len(speeds), 1),
            "acceptance": round(accepted / drafted, 2) if drafted else None,
        }
    finally:
        process.terminate()
        try:
            process.wait(20)
        except subprocess.TimeoutExpired:
            process.kill()
        if job:
            job.close()


def options(model, settings, gpu, backend):
    """[(choice, label, llama-server arguments)]: no drafter, the model's MTP head,
    and each drafter, at the depth Settings give this GPU vendor and one deeper (MTP
    at 3 beat 2 by 19% on the dense Qwen3.8-27B; on MoE Gemma 4 they tied)."""
    from ruinedfooocus.features.chat.draft_models import (
        built_in_mtp,
        drafter_arguments,
        drafters_for,
    )

    plain = {**settings, "llm_ngram_speculation": "Off", "llm_speculation": "Auto"}
    found = [("None", "No drafter", [])]
    choices = (["Built-in"] if built_in_mtp(model) else []) + [
        path.name for path, _ in drafters_for(model)
    ]
    for choice in choices:
        chosen = {**plain, "llm_drafter_choice": {Path(model).name: choice}}
        arguments = drafter_arguments(model, gpu=gpu, backend=backend, settings=chosen)
        if not arguments:
            continue
        label = "Built-in MTP" if choice == "Built-in" else choice
        found.append((choice, label, arguments))
        flag = "--spec-draft-n-max"
        if flag in arguments:
            deeper = int(arguments[arguments.index(flag) + 1]) + 1
            variant = f"{choice}@{deeper}"
            chosen = {**plain, "llm_drafter_choice": {Path(model).name: variant}}
            found.append(
                (
                    variant,
                    f"{label}, {deeper} tokens",
                    drafter_arguments(model, gpu=gpu, backend=backend, settings=chosen),
                )
            )
    return found


def run(model, settings, *, check=lambda: None, progress=lambda *_: None):
    """Measure every option; returns {"best", "results", "vendor", "backend", "time"}."""
    from ruinedfooocus.backends.llama.llama_installer import canonical_backend
    from ruinedfooocus.backends.llama.llama_server import (
        resolve_runtime,
        without_shader_generator,
    )
    from ruinedfooocus.backends.llama.speculation import runtime_vendor
    from ruinedfooocus.features.chat.draft_models import lookup_table_arguments

    backend = canonical_backend(settings.get("llama_backend", "Auto"))
    from ruinedfooocus.app.arguments import args
    from ruinedfooocus.packaging.backend_preferences import force_cpu_for_auxiliary

    gpu = not settings.get("cpu_everywhere") and not force_cpu_for_auxiliary(args)
    executable, environment, gpu, backend, _ = resolve_runtime(gpu, backend, check_cancelled=check)
    environment = without_shader_generator(environment, backend)  # As Chat starts it.
    base = [
        "--model",
        str(Path(model).resolve()),
        "--ctx-size",
        "4096",
        "--n-gpu-layers",
        "auto" if gpu else "0",
        "--parallel",
        "1",
        "--jinja",
        "--no-webui",
        *lookup_table_arguments(model),
    ]
    found = options(model, settings, gpu, backend)
    results = []
    for index, (choice, label, arguments) in enumerate(found):
        progress(index, len(found), label)
        measured = _measure(executable, environment, base + arguments, check)
        results.append({"choice": choice, "label": label, **(measured or {"failed": True})})
    plain = next(
        (row.get("tokens_per_second") or 0 for row in results if row["choice"] == "None"), 0
    )
    best = max(results, key=lambda row: row.get("tokens_per_second") or 0)
    if not plain or (best.get("tokens_per_second") or 0) < plain * MIN_GAIN:
        best = results[0]
    return {
        "best": best["choice"],
        "results": results,
        "vendor": runtime_vendor(backend) if gpu else "cpu",
        "backend": backend,
        "time": time.time(),
    }


def save(settings_store, model, outcome):
    """Keep the result and make the winner this model's drafter choice."""
    values = settings_store.default_settings
    name = Path(model).name
    values["llm_drafter_choice"] = {
        **(values.get("llm_drafter_choice") or {}),
        name: outcome["best"],
    }
    values["llm_drafter_bench"] = {**(values.get("llm_drafter_bench") or {}), name: outcome}
    settings_store.save_settings()
