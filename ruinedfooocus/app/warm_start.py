"""Settings → "Preload image model": the start model's files are read into free RAM.

The system keeps what was read for as long as nothing else needs the memory, so the first
picture does not wait for the disk. No graphics memory is used, and nothing is read on a
PC with too little free RAM, beside a game or once a job has started.
"""

import logging
import time

CHUNK = 16 * 1024**2
# Left free for other programs, as a part of all RAM.
KEEP_FREE = 0.25


def model_files(name):
    """The files the start model's own workflow loads: model, text encoder and VAE."""
    from pathlib import Path

    from ruinedfooocus.backends.comfy.workflow_runner import installed_model_files
    from ruinedfooocus.features.generation import comfy_templates

    path = comfy_templates._resolve(name)
    template = comfy_templates.template_for(path) if path is not None else None
    if template is None:
        return []
    prompt, _ = comfy_templates.compose(template, path, {})
    return list(dict.fromkeys([Path(path), *installed_model_files(prompt)]))


def read_ahead(files, wanted=lambda: True, memory=None):
    """Read ``files`` while there is room and ``wanted()``; the bytes read."""
    if memory is None:
        import psutil

        memory = psutil.virtual_memory
    done = 0
    for file in files:
        now = memory()
        if now.available - file.stat().st_size < now.total * KEEP_FREE:
            continue
        with open(file, "rb", buffering=0) as stream:
            buffer = bytearray(CHUNK)
            while size := stream.readinto(buffer):
                done += size
                if not wanted():
                    return done
    return done


def preload(name):
    """Called in the background after the start; never stops RF."""
    from ruinedfooocus.app import game_watch, resource_monitor

    try:
        from comfy.cli_args import args

        if args.fast_disk:  # Models are read past the system's cache then.
            return 0
        began = time.perf_counter()
        done = read_ahead(
            model_files(name),
            wanted=lambda: game_watch.running() is None and not resource_monitor._busy(),
        )
        if done:
            print(
                f"Start model: {done / 1024**3:.1f} GB read into free RAM "
                f"in {time.perf_counter() - began:.0f} s.",
                flush=True,
            )
        return done
    except Exception as error:
        logging.debug("The start model was not read ahead: %s", error)
        return 0
