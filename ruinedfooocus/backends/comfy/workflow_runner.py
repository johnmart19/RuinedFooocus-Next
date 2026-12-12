"""Execute a ComfyUI prompt with ComfyUI's own executor inside RF's process.

The executor keeps its node cache between runs, so repeated generations with the
same model reuse loaded weights exactly as ComfyUI does. Progress, cancellation and
image outputs are adapted to RF's callers; ComfyUI itself is not modified.
"""

import asyncio
from pathlib import Path
import threading
import uuid


class WorkflowError(RuntimeError):
    """The prompt failed validation or execution; the message is readable."""


class _Server:
    """The part of ComfyUI's PromptServer the executor uses."""

    def __init__(self):
        self.client_id = None
        self.last_node_id = None
        self.last_prompt_id = None
        self.events = None

    def queue_updated(self):
        pass

    def send_sync(self, event, data, sid=None):
        if self.events is not None:
            self.events(event, data)


_lock = threading.Lock()
_executor = None
_server = _Server()


def _get_executor():
    global _executor
    if _executor is None:
        import execution

        _executor = execution.PromptExecutor(
            _server,
            cache_type=execution.CacheType.CLASSIC,
            cache_args={"lru": 0, "ram": 0.0, "ram_inactive": 0.0},
        )
    return _executor


def validation_errors(prompt, outputs):
    """Readable validation problems; an empty list means the prompt can run."""
    import execution

    valid, error, good, node_errors = asyncio.run(
        execution.validate_prompt(str(uuid.uuid4()), prompt, list(outputs))
    )
    if valid:
        return []
    problems = []
    for node_id, detail in (node_errors or {}).items():
        kind = detail.get("class_type", "?")
        for item in detail.get("errors", []):
            problems.append(
                f"{kind} ({node_id}): {item.get('message')} {item.get('details', '')}".strip()
            )
    if not problems and error:
        problems.append(f"{error.get('message', '')} {error.get('details', '')}".strip())
    return problems


def run(prompt, outputs, *, progress=None, check_cancelled=None):
    """Run ``prompt`` and return the image files its ``outputs`` nodes wrote.

    ``progress(step, total)`` receives sampler progress; ``check_cancelled()``
    returning True interrupts the run, which then raises ``WorkflowError``.
    """
    import comfy.model_management
    import comfy.utils
    import folder_paths

    problems = validation_errors(prompt, outputs)
    if problems:
        raise WorkflowError("; ".join(problems[:5]))

    def hook(value, total, preview=None, node_id=None):
        if check_cancelled is not None and check_cancelled():
            comfy.model_management.interrupt_current_processing(True)
        if progress is not None:
            progress(value, total)

    with _lock:
        executor = _get_executor()
        previous = comfy.utils.PROGRESS_BAR_HOOK
        comfy.utils.set_progress_bar_global_hook(hook)
        try:
            result = executor.execute(prompt, str(uuid.uuid4()), {}, list(outputs))
        finally:
            comfy.utils.set_progress_bar_global_hook(previous)
            comfy.model_management.interrupt_current_processing(False)
    if not getattr(result, "success", False):
        messages = [
            data.get("exception_message") or data.get("message") or event
            for event, data in getattr(result, "status_messages", [])
            if event in ("execution_error", "execution_interrupted")
        ]
        raise WorkflowError(messages[0] if messages else "ComfyUI execution failed")
    files = []
    for node_id in outputs:
        for image in (result.history_result.get("outputs", {}).get(node_id, {}) or {}).get(
            "images", []
        ):
            directory = folder_paths.get_directory_by_type(image.get("type", "output"))
            files.append(Path(directory) / image.get("subfolder", "") / image["filename"])
    return files
