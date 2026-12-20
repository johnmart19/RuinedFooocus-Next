"""Editor results that never reach the Gallery."""

from pathlib import Path

import ruinedfooocus.app.state as shared


def remove_unpublished_outputs(result):
    """Delete image files an editor operation wrote before its result was refused."""
    for entry in result or ():
        candidate = getattr(entry, "original", entry)
        try:
            path = Path(str(candidate))
        except TypeError:
            continue
        outputs = Path(shared.path_manager.model_paths.get("temp_outputs_path") or "")
        try:
            if (
                path.is_file()
                and outputs.parts
                and path.resolve().is_relative_to(outputs.resolve())
            ):
                path.unlink()
        except OSError:
            pass
