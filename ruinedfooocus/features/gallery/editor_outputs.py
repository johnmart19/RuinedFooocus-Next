"""Editor results that never reach the Gallery."""

from pathlib import Path

import ruinedfooocus.app.state as shared


def remove_unpublished_outputs(result):
    """Delete image files an editor operation wrote before its result was refused."""
    outputs = shared.path_manager.model_paths.get("temp_outputs_path")
    if not outputs:
        return
    for entry in result or ():
        try:
            path = Path(str(entry))
            if path.is_file() and path.resolve().is_relative_to(Path(outputs).resolve()):
                path.unlink()
        except OSError:
            pass
