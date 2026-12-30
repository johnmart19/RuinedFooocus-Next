"""One Hugging Face download in its own process, so RF can stop it.

The Xet downloader runs on its own threads and ignores errors raised from its progress
callback, so Pause and Stop could not end it inside the app's process. The parent
reads one line per update on stdout: ``P <bar> <done> <total>``, then ``D <path>`` or
``E <json>``. The token arrives in the ``RF_HF_TOKEN`` environment variable. An empty
staging folder downloads into the shared Hugging Face cache.
"""

import json
import os
import sys
import time


def _exit_with_parent():
    """End this process when the app's end of stdin closes (the app quit or died)."""
    import threading

    def watch():
        try:
            sys.stdin.read()
        except Exception:
            pass
        os._exit(3)

    threading.Thread(target=watch, name="rf-hub-parent", daemon=True).start()


def main(argv) -> int:
    repository, filename, revision, staging = argv
    _exit_with_parent()
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError
    from tqdm import tqdm

    out = sys.stdout

    class Progress(tqdm):
        def __init__(self, *args, **kwargs):
            kwargs["disable"] = False
            kwargs["file"] = sink
            self.last = 0.0
            super().__init__(*args, **kwargs)

        def update(self, amount=1):
            result = super().update(amount)
            now = time.monotonic()
            if now - self.last >= 0.25:
                self.last = now
                out.write(f"P {id(self)} {int(self.n)} {int(self.total or 0)}\n")
                out.flush()
            return result

    # tqdm draws nowhere; the bars only report through update().
    sink = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 - closed in finally
    try:
        path = hf_hub_download(
            repo_id=repository,
            filename=filename,
            revision=revision,
            local_dir=staging or None,
            tqdm_class=Progress,
            token=os.environ.get("RF_HF_TOKEN") or None,
        )
    except HfHubHTTPError as error:
        status = error.response.status_code if error.response is not None else 0
        out.write("E " + json.dumps({"status": status, "message": str(error)}) + "\n")
        return 2
    except Exception as error:
        out.write(
            "E " + json.dumps({"status": 0, "message": f"{type(error).__name__}: {error}"}) + "\n"
        )
        return 1
    finally:
        sink.close()
    out.write(f"D {path}\n")
    out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
