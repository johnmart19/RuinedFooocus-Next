from PIL import Image
from PIL.PngImagePlugin import PngImageFile
import json
from typing import Dict
from pathlib import Path
from ruinedfooocus.app.state import settings, path_manager


def format_metadata(metadata: Dict) -> Dict:
    """Format metadata into a more readable structure."""
    try:
        # Create formatted output dictionary
        formatted = {"File Path": metadata.get("file_path", "Unknown")}
        formatted["Settings"] = {
            key.capitalize(): metadata[key]
            for key in ("width", "height", "frames")
            if key in metadata
        }

        # Parse the parameters string if it exists
        if "parameters" in metadata:
            params = json.loads(metadata["parameters"])

            # Add generation parameters in a logical order
            if "Prompt" in params:
                formatted["Prompt"] = params["Prompt"].strip()
            if "Negative" in params:
                formatted["Negative Prompt"] = params["Negative"].strip()

            # Model information
            if "base_model_name" in params:
                formatted["Model"] = params["base_model_name"]
            # Optional rows are omitted when empty instead of printing a blank value.
            if params.get("base_model_hash"):
                formatted["Model Hash"] = params["base_model_hash"]

            # Generation settings
            settings = {}
            for key in [
                "steps",
                "cfg",
                "width",
                "height",
                "seed",
                "sampler_name",
                "scheduler",
                "clip_skip",
                "denoise",
            ]:
                if key in params and params[key] is not None:
                    settings[key.capitalize()] = params[key]
            formatted["Settings"].update(settings)

            if params.get("generation_width") and params.get("generation_height"):
                formatted["Generation size"] = (
                    f"{params['generation_width']} x {params['generation_height']}"
                )
            if params.get("width") and params.get("height"):
                formatted["Output size"] = f"{params['width']} x {params['height']}"
            if params.get("upscaler"):
                formatted["Upscale"] = {
                    "Model": params["upscaler"],
                    "Option": params.get("automatic_upscale", "Input image upscale"),
                }

            # Comment info
            if params.get("meta_comment"):
                formatted["Meta_Comment"] = params["meta_comment"]

            # Software info
            if params.get("software"):
                formatted["Software"] = params["software"]

            # LoRAs if present
            if "loras" in params and params["loras"]:
                formatted["LoRAs"] = params["loras"]

        return formatted
    except Exception as e:
        print(f"Error formatting metadata: {e}")
        return metadata


def get_png_metadata(image_path: str) -> Dict:
    """Extract metadata from PNG file."""
    with Image.open(image_path) as img:
        if getattr(img, "n_frames", 1) != 1:
            raise ValueError("Choose a single still image.")
        metadata = {}
        if isinstance(img, PngImageFile):
            for key, value in img.info.items():
                if isinstance(value, bytes):
                    try:
                        value = value.decode("utf-8")
                    except UnicodeDecodeError:
                        value = str(value)
                metadata[key] = value
        img.verify()
        return metadata


def connect_database(path=None):
    from ruinedfooocus.features.gallery.index_store import connect_index

    if path is None:
        from ruinedfooocus.core.paths import data_path

        path = data_path("cache", "images.db")
    return connect_index(path)


def get_media_metadata(path):
    from ruinedfooocus.features.models.image_scope import require_image_path

    require_image_path(path)
    if path.suffix.lower() in (".exr", ".avif"):
        from ruinedfooocus.features.image_processing.native_image_formats import read_image

        imported = read_image(path)
        metadata = dict(
            imported.metadata,
            width=imported.pixels.shape[1],
            height=imported.pixels.shape[0],
            frames=1,
            bit_depth=imported.bit_depth,
            color_space=imported.color_space,
        )
        parameters = metadata.get("parameters")
    else:
        with Image.open(path) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Choose a single still image.")
            metadata = {
                "width": image.width,
                "height": image.height,
                "frames": getattr(image, "n_frames", 1),
            }
            parameters = image.info.get("parameters") or image.info.get("comment")
    if isinstance(parameters, bytes):
        parameters = parameters.decode("utf-8", errors="replace")
    if parameters:
        try:
            data = json.loads(parameters)
            if isinstance(data, str):
                data = json.loads(data)
            if isinstance(data, dict):
                metadata["parameters"] = json.dumps(data)
        except (ValueError, TypeError):
            pass
    return metadata


class ImageBrowser:
    def __init__(self):
        from ruinedfooocus.core.cache_contract import configured_cache_root

        self.path_manager = path_manager
        self.base_path = Path(self.path_manager.model_paths["temp_outputs_path"])
        self._database_path = configured_cache_root(self.path_manager) / "images.db"
        connect_database(self._database_path).close()
        self.images_per_page = min(
            100, max(1, int(settings.default_settings.get("images_per_page", 100)))
        )

    def needs_initial_scan(self):
        from ruinedfooocus.features.gallery.index_store import index_connection

        with index_connection(self) as connection:
            revision = connection.execute(
                "SELECT revision FROM library_snapshot WHERE id=1"
            ).fetchone()[0]
        return revision == 0

    def _warm_page(self, page, search, size, cache):
        """Make the next page's grid thumbnails while the current one is viewed.

        A full-size output takes a 1024 px WebP encode; a new page of 100 took
        seconds. Encoded thumbnails are disk-cached and leased like any page,
        so "Next" then only copies them. One warm-up at a time, newest wins,
        on fewer threads than a page the user is waiting for.
        """
        import threading

        lock = self.__dict__.setdefault("_warm_lock", threading.Lock())
        with lock:
            self._warm_request = (page, search, size)
            if getattr(self, "_warming", False):
                return
            self._warming = True

        def run():
            try:
                from concurrent.futures import ThreadPoolExecutor
                from ruinedfooocus.features.gallery.index_store import (
                    index_connection,
                    page_snapshot,
                )
                from ruinedfooocus.features.gallery.thumbnails import grid_thumbnail_batch

                done = None
                while True:
                    with lock:
                        request = self._warm_request
                        if request == done:
                            # Retire atomically with the check for a newer request.
                            self._warming = False
                            return
                    try:
                        with index_connection(self) as connection:
                            rows = page_snapshot(connection, *request[:2], request[2])[3]
                        with grid_thumbnail_batch(cache) as thumbnail:
                            with ThreadPoolExecutor(3, thread_name_prefix="gallery-warm") as pool:
                                list(pool.map(lambda row: thumbnail(row[0]), rows))
                    except Exception:
                        # A warm-up only saves time; the page itself reports errors.
                        pass
                    done = request
            except BaseException:
                # A normal retirement already handed off the slot. Only clear it
                # here if this worker exits before that handoff.
                with lock:
                    self._warming = False
                raise

        threading.Thread(target=run, name="gallery-warm-page", daemon=True).start()

    def add_image(self, full_path, rel_path, metadata, commit=False):
        """Record a newly saved image as a scan would, so it sorts by its time now."""
        import os

        from ruinedfooocus.core.cache_contract import canonical_path_key
        from ruinedfooocus.features.gallery.index_store import index_connection

        path = Path(full_path)
        status = path.stat()
        identity = os.path.normcase(os.path.join(canonical_path_key(path.parent), path.name))
        with index_connection(self) as connection:
            connection.execute(
                "INSERT INTO images(fullpath,path,json,identity,size,mtime_ns,ctime_ns) "
                "VALUES(?,?,?,?,?,?,?) ON CONFLICT(identity) DO UPDATE SET "
                "fullpath=excluded.fullpath,path=excluded.path,json=excluded.json,"
                "size=excluded.size,mtime_ns=excluded.mtime_ns,ctime_ns=excluded.ctime_ns",
                (
                    str(path),
                    str(rel_path),
                    json.dumps(metadata),
                    identity,
                    status.st_size,
                    status.st_mtime_ns,
                    status.st_ctime_ns,
                ),
            )
            if commit:
                connection.commit()

    def update_images(
        self,
        locale=None,
        *,
        cancelled=None,
        progress=None,
        publish=None,
        only_if_uninitialized=False,
    ):
        """Refresh changed files without replacing the previous committed snapshot early."""
        import errno
        import html
        from concurrent.futures import CancelledError
        from ruinedfooocus.features.gallery.index_store import (
            MediaMetadataError,
            index_connection,
            incremental_scan,
        )

        try:
            self.base_path = self.path_manager.get_abspath(self.path_manager.paths["path_outputs"])
            # Keep the first configured spelling/order, while treating aliases
            # to one directory as one scan root.
            scan_folders = {}
            for folder in [self.base_path] + settings.default_settings.get("archive_folders", []):
                scan_folders.setdefault(Path(folder).resolve(), Path(folder))

            def metadata(path):
                try:
                    return (
                        get_png_metadata(str(path))
                        if path.suffix.lower() == ".png"
                        else get_media_metadata(path)
                    )
                except (ValueError, OSError, Image.DecompressionBombError) as error:
                    # Preserve filesystem/resource failures; only decoder rejection
                    # of a stable individual file is safe to omit from this index.
                    if isinstance(error, OSError) and error.errno in errno.errorcode:
                        raise
                    raise MediaMetadataError(f"{type(error).__name__}: {error}") from error

            with index_connection(self) as connection:
                result = incremental_scan(
                    connection,
                    scan_folders.values(),
                    metadata,
                    cancelled=cancelled,
                    progress=progress,
                    publish=publish,
                    only_if_uninitialized=only_if_uninitialized,
                )
            if result is None:
                return None
            self.last_scan = result

            # Markdown status: resolve "..\" segments and keep Windows backslashes literal.
            folders = ", ".join(f"`{folder.resolve()}`" for folder in scan_folders.values())
            from ruinedfooocus.core.translation_manager import localize

            status = localize(
                "Found {count} images in {folders} and subfolders",
                locale,
                count=result.count,
                folders=folders,
            )
            if result.skipped:
                status += "\n\n" + localize(
                    "Skipped {count} unreadable files: {files}",
                    locale,
                    count=result.skipped,
                    files=html.escape("; ".join(result.warnings)),
                )
            return status
        except CancelledError:
            raise
        except Exception as error:
            from ruinedfooocus.core.translation_manager import localize

            return localize("Error updating folder: {error}", locale, error=error)
