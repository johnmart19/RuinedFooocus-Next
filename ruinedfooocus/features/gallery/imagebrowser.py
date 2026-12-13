from PIL import Image
from PIL.PngImagePlugin import PngImageFile
import json
from typing import Dict
from pathlib import Path
from ruinedfooocus.app.state import settings, path_manager
from ruinedfooocus.core.translation_manager import localize
from ruinedfooocus.integrations.media_paths import media_file_url, upload_folder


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


def format_metadata_string(metadata: Dict, *, locale=None) -> str:
    """Convert formatted metadata into a readable string."""
    field_names = {
        "Negative Prompt": "Negative prompt",
        "Sampler_name": "Sampler",
        "Clip_skip": "Clip skip",
        "Cfg": "CFG",
    }

    def label(text):
        return text if locale in (None, "en") else localize(field_names.get(text, text), locale)

    try:
        formatted = format_metadata(metadata)
        output = []

        # File path
        output.append(f"{label('File')}: {formatted['File Path']}\n")

        # Prompt
        if "Prompt" in formatted:
            output.append(f"{label('Prompt')}:")
            output.append(formatted["Prompt"])
            output.append("")

        # Negative prompt
        if "Negative Prompt" in formatted and formatted["Negative Prompt"]:
            output.append(f"{label('Negative Prompt')}:")
            output.append(formatted["Negative Prompt"])
            output.append("")

        # Model info
        if "Model" in formatted:
            output.append(f"{label('Model')}: {formatted['Model']}")
            if "Model Hash" in formatted:
                output.append(f"{label('Hash')}: {formatted['Model Hash']}")
            output.append("")

        # Settings
        if "Settings" in formatted:
            output.append(f"{label('Generation Settings')}:")
            for key, value in formatted["Settings"].items():
                output.append(f"  {label(key)}: {value}")
            output.append("")

        for key in ("Generation size", "Output size"):
            if key in formatted:
                output.append(f"{label(key)}: {formatted[key]}")
        if "Upscale" in formatted:
            output.append(
                f"{label('Upscale')}: {formatted['Upscale']['Option']} ({formatted['Upscale']['Model']})"
            )

        # Comment
        if "Meta_Comment" in formatted:
            output.append(f"{label('Comment')}: {formatted['Meta_Comment']}")

        # Software
        if "Software" in formatted:
            output.append(f"{label('Software')}: {formatted['Software']}")

        # LoRAs
        if "LoRAs" in formatted and formatted["LoRAs"]:
            output.append(f"\n{label('LoRAs')}:")
            for lora in formatted["LoRAs"]:
                output.append(f"  {lora}")

        return "\n".join(output)
    except Exception as e:
        return f"Error formatting metadata string: {e}\n\nRaw metadata:\n{json.dumps(metadata, indent=2)}"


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


def public_file_urls(items, request=None):
    """Serve cached page thumbnails via the backend media endpoint."""
    if not items:
        return items
    prefix = ""
    if request is not None:
        http = getattr(request, "request", request)
        prefix = (getattr(http, "scope", {}) or {}).get("root_path", "").rstrip("/")
    return [(media_file_url(path, base_url=prefix), caption) for path, caption in items]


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

    def num_images_pages(self, search=""):
        from ruinedfooocus.features.gallery.index_store import index_connection, IMAGE_ROWS

        with index_connection(self) as connection:
            where, query = ("json LIKE ? AND ", (f"%{search}%",)) if search else ("", ())
            image_cnt = connection.execute(
                f"SELECT count(*) FROM images WHERE {where}{IMAGE_ROWS}", query
            ).fetchone()[0]
        pages = max(1, (image_cnt + self.images_per_page - 1) // self.images_per_page)
        return image_cnt, pages

    def needs_initial_scan(self):
        from ruinedfooocus.features.gallery.index_store import index_connection

        with index_connection(self) as connection:
            revision = connection.execute(
                "SELECT revision FROM library_snapshot WHERE id=1"
            ).fetchone()[0]
        return revision == 0

    def load_images(
        self,
        page: int,
        search="",
        *,
        include_paths=False,
        locale=None,
        cancelled=None,
        include_page=False,
        page_size=None,
    ):
        from ruinedfooocus.core.translation_manager import localize
        from ruinedfooocus.features.gallery.index_store import (
            check_cancelled,
            index_connection,
            page_snapshot,
        )

        check_cancelled(cancelled)
        size = self.images_per_page if page_size is None else min(100, max(1, int(page_size)))
        with index_connection(self) as connection:
            count, pages, page, rows = page_snapshot(connection, page, search, size)
            database = getattr(self, "_database_path", None)
            if database is None:
                generation = (id(connection),)
            else:
                stat = Path(database).stat()
                generation = (
                    stat.st_dev,
                    stat.st_ino,
                    getattr(stat, "st_birthtime_ns", stat.st_ctime_ns),
                )
        image_paths = []
        cached_paths = []
        records = []
        from contextlib import nullcontext
        import os
        from ruinedfooocus.core.cache_contract import configured_cache_root
        from ruinedfooocus.features.gallery.actions import source_record
        from ruinedfooocus.features.gallery.thumbnails import (
            GRID_THUMBNAIL_SIDE,
            grid_thumbnail_batch,
        )
        from ruinedfooocus.features.models.model_identity import file_signature

        manager = getattr(self, "path_manager", None)
        cache = configured_cache_root(manager) if manager is not None else None
        copies = (
            grid_thumbnail_batch(cache) if cache is not None else nullcontext(lambda path: path)
        )
        upload = upload_folder(manager)
        generation = (
            str(cache),
            str(upload),
            GRID_THUMBNAIL_SIDE,
            getattr(self, "_output_storage_generation", 0),
            generation,
        )
        previous_assets = (
            getattr(self, "_page_assets", {})
            if getattr(self, "_page_generation", None) == generation
            else {}
        )
        page_assets = {}

        def prepare(row):
            """One row's display copy: (signature, cached path, record), or None."""
            fullpath, relpath = row[0], row[1]
            check_cancelled(cancelled)
            try:
                signature = tuple(file_signature(fullpath))
                asset = previous_assets.get(signature)
                cached = asset[0] if asset is not None else None
                if cached is not None:
                    try:
                        if Path(cached).is_file():
                            # Match native Gradio's renewed delete_cache grace period.
                            os.utime(cached, None)
                        else:
                            cached = None
                    except OSError:
                        cached = None
                if cached is None:
                    record = source_record(fullpath)
                    signature = tuple(record["signature"])
                    from ruinedfooocus.features.image_processing.native_image_formats import (
                        display_image,
                        needs_preview,
                    )

                    display = (
                        display_image(fullpath, cache) if needs_preview(fullpath) else fullpath
                    )
                    cached = str(thumbnail(display))
                else:
                    record = dict(path=signature[0], signature=list(signature), caption=asset[1])
                return signature, cached, record, (fullpath, relpath)
            except (OSError, ValueError) as error:
                # Files can disappear or be rejected between query and cache copy.
                # Say which and why: a page silently showing fewer images
                # cannot be diagnosed.
                print(f"Gallery page skipped {Path(fullpath).name}: {error}")
                return None

        with copies as thumbnail:
            # Decoding and encoding release the GIL: a cold page of large images is
            # several times faster on a few threads, and row order is kept.
            workers = min(8, max(1, len(rows)))
            if workers == 1:
                prepared = [prepare(row) for row in rows]
            else:
                from concurrent.futures import ThreadPoolExecutor

                with ThreadPoolExecutor(workers, thread_name_prefix="gallery-page") as pool:
                    prepared = list(pool.map(prepare, rows))
        check_cancelled(cancelled)
        for item in prepared:
            if item is None:
                continue
            signature, cached, record, location = item
            page_assets[signature] = (cached, record["caption"])
            cached_paths.append((cached, record["caption"]))
            records.append(record)
            image_paths.append(location)
        # Immutable snapshots retain two pages (at most 200 assets). Every visit
        # still reads the index and current source signatures; stale workers can
        # only lose hits, never publish an old UI view or resurrect index rows.
        retained = [
            (key, value) for key, value in previous_assets.items() if key not in page_assets
        ]
        self._page_assets = dict(retained[-size:] + list(page_assets.items()))
        self._page_generation = generation
        if image_paths:
            first = (page - 1) * size + 1
            last = first + len(image_paths) - 1
            text = (
                localize("Images: {count}", locale, count=count)
                if pages == 1
                else localize(
                    "Images {first}–{last} of {count}", locale, first=first, last=last, count=count
                )
            )
        else:
            text = localize("No images found", locale)

        warm = getattr(self, "_warm_page", None)
        if cache is not None and page < pages and callable(warm):
            warm(page + 1, search, size, cache)
        result = (cached_paths, text)
        if include_page:
            return (*result, records, {"count": count, "pages": pages, "page": page})
        return (*result, records) if include_paths else result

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
