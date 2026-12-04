"""Incremental SQLite publication: readers keep the last complete Library snapshot."""

from concurrent.futures import CancelledError
from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import threading
import time

from ruinedfooocus.core.preparation import preparation_service
from ruinedfooocus.core.cache_contract import canonical_path_key

SCHEMA_VERSION = 2
MEDIA_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".exr", ".avif"})
# The worker's in-progress preview (`preview.jpg`, `preview-<job>.jpg`) sits beside the
# dated output folders; it is working state, not a result.
LIVE_PREVIEW = re.compile(r"preview(-[\w-]+)?\.jpe?g", re.IGNORECASE)


def discard_live_previews(current, *, keep=(), max_age=86400):
    """Delete a finished job's preview(s) unless kept as a result, and day-old previews.

    A preview grid returned as a result must outlive its job for the viewer, so a
    later job removes it.
    """
    current = Path(current)
    kept = {str(Path(path)) for path in keep if isinstance(path, (str, Path))}
    stem = current.stem.split("-")[0]
    try:
        candidates = list(current.parent.glob(f"{stem}-*{current.suffix}"))
        candidates.extend(current.parent.glob(f".{stem}-*.tmp"))
    except OSError:
        return
    for path in candidates:
        try:
            stale = time.time() - path.stat().st_mtime > max_age
            same_job = (
                path == current
                or path.stem.startswith(f"{current.stem}-")
                or path.name.startswith(f".{current.stem}")
            )
            if (same_job and str(path) not in kept) or stale:
                path.unlink()
        except OSError:
            continue


def _suffix_filter(column="fullpath"):
    """One suffix comparison per length: several times faster than a LIKE per suffix."""
    lengths = {}
    for suffix in sorted(MEDIA_SUFFIXES):
        lengths.setdefault(len(suffix), []).append(f"'{suffix}'")
    return (
        "("
        + " OR ".join(
            f"lower(substr({column}, -{length})) IN ({', '.join(values)})"
            for length, values in sorted(lengths.items())
        )
        + ")"
    )


IMAGE_ROWS = _suffix_filter()
_LOCKS = {}
_LOCKS_GUARD = threading.Lock()


class MediaMetadataError(ValueError):
    """One stable file was rejected by a media decoder, not by index storage."""


def _writer_lock(key):
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(str(key), threading.RLock())


def check_cancelled(cancelled):
    if cancelled is not None and cancelled.is_set():
        raise CancelledError("Gallery refresh was cancelled")


# Every column a refresh compares and an unfiltered page reads. The metadata
# JSON (kilobytes per image) sits before them in each row, so without this
# index each lookup also walks that JSON's overflow pages. Additive: an older
# application opens the same schema version and ignores it.
_SIGNATURE_INDEX = (
    "CREATE INDEX IF NOT EXISTS image_signature ON "
    "images(identity, size, mtime_ns, ctime_ns, path, fullpath)"
)


# What a search reads: one short line of each image's path and metadata
# values, without keys or hashes, kept beside the image row it describes.
# Searching every row's full metadata JSON read about 190 MB at 30,000
# images. Additive, like the index above; the refresh keeps it current and a
# search uses it only while it matches the latest refresh.
_SEARCH_TABLES = (
    "CREATE TABLE IF NOT EXISTS image_search(image INTEGER PRIMARY KEY, identity text, "
    "size integer, mtime_ns integer, ctime_ns integer, path text, text text NOT NULL)",
    "CREATE TABLE IF NOT EXISTS image_search_state(id integer PRIMARY KEY CHECK(id=1), "
    "revision integer NOT NULL)",
)
_HASH = re.compile(r"[0-9a-fA-F]{32,}")


def search_text(relative, metadata):
    """The searchable values of one image: its path and every metadata value.

    Nested JSON (the generation parameters are JSON inside JSON) is read as
    values, so key names never match and an escaped character is found as
    the character. Hashes are left out; the text is case-folded.
    """
    values = [str(relative or "")]

    def walk(value, depth=0):
        if depth > 8:
            return
        if isinstance(value, str):
            text = value.strip()
            if text[:1] in "{[":
                try:
                    walk(json.loads(text), depth + 1)
                    return
                except ValueError:
                    pass
            if text and not _HASH.fullmatch(text):
                values.append(text[:4096])
        elif isinstance(value, bool) or value is None:
            return
        elif isinstance(value, (int, float)):
            values.append(str(value))
        elif isinstance(value, dict):
            for item in value.values():
                walk(item, depth + 1)
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item, depth + 1)

    try:
        walk(json.loads(metadata) if isinstance(metadata, str) else metadata)
    except (TypeError, ValueError):
        values.append(str(metadata))
    return "\n".join(dict.fromkeys(values)).casefold()


def _refresh_search(connection, revision, *, batch=256):
    """Rebuild the search line of each image row that changed, then mark it current."""
    stale = [
        row[0]
        for row in connection.execute(
            "SELECT images.rowid FROM images LEFT JOIN image_search s ON s.image = images.rowid "
            "WHERE s.image IS NULL OR s.identity IS NOT images.identity "
            "OR s.size IS NOT images.size OR s.mtime_ns IS NOT images.mtime_ns "
            "OR s.ctime_ns IS NOT images.ctime_ns OR s.path IS NOT images.path"
        )
    ]
    for start in range(0, len(stale), batch):
        chunk = stale[start : start + batch]
        rows = connection.execute(
            "SELECT rowid,identity,size,mtime_ns,ctime_ns,path,json FROM images "
            f"WHERE rowid IN ({','.join('?' * len(chunk))})",
            chunk,
        ).fetchall()
        connection.executemany(
            "INSERT OR REPLACE INTO image_search(image,identity,size,mtime_ns,ctime_ns,path,text) "
            "VALUES(?,?,?,?,?,?,?)",
            [(*row[:6], search_text(row[5], row[6])) for row in rows],
        )
    connection.execute("DELETE FROM image_search WHERE image NOT IN (SELECT rowid FROM images)")
    connection.execute(
        "INSERT OR REPLACE INTO image_search_state(id, revision) VALUES(1, ?)", (revision,)
    )


def _search_is_current(connection):
    """The search lines describe exactly the rows of the latest refresh."""
    state = connection.execute("SELECT revision FROM image_search_state WHERE id=1").fetchone()
    revision = connection.execute("SELECT revision FROM library_snapshot WHERE id=1").fetchone()
    return (
        state is not None
        and revision is not None
        and state[0] == revision[0] != 0
        and connection.execute("SELECT count(*) FROM images").fetchone()[0]
        == connection.execute("SELECT count(*) FROM image_search").fetchone()[0]
    )


def ensure_schema(connection):
    """Keep old rows; their missing signatures make the first refresh a cold scan."""
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    if version == SCHEMA_VERSION:
        if not connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='image_search_state'"
        ).fetchone():
            with connection:
                connection.execute(_SIGNATURE_INDEX)
                for statement in _SEARCH_TABLES:
                    connection.execute(statement)
        return
    if version != 0:
        raise ValueError("This Gallery index schema needs its matching application version")
    with connection:
        connection.execute("CREATE TABLE IF NOT EXISTS images(fullpath text, path text, json text)")
        columns = {row[1] for row in connection.execute("PRAGMA table_info(images)")}
        for column, kind in (
            ("identity", "text"),
            ("size", "integer"),
            ("mtime_ns", "integer"),
            ("ctime_ns", "integer"),
        ):
            if column not in columns:
                connection.execute(f"ALTER TABLE images ADD COLUMN {column} {kind}")
        connection.execute("CREATE UNIQUE INDEX IF NOT EXISTS image_identity ON images(identity)")
        connection.execute(_SIGNATURE_INDEX)
        for statement in _SEARCH_TABLES:
            connection.execute(statement)
        connection.execute(
            "CREATE TABLE IF NOT EXISTS library_snapshot(id integer PRIMARY KEY CHECK(id=1), "
            "revision integer NOT NULL, roots text NOT NULL)"
        )
        connection.execute("INSERT OR IGNORE INTO library_snapshot VALUES(1,0,'[]')")
        connection.execute(f"PRAGMA user_version={SCHEMA_VERSION}")


def connect_index(path, *, create_parent=True):
    path = Path(path)
    from ruinedfooocus.core.paths import data_path, ensure_app_directory

    try:
        relative = path.parent.relative_to(data_path("cache"))
    except ValueError:
        if create_parent:
            path.parent.mkdir(parents=True, exist_ok=True)
        elif not path.parent.is_dir():
            raise FileNotFoundError(f"Gallery cache folder is unavailable: {path.parent}") from None
    else:
        ensure_app_directory("cache", *relative.parts)
    try:
        status = path.lstat()
    except FileNotFoundError:
        pass
    else:
        if stat.S_ISLNK(status.st_mode) or getattr(status, "st_file_attributes", 0) & 0x400:
            raise OSError(f"Gallery index cannot follow a link or reparse point: {path}")
    with _writer_lock(canonical_path_key(path)):
        connection = sqlite3.connect(path, timeout=5, check_same_thread=False)
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            ensure_schema(connection)
        except BaseException:
            connection.close()
            raise
    return connection


@contextmanager
def index_connection(browser):
    """A callback owns its connection; legacy injected in-memory fixtures stay usable."""
    path = getattr(browser, "_database_path", None)
    if path is None:
        # No application caller shares this path: it supports isolated caller fixtures.
        yield browser.sql_conn
        return
    manager = getattr(browser, "path_manager", None)
    if manager is not None and hasattr(manager, "ensure_default_storage"):
        manager.ensure_default_storage()
        # Deleting the profile can restore the factory cache root. Lease and
        # reopen that current database, retaining the old custom cache untouched.
        path = Path(manager.model_paths["cache_path"]) / "images.db"
        browser._database_path = path
    with preparation_service.artifact_lease(path):
        legacy = getattr(browser, "sql_conn", None)
        if legacy is not None:
            legacy.close()
            browser.sql_conn = None
        # Deletion invalidates the old schema and any old handle. Initialize the
        # current database rather than reading an unlinked or empty replacement.
        connection = connect_index(path, create_parent=False)
        try:
            generation = getattr(manager, "_output_storage_generation", 0)
            if generation != getattr(browser, "_output_storage_generation", 0):
                from ruinedfooocus.core.paths import data_path

                root = str(data_path("outputs"))
                prefix = (root + os.sep).replace("!", "!!").replace("%", "!%").replace("_", "!_")
                with _writer_lock(canonical_path_key(path)), connection:
                    connection.execute(
                        "DELETE FROM images WHERE fullpath=? OR fullpath LIKE ? ESCAPE '!'",
                        (root, prefix + "%"),
                    )
                    connection.execute("UPDATE library_snapshot SET revision=0 WHERE id=1")
                browser._output_storage_generation = generation
            yield connection
        finally:
            connection.close()


@dataclass(frozen=True)
class ScanResult:
    count: int
    parsed: int
    reused: int
    removed: int
    revision: int
    seconds: float
    skipped: int = 0
    warnings: tuple[str, ...] = ()


def _signature(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _walk_error(error):
    raise error


def _library_files(folder, cancelled):
    """Yield (path, relative, identity, signature) for each media file under folder.

    Like os.walk (top-down, links to folders not followed), but each folder is
    resolved once and each file's size and times come from its directory entry:
    resolving and stating every file separately took most of a refresh of a
    large Library on Windows.
    """
    pending = [(folder, "")]
    while pending:
        directory, relative_directory = pending.pop()
        check_cancelled(cancelled)
        directory_key = canonical_path_key(directory)
        with os.scandir(directory) as listing:
            entries = list(listing)
        folders = []
        for entry in entries:
            name = entry.name
            relative = f"{relative_directory}{os.sep}{name}" if relative_directory else name
            if entry.is_dir():
                # As os.walk: a junction is entered, a symbolic link is not.
                if not entry.is_symlink():
                    folders.append((Path(entry.path), relative))
                continue
            if not entry.is_file() or os.path.splitext(name)[1].lower() not in MEDIA_SUFFIXES:
                continue
            if not relative_directory and LIVE_PREVIEW.fullmatch(name):
                continue
            path = Path(entry.path)
            identity = (
                canonical_path_key(path)
                if entry.is_symlink()
                else os.path.normcase(os.path.join(directory_key, name))
            )
            status = entry.stat()
            yield path, relative, identity, (status.st_size, status.st_mtime_ns, status.st_ctime_ns)
        # Reverse so folders are visited in listing order, as os.walk does.
        pending.extend(reversed(folders))


def _with_prefetched_metadata(files, connection, reader, *, workers=6, batch=128):
    """Pair each file with a future of its metadata when it must be parsed.

    Opening and verifying a picture is mostly file I/O and C code, so a few
    threads read ahead while the single writer keeps its one transaction and
    order. A future's exception is raised where the reader would have raised.
    """
    from concurrent.futures import ThreadPoolExecutor
    from itertools import islice

    pool = ThreadPoolExecutor(workers, thread_name_prefix="gallery-scan")
    try:
        files = iter(files)
        while chunk := list(islice(files, batch)):
            futures = {}
            for path, _relative, identity, signature in chunk:
                old = connection.execute(
                    "SELECT size,mtime_ns,ctime_ns FROM images WHERE identity=?", (identity,)
                ).fetchone()
                if old is None or tuple(old) != signature:
                    futures[identity] = pool.submit(reader, path)
            for item in chunk:
                yield item, futures.get(item[2])
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def incremental_scan(
    connection,
    folders,
    metadata_reader,
    *,
    cancelled=None,
    progress=None,
    publish=None,
    only_if_uninitialized=False,
):
    """Publish one transaction only after every root and changed source is stable.

    WAL readers remain on the previous committed snapshot throughout this scan.
    Metadata is parsed only for new/replaced files. Explicit decoder rejections
    skip one stable file and report it. Other failures/cancel roll back all
    upserts/removals. A missing or unreadable configured root also preserves it.
    Initial-only callers return None once a snapshot exists, under the same lock.
    """
    started = time.monotonic()
    roots = {}
    for folder in folders:
        folder = Path(folder)
        roots.setdefault(canonical_path_key(folder), folder)
    database = connection.execute("PRAGMA database_list").fetchone()[2]
    key = canonical_path_key(database) if database else id(connection)
    count = parsed = reused = 0
    skipped = rejected_rows = 0
    warnings = []
    with _writer_lock(key):
        ensure_schema(connection)
        check_cancelled(cancelled)
        if (
            only_if_uninitialized
            and connection.execute("SELECT revision FROM library_snapshot WHERE id=1").fetchone()[0]
        ):
            return None
        connection.execute("BEGIN IMMEDIATE")
        try:
            connection.execute("CREATE TEMP TABLE rf_seen(identity text PRIMARY KEY)")
            for folder in roots.values():
                check_cancelled(cancelled)
                if not folder.is_dir():
                    raise OSError(f"Library folder is unavailable: {folder}")
                files = _with_prefetched_metadata(
                    _library_files(folder, cancelled), connection, metadata_reader
                )
                for (path, relative, identity, signature), parsed_metadata in files:
                    check_cancelled(cancelled)
                    seen = connection.execute(
                        "INSERT OR IGNORE INTO rf_seen VALUES(?)", (identity,)
                    )
                    if not seen.rowcount:
                        continue
                    old = connection.execute(
                        "SELECT size,mtime_ns,ctime_ns,path,fullpath FROM images WHERE identity=?",
                        (identity,),
                    ).fetchone()
                    if old is not None and tuple(old[:3]) == signature:
                        if old[3] == relative and old[4] == str(path):
                            # Unchanged file at the same place: nothing to rewrite.
                            reused += 1
                            count += 1
                            if progress is not None and count % 32 == 0:
                                progress(count, parsed, reused)
                            continue
                        metadata = connection.execute(
                            "SELECT json FROM images WHERE identity=?", (identity,)
                        ).fetchone()[0]
                        # Root ordering can change the relative path without rereading a file.
                        try:
                            value = json.loads(metadata)
                        except (ValueError, TypeError):
                            old = None
                        else:
                            if not isinstance(value, dict):
                                old = None
                                value = {}
                            value["file_path"] = relative
                            metadata = json.dumps(value)
                    if old is None or tuple(old[:3]) != signature:
                        try:
                            value = (
                                parsed_metadata.result()
                                if parsed_metadata is not None
                                else metadata_reader(path)
                            )
                        except MediaMetadataError as error:
                            check_cancelled(cancelled)
                            if _signature(path) != signature:
                                raise OSError(
                                    f"Library source changed while scanning: {path}"
                                ) from error
                            rejected_rows += connection.execute(
                                "DELETE FROM images WHERE identity=?", (identity,)
                            ).rowcount
                            skipped += 1
                            if len(warnings) < 20:
                                warnings.append(f"{relative}: {error}"[:1024])
                            continue
                        if not isinstance(value, dict):
                            raise ValueError(f"Invalid Library metadata: {path}")
                        check_cancelled(cancelled)
                        if _signature(path) != signature:
                            raise OSError(f"Library source changed while scanning: {path}")
                        metadata = json.dumps(value | {"file_path": relative})
                        parsed += 1
                    else:
                        reused += 1
                    connection.execute(
                        "INSERT INTO images(fullpath,path,json,identity,size,mtime_ns,ctime_ns) "
                        "VALUES(?,?,?,?,?,?,?) ON CONFLICT(identity) DO UPDATE SET "
                        "fullpath=excluded.fullpath,path=excluded.path,json=excluded.json,"
                        "size=excluded.size,mtime_ns=excluded.mtime_ns,ctime_ns=excluded.ctime_ns",
                        (str(path), relative, metadata, identity, *signature),
                    )
                    count += 1
                    if progress is not None and (count == 1 or count % 32 == 0):
                        progress(count, parsed, reused)
            check_cancelled(cancelled)
            removed = (
                rejected_rows
                + connection.execute(
                    "DELETE FROM images WHERE identity IS NULL OR identity NOT IN (SELECT identity FROM rf_seen)"
                ).rowcount
            )
            connection.execute(
                "UPDATE library_snapshot SET revision=revision+1,roots=? WHERE id=1",
                (json.dumps(list(roots)),),
            )
            revision = connection.execute(
                "SELECT revision FROM library_snapshot WHERE id=1"
            ).fetchone()[0]
            connection.execute("DROP TABLE rf_seen")
            check_cancelled(cancelled)
            _refresh_search(connection, revision)
            # The caller's cancellation event and transaction commit are the final boundary.
            check_cancelled(cancelled)
            if publish is None:
                connection.commit()
            else:
                publish(connection.commit)
        except BaseException:
            connection.rollback()
            raise
    return ScanResult(
        count,
        parsed,
        reused,
        removed,
        revision,
        time.monotonic() - started,
        skipped,
        tuple(warnings),
    )


def gallery_record(browser, caption):
    """Resolve a rendered caption against indexed stills, never against a client path directly."""
    if not isinstance(caption, str) or len(caption) > 65536:
        raise ValueError("Select an image in Gallery first.")
    name, separator, path = caption.partition("\n")
    if not separator or not name or not path:
        raise ValueError("Select an image in Gallery first.")
    with index_connection(browser) as connection:
        row = connection.execute(
            f"SELECT fullpath,size,mtime_ns,ctime_ns FROM images WHERE fullpath=? AND {IMAGE_ROWS}",
            (path,),
        ).fetchone()
    if row is None or caption != f"{Path(row[0]).name}\n{row[0]}":
        raise ValueError("The image list changed. Select the image again.")
    from ruinedfooocus.features.gallery.actions import source_path

    record = dict(path=row[0], caption=caption, signature=list(row))
    source_path(record)
    return record


def page_snapshot(connection, page, search, per_page):
    """Count and page come from one stable read transaction; no full-index stat pass."""
    connection.execute("BEGIN")
    try:
        # Without a search no metadata is read: the page comes from the
        # signature index alone instead of every row's JSON. A search reads
        # the short search lines while they are current, else the JSON.
        if not search:
            where, query = "", ()
        elif _search_is_current(connection):
            where = "rowid IN (SELECT image FROM image_search WHERE instr(text, ?) > 0) AND "
            query = (str(search).casefold(),)
        else:
            where, query = "json LIKE ? AND ", (f"%{search}%",)
        try:
            page = max(1, int(page or 1))
        except (TypeError, ValueError, OverflowError):
            page = 1

        def count_rows():
            return connection.execute(
                f"SELECT count(*) FROM images WHERE {where}{IMAGE_ROWS}", query
            ).fetchone()[0]

        def read(page):
            # A search reads every row's metadata; its total comes with the page
            # from that one pass instead of a second full read for a count.
            total = ",count(*) OVER ()" if search else ""
            return connection.execute(
                f"SELECT fullpath,path,size,mtime_ns,ctime_ns{total} FROM images "
                f"WHERE {where}{IMAGE_ROWS} "
                "ORDER BY CASE WHEN path GLOB '[0-9]*' THEN 0 ELSE 1 END, "
                "CASE WHEN path GLOB '[0-9]*' THEN path END DESC, "
                "CASE WHEN path NOT GLOB '[0-9]*' THEN Upper(path) END ASC, fullpath ASC "
                "LIMIT ? OFFSET ?",
                (*query, per_page, (page - 1) * per_page),
            ).fetchall()

        if search:
            rows = read(page)
            # No row on page 1 is an empty result; a later empty page is past the end.
            count = rows[0][5] if rows else 0 if page == 1 else count_rows()
        else:
            # Without a search the count comes from the signature index alone.
            count = count_rows()
            rows = None
        pages = max(1, (count + per_page - 1) // per_page)
        if page > pages:
            page = pages
            rows = None
        if rows is None:
            rows = read(page) if count else []
        connection.commit()
        return count, pages, page, [row[:5] for row in rows]
    except BaseException:
        connection.rollback()
        raise
