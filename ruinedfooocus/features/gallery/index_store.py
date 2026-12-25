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

from ruinedfooocus.core import media_files
from ruinedfooocus.core.preparation import preparation_service
from ruinedfooocus.core.cache_contract import canonical_path_key

SCHEMA_VERSION = 2
MEDIA_SUFFIXES = (
    frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".exr", ".avif"})
    | media_files.LIBRARY_SUFFIXES
)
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


def _suffix_filter(column="fullpath", suffixes=MEDIA_SUFFIXES):
    """One suffix comparison per length: several times faster than a LIKE per suffix."""
    lengths = {}
    for suffix in sorted(suffixes):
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
# The Library's kind filter: still images, videos, audio or 3D models.
KIND_ROWS = {
    "image": _suffix_filter(suffixes=MEDIA_SUFFIXES - media_files.LIBRARY_SUFFIXES),
    "video": _suffix_filter(suffixes=media_files.VIDEO_SUFFIXES),
    # MIDI lists with audio: both come from audio models.
    "audio": _suffix_filter(suffixes=media_files.AUDIO_SUFFIXES | media_files.MIDI_SUFFIXES),
    # What a tool can listen to: no notes.
    "recording": _suffix_filter(suffixes=media_files.AUDIO_SUFFIXES),
    "3d": _suffix_filter(suffixes=media_files.MODEL_3D_SUFFIXES),
}


def folder_rows(folders):
    """The condition (and its parameters) for files inside these folders. The index is shared:
    another profile, or an output folder since changed, leaves rows this one must not show."""
    prefixes = {canonical_path_key(folder).rstrip("\\/") + os.sep for folder in folders}
    return (
        "(" + (" OR ".join("instr(identity, ?) = 1" for _ in prefixes) or "0") + ")",
        sorted(prefixes),
    )


def _values(data, found):
    """Every text and number inside this metadata, also in JSON kept as text; no names of
    fields, which would find every picture."""
    if isinstance(data, dict):
        for value in data.values():
            _values(value, found)
    elif isinstance(data, list):
        for value in data:
            _values(value, found)
    elif isinstance(data, str):
        if data[:1] in "{[":
            try:
                return _values(json.loads(data), found)
            except ValueError:
                pass
        found.append(data)
    elif data is not None and not isinstance(data, bool):
        found.append(str(data))


def search_text(raw, path):
    """What a search looks through: a file's name and every value of its metadata, in one
    case-folded text."""
    found = [str(path or "")]
    if raw:
        try:
            _values(json.loads(raw), found)
        except ValueError:
            found.append(raw)
    return "\n".join(found).casefold()


def matches(raw, path, words):
    """SQLite function: whether a file's name or metadata has all these words (lower case, one per line).
    SQLite's LIKE compares only Latin letters without case, and sees other scripts as
    \\uXXXX codes, so a Ukrainian or Japanese prompt was never found."""
    text = search_text(raw, path)
    return all(word in text for word in words.split("\n"))


def search_rows(query):
    """The condition (and its parameters) for files that have every word of ``query``.

    It reads the text a refresh kept. A row added or changed since then has none that fits,
    and is read by ``matches``, which the connection must have as ``rf_matches``."""
    words = query.casefold().split()
    kept = " AND ".join("instr(t.text, ?) > 0" for _ in words)
    same = " AND ".join(f"t.{column} IS images.{column}" for column in _TEXT_OF)
    return (
        f"COALESCE((SELECT {kept} FROM image_text t WHERE t.image = images.rowid AND {same}), "
        "rf_matches(json, path, ?))",
        [*words, "\n".join(words)],
    )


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


# What a search reads: each row's text, kept beside the row it was made from. Reading the
# metadata JSON of every row instead takes several times as long. Additive, like the
# index above.
_TEXT_OF = ("identity", "size", "mtime_ns", "ctime_ns", "path")
_TEXT_TABLE = (
    "CREATE TABLE IF NOT EXISTS image_text(image INTEGER PRIMARY KEY, identity text, "
    "size integer, mtime_ns integer, ctime_ns integer, path text, text text NOT NULL)"
)


def _refresh_text(connection, *, batch=256):
    """Write the search text of each row that is new or has changed."""
    differs = " OR ".join(f"t.{column} IS NOT images.{column}" for column in _TEXT_OF)
    stale = [
        row[0]
        for row in connection.execute(
            "SELECT images.rowid FROM images LEFT JOIN image_text t ON t.image = images.rowid "
            f"WHERE t.image IS NULL OR {differs}"
        )
    ]
    for start in range(0, len(stale), batch):
        chunk = stale[start : start + batch]
        rows = connection.execute(
            f"SELECT rowid,{','.join(_TEXT_OF)},json FROM images "
            f"WHERE rowid IN ({','.join('?' * len(chunk))})",
            chunk,
        ).fetchall()
        connection.executemany(
            f"INSERT OR REPLACE INTO image_text(image,{','.join(_TEXT_OF)},text) "
            "VALUES(?,?,?,?,?,?,?)",
            [(*row[:6], search_text(row[6], row[5])) for row in rows],
        )
    connection.execute("DELETE FROM image_text WHERE image NOT IN (SELECT rowid FROM images)")


def _schema_ready(connection):
    return (
        connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        and connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='image_text'"
        ).fetchone()
        is not None
    )


def ensure_schema(connection):
    """Keep old rows; their missing signatures make the first refresh a cold scan."""
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    if version == SCHEMA_VERSION:
        if not _schema_ready(connection):
            with connection:
                connection.execute(_SIGNATURE_INDEX)
                connection.execute(_TEXT_TABLE)
                # An index made by an older version has these two in its place.
                connection.execute("DROP TABLE IF EXISTS image_search")
                connection.execute("DROP TABLE IF EXISTS image_search_state")
                # It also kept no size for a picture without settings: read those again.
                connection.execute("UPDATE images SET size=NULL WHERE json NOT LIKE '%width%'")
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
        connection.execute(_TEXT_TABLE)
        connection.execute(
            "CREATE TABLE IF NOT EXISTS library_snapshot(id integer PRIMARY KEY CHECK(id=1), "
            "revision integer NOT NULL, roots text NOT NULL)"
        )
        connection.execute("INSERT OR IGNORE INTO library_snapshot VALUES(1,0,'[]')")
        connection.execute(f"PRAGMA user_version={SCHEMA_VERSION}")


def _damaged(error) -> bool:
    """Whether SQLite says the file itself is broken (a power cut), not only busy."""
    code = getattr(error, "sqlite_errorcode", None)
    return code is not None and code & 0xFF in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB)


def _forget_damaged(path) -> bool:
    """Remove a broken index: it only repeats what the files in the folders say, and the
    next refresh reads them again. False while another connection still holds it."""
    try:
        for suffix in ("", "-wal", "-shm"):
            Path(f"{path}{suffix}").unlink(missing_ok=True)
    except OSError:
        return False
    print("The Gallery index was damaged. It is made again from your files.", flush=True)
    return True


def connect_index(path, *, create_parent=True):
    try:
        return _connect_index(path, create_parent=create_parent)
    except sqlite3.DatabaseError as error:
        if not _damaged(error) or not _forget_damaged(path):
            raise
    return _connect_index(path, create_parent=create_parent)


def _connect_index(path, *, create_parent=True):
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
    connection = sqlite3.connect(path, timeout=5, check_same_thread=False)
    try:
        # A refresh holds the writer lock for as long as it reads files. An index that is
        # in order needs no lock, so the page and a finished picture do not wait for it.
        if connection.execute("PRAGMA journal_mode").fetchone()[0] != "wal" or not _schema_ready(
            connection
        ):
            with _writer_lock(canonical_path_key(path)):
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
        broken = False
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
        except sqlite3.DatabaseError as error:
            broken = _damaged(error)  # Only some pages: seen when they are read.
            raise
        finally:
            connection.close()
            if broken:
                _forget_damaged(path)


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
    # Folders that were not there (an unplugged drive): their rows are untouched.
    unavailable: tuple[str, ...] = ()


def _signature(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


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

    Files are read before the transaction, which only writes: other connections can
    read the previous snapshot and add a finished picture throughout this scan.
    Metadata is parsed only for new/replaced files. Explicit decoder rejections
    skip one stable file and report it. Other failures/cancel roll back all
    upserts/removals. A root that is not there is left out and its rows stay; with
    no root there at all, or one that cannot be read, nothing changes.
    Initial-only callers return None once a snapshot exists, under the same lock.
    """
    started = time.monotonic()
    roots = {}
    for folder in folders:
        folder = Path(folder)
        roots.setdefault(canonical_path_key(folder), folder)
    unavailable = tuple(str(folder) for folder in roots.values() if not folder.is_dir())
    roots = {key: folder for key, folder in roots.items() if str(folder) not in unavailable}
    if not roots:
        raise OSError(f"Library folder is unavailable: {', '.join(unavailable)}")
    database = connection.execute("PRAGMA database_list").fetchone()[2]
    key = canonical_path_key(database) if database else id(connection)
    count = parsed = reused = 0
    skipped = 0
    warnings, rejected = [], []
    with _writer_lock(key):
        ensure_schema(connection)
        check_cancelled(cancelled)
        if (
            only_if_uninitialized
            and connection.execute("SELECT revision FROM library_snapshot WHERE id=1").fetchone()[0]
        ):
            return None
        isolation = connection.isolation_level
        connection.isolation_level = None  # No transaction until BEGIN below.
        try:
            for table in ("rf_seen", "rf_before", "rf_new"):
                connection.execute(f"DROP TABLE IF EXISTS temp.{table}")
            connection.execute("CREATE TEMP TABLE rf_seen(identity text PRIMARY KEY)")
            # A row added while this scan runs is newer than its listing: it stays.
            connection.execute(
                "CREATE TEMP TABLE rf_before AS SELECT rowid AS image, identity FROM images"
            )
            connection.execute(
                "CREATE TEMP TABLE rf_new(fullpath text, path text, json text, identity text, "
                "size integer, mtime_ns integer, ctime_ns integer)"
            )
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
                            rejected.append((identity,))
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
                        "INSERT INTO temp.rf_new VALUES(?,?,?,?,?,?,?)",
                        (str(path), relative, metadata, identity, *signature),
                    )
                    count += 1
                    if progress is not None and (count == 1 or count % 32 == 0):
                        progress(count, parsed, reused)
            check_cancelled(cancelled)
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "INSERT INTO images(fullpath,path,json,identity,size,mtime_ns,ctime_ns) "
                "SELECT fullpath,path,json,identity,size,mtime_ns,ctime_ns FROM temp.rf_new "
                "WHERE true ON CONFLICT(identity) DO UPDATE SET "
                "fullpath=excluded.fullpath,path=excluded.path,json=excluded.json,"
                "size=excluded.size,mtime_ns=excluded.mtime_ns,ctime_ns=excluded.ctime_ns"
            )
            rejected_rows = connection.executemany(
                "DELETE FROM images WHERE identity=?", rejected
            ).rowcount
            # Rows of folders outside this scan belong to another profile: they stay, unseen.
            inside, prefixes = folder_rows(roots.values())
            removed = (
                max(rejected_rows, 0)
                + connection.execute(
                    "DELETE FROM images WHERE identity IS NULL OR "
                    f"({inside} AND identity NOT IN (SELECT identity FROM rf_seen) "
                    "AND rowid IN (SELECT image FROM rf_before))",
                    prefixes,
                ).rowcount
            )
            connection.execute(
                "UPDATE library_snapshot SET revision=revision+1,roots=? WHERE id=1",
                (json.dumps(list(roots)),),
            )
            revision = connection.execute(
                "SELECT revision FROM library_snapshot WHERE id=1"
            ).fetchone()[0]
            _refresh_text(connection)
            # The caller's cancellation event and transaction commit are the final boundary.
            check_cancelled(cancelled)
            if publish is None:
                connection.commit()
            else:
                publish(connection.commit)
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.isolation_level = isolation
            for table in ("rf_seen", "rf_before", "rf_new"):
                connection.execute(f"DROP TABLE IF EXISTS temp.{table}")
    return ScanResult(
        count,
        parsed,
        reused,
        removed,
        revision,
        time.monotonic() - started,
        skipped,
        tuple(warnings),
        unavailable,
    )
