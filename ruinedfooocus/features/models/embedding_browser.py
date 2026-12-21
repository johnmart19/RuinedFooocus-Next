"""Discover textual inversions without loading weights or contacting model services."""

from collections import defaultdict
from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import re

from ruinedfooocus.features.models.model_identity import file_signature

# Match the pinned native weight formats. Explicit extensions also let the
# native loader open .pth/.ckpt files without its extension fallback.
EXTENSIONS = frozenset((".ckpt", ".pt", ".pt2", ".bin", ".pth", ".safetensors", ".pkl", ".sft"))
_WEIGHT = r":[+-]?(?:\d+(?:\.\d*)?|\.\d+)\)"


@dataclass(frozen=True)
class Embedding:
    name: str
    signature: tuple
    aliases: tuple[str, ...]

    @property
    def token(self):
        return "embedding:" + self.name


def is_prompt_embedding(path):
    """Whether a file can be used in a prompt. A workflow's fixed text input ("Marigold
    v2 depth conditioning") sits in the same folder, but holds a finished conditioning."""
    if Path(path).suffix.lower() != ".safetensors":
        return True
    from ruinedfooocus.features.models.model_identity import cached_safetensors_header

    try:
        return set(cached_safetensors_header(Path(path))) - {"__metadata__"} != {"conditioning"}
    except Exception:
        return True


def _safe_name(name):
    # Native SDTokenizer splits embedding names at whitespace; prompt syntax is
    # parsed before lookup. Never transform a filename into a different file.
    return not re.search(r"[\s<>\[\](){},:|\\\"'`]|__|---", name)


def _aliases(name):
    path = PurePosixPath(name)
    return {name, str(path.with_suffix("")), path.name, path.stem}


def scan_embeddings(directories):
    """Return unique native prompt names and a concise discovery status.

    Extensions are explicit so two formats with the same stem remain distinct.
    Alias roots and nested configured roots never produce duplicate entries.
    Identical prompt names pointing to different files are hidden: Comfy's
    recursive directory expansion does not promise which root wins.
    """
    if isinstance(directories, (str, Path)):
        directories = [directories]
    files, aliases = {}, defaultdict(set)
    roots, unsupported, unavailable = set(), set(), 0
    for directory in directories:
        try:
            root = Path(directory).resolve()
            root_key = os.path.normcase(str(root))
            if root_key in roots or not root.is_dir():
                continue
        except OSError:
            unavailable += 1
            continue
        roots.add(root_key)
        try:
            for path in sorted(root.rglob("*")):
                if path.suffix.lower() not in EXTENSIONS or not path.is_file():
                    continue
                try:
                    signature = tuple(file_signature(path))
                except OSError:
                    unavailable += 1
                    continue
                identity = os.path.normcase(signature[0])
                name = path.relative_to(root).as_posix()
                # Include unsafe names in alias collision checks even though
                # they cannot be inserted as native prompt references.
                for alias in _aliases(name):
                    aliases[os.path.normcase(alias)].add(identity)
                if not _safe_name(name):
                    unsupported.add(identity)
                    continue
                files.setdefault(identity, (name, signature))
        except OSError:
            unavailable += 1
    records = []
    ambiguous = 0
    for identity, (name, signature) in files.items():
        if aliases[os.path.normcase(name)] != {identity}:
            ambiguous += 1
            continue
        unique_aliases = tuple(
            sorted(
                alias for alias in _aliases(name) if aliases[os.path.normcase(alias)] == {identity}
            )
        )
        records.append(Embedding(name, signature, unique_aliases))
    records.sort(key=lambda entry: (entry.name.casefold(), entry.name))
    status = f"{len(records)} embedding{'s' if len(records) != 1 else ''} available."
    if unsupported:
        subject = "filename contains" if len(unsupported) == 1 else "filenames contain"
        status += (
            f" {len(unsupported)} {subject} whitespace or prompt syntax and cannot be inserted."
        )
    if ambiguous:
        subject = "prompt name is" if ambiguous == 1 else "prompt names are"
        status += f" {ambiguous} conflicting {subject} hidden."
    if unavailable:
        subject = "file or folder" if unavailable == 1 else "files or folders"
        status += f" {unavailable} {subject} could not be read."
    return records, status
