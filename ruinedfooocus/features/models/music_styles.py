"""Which music styles a model knows, found out from what its makers publish.

Nothing is kept per model here. The genres come from MusicBrainz's public list (CC0). What a
model learned comes from its own pages: the file's Hugging Face repository, the model it was
made from, and the GitHub projects they link. A word list with counts, a list of styles or a
set of example prompts all tell how often each genre occurs.
"""

from collections import Counter
import functools
import json
from pathlib import Path
import re
import threading
import time
from urllib.parse import quote

GENRES_URL = "https://musicbrainz.org/ws/2/genre/all?fmt=txt"
KEEP_SECONDS = 30 * 24 * 3600
RETRY_SECONDS = 24 * 3600  # After a page was out of reach or published nothing.
# File names under which makers publish what a model learned, the most telling first.
_TELLING = (r"genre", r"dictionar|vocabular", r"style", r"tags?\b", r"example", r"caption|prompt")
_READABLE = re.compile(r"\.(txt|json|jsonl|md|csv)$", re.I)
_LARGEST, _MOST_FILES, _MOST_BYTES = 12_000_000, 24, 24_000_000
_LINK = re.compile(r"github\.com/([\w-]+/[\w-]+(?:\.(?!git\b)[\w-]+)*)")
# Tools a card mentions, not the model's own project.
_NOT_THE_MODEL = re.compile(r"^(comfy-org|comfyanonymous|huggingface|ggml-org|pytorch)/", re.I)
# Fewer different genres than this are words that happen to be in a file.
FEWEST = 20
# From so many entries on it is a list of what was learned, not a set of examples.
WORD_LIST = 5000
_LOCK = threading.Lock()
_RUNNING: set[str] = set()


def plain(text):
    """Words only: "Lo-Fi", "lo fi" and "Drum & Bass", "drum and bass" are the same."""
    text = str(text).lower().replace("&", " and ").replace("’", "'")
    return " ".join(re.findall(r"[^\W_]+(?:'[^\W_]+)?", text))


def found_genres(text, genres):
    """The genres a text names; "brazilian phonk" is also phonk."""
    words = plain(text).split()
    return {
        name
        for start in range(len(words))
        for size in range(1, 5)
        if start + size <= len(words) and (name := " ".join(words[start : start + size])) in genres
    }


def _counted(value):
    """(text, how often) of a list row such as {"tag": "phonk", "tracks": 5}, or None."""
    texts = [one for one in value.values() if isinstance(one, str)]
    numbers = [one for one in value.values() if type(one) is int and one >= 0]
    return (texts[0], max(numbers)) if texts and numbers and len(texts[0]) < 60 else None


def entries(name, text):
    """[(text, count)] of a published file: its rows, lines or examples."""
    if name.lower().endswith(".json"):
        try:
            document = json.loads(text)
        except ValueError:
            return []
        lists = [document] if isinstance(document, list) else []
        if isinstance(document, dict):
            lists = [one for one in document.values() if isinstance(one, list)]
        rows = []
        for row in (row for one in lists for row in one):
            if isinstance(row, dict):
                about = {key: one for key, one in row.items() if "lyric" not in key.lower()}
                rows.append(_counted(row) or (json.dumps(about, ensure_ascii=False), 1))
            elif isinstance(row, str):
                rows.append((row, 1))
        return rows
    return [(line, 1) for line in text.splitlines() if line.strip()]


def counts(files, genres):
    """({genre: how often}, number of entries) over [(file name, text)]."""
    found, total = Counter(), 0
    for name, text in files:
        for entry, number in entries(name, text):
            total += number
            for genre in found_genres(entry, genres):
                found[genre] += number
    return dict(found), total


def enough(total):
    """From how many entries on a style counts as known: 3 of 200 examples, 100 of a list
    of 100,000."""
    return min(100, max(3, round(total * 0.0008)))


def level(styles, genre):
    number = (styles.get("counts") or {}).get(genre, 0)
    return "known" if number >= enough(styles.get("total") or 0) else "little" if number else "none"


def _rank(path):
    for place, words in enumerate(_TELLING):
        if re.search(words, path, re.I):
            return place
    return None


def choose_files(listed):
    """The files worth reading of [(path, size)], the most telling first."""
    found = [
        (rank, -size, path, size)
        for path, size in listed
        if _READABLE.search(path)
        and 200 < size <= _LARGEST
        # A tokenizer's vocab.json is every word there is.
        and not re.search(r"(^|/)(vocab|tokenizer\w*|merges|special_tokens\w*)\.(json|txt)$", path)
        and not re.search(r"(^|/)(docs/i18n|tests?|\.github|node_modules)/", path)
        and (rank := _rank(path)) is not None
    ]
    chosen, read = [], 0
    for *_, path, size in sorted(found):
        if len(chosen) < _MOST_FILES and read + size <= _MOST_BYTES:
            chosen.append(path)
            read += size
    return chosen


class Pages:
    """What is read from the network; replaced in tests."""

    def _get(self, url, tries=2):
        import urllib.error
        import urllib.request

        from version import version

        # MusicBrainz turns away programs that do not say which version they are.
        request = urllib.request.Request(url, headers={"User-Agent": f"RuinedFooocus/{version}"})
        for number in range(tries):
            try:
                with urllib.request.urlopen(request, timeout=25) as reply:  # noqa: S310 - https only
                    return reply.read(_LARGEST + 1).decode("utf-8", "replace")
            except urllib.error.HTTPError as error:
                if error.code not in (429, 502, 503, 504) or number == tries - 1:
                    raise
                time.sleep(2 * (number + 1))  # Busy: it asks for one request a second.
        return ""

    def genres(self):
        return self._get(GENRES_URL)

    def model(self, repository):
        """(files, card, the models it was made from) of a Hugging Face repository."""
        name = quote(repository)
        info = json.loads(self._get(f"https://huggingface.co/api/models/{name}?blobs=true"))
        base = (info.get("cardData") or {}).get("base_model") or []
        files = [(one["rfilename"], one.get("size") or 0) for one in info.get("siblings") or []]
        card = ""
        if any(path == "README.md" for path, _ in files):
            card = self._get(f"https://huggingface.co/{name}/raw/main/README.md")
        return files, card, [base] if isinstance(base, str) else list(base)

    def model_file(self, repository, path):
        return self._get(f"https://huggingface.co/{quote(repository)}/resolve/main/{quote(path)}")

    def project(self, repository):
        tree = json.loads(
            self._get(
                f"https://api.github.com/repos/{quote(repository)}/git/trees/HEAD?recursive=1"
            )
        )
        return [
            (one["path"], one.get("size") or 0)
            for one in tree.get("tree") or []
            if one.get("type") == "blob"
        ]

    def project_file(self, repository, path):
        return self._get(
            f"https://raw.githubusercontent.com/{quote(repository)}/HEAD/{quote(path)}"
        )


def look_up(repository, genres, pages):
    """What the makers of a model publish on its styles: the source that names the most
    genres, as {"counts", "total", "source"}."""
    best = {"counts": {}, "total": 0, "source": None}

    def read(files, get, address):
        nonlocal best
        texts = []
        for path in choose_files(files):
            try:
                texts.append((path, get(path)))
            except (OSError, ValueError):
                continue
        # Each file by itself, and a folder's files together (one per family of styles).
        groups = [[one] for one in texts]
        folders = {str(Path(path).parent) for path, _ in texts}
        groups += [[one for one in texts if str(Path(one[0]).parent) == f] for f in folders]
        for group in groups:
            found, total = counts(group, genres)
            if len(found) >= FEWEST and len(found) > len(best["counts"]):
                best = {"counts": found, "total": total, "source": address}

    waiting, seen, projects = [(repository, 0)], set(), []
    while waiting:
        name, depth = waiting.pop(0)
        if name in seen or len(seen) > 5:
            continue
        seen.add(name)
        try:
            files, card, made_from = pages.model(name)
        except (OSError, ValueError):
            continue
        read(
            files,
            lambda path, name=name: pages.model_file(name, path),
            f"https://huggingface.co/{name}",
        )
        for link in _LINK.findall(card):
            if link not in projects and not _NOT_THE_MODEL.match(link):
                projects.append(link)
        if best["counts"] and depth == 0 and len(best["counts"]) > 100:
            return best  # Its own word list says it all; its base model knew less.
        if depth < 2:
            waiting += [(one, depth + 1) for one in made_from]
    for project in projects[:3]:
        try:
            files = pages.project(project)
        except (OSError, ValueError):
            continue
        read(
            files,
            lambda path, project=project: pages.project_file(project, path),
            f"https://github.com/{project}",
        )
    return best


def _folder():
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.cache_contract import configured_cache_root

    return configured_cache_root(shared.path_manager) / "music-styles"


def _kept(path, seconds=KEEP_SECONDS):
    try:
        if time.time() - path.stat().st_mtime < seconds:
            return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    return None


def _keep(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    part.replace(path)


def all_genres(folder, pages=None):
    """{genre in plain words}: MusicBrainz's list as it is now, or the copy RF brings."""
    path = folder / "genres.json"
    kept = _kept(path)
    if kept is None and pages is not None:
        try:
            kept = [plain(line) for line in pages.genres().splitlines() if line.strip()]
            _keep(path, kept)
        except (OSError, ValueError):  # Often busy; asked again with the next model.
            kept = None
    if not kept:
        kept = _kept(path, float("inf"))
    return frozenset(kept or _spelling()) - {""}


@functools.lru_cache(maxsize=1)
def _spelling():
    """{plain words: the name as it is written} of the list RF brings: "r and b" is "r&b"."""
    shipped = Path(__file__).parents[2] / "resources" / "music_genres.txt"
    lines = shipped.read_text(encoding="utf-8").splitlines()
    return {plain(line): line.strip() for line in lines if line.strip()}


def _place(folder, repository):
    return folder / f"{re.sub(r'[^A-Za-z0-9._-]', '_', repository)}.json"


def known_styles(repository, *, offline=False, folder=None, pages=None, start=threading.Thread):
    """The kept result for a repository, or None while it is looked up in the background."""
    folder = folder or _folder()
    path = _place(folder, repository)
    kept = _kept(path)
    fresh = kept is not None and (kept.get("counts") or _kept(path, RETRY_SECONDS) is not None)
    if fresh or offline:
        return kept if kept is not None else _kept(path, float("inf"))
    with _LOCK:
        if repository in _RUNNING:
            return kept
        _RUNNING.add(repository)

    def run():
        try:
            source = pages or Pages()
            found = look_up(repository, all_genres(folder, source), source)
            # Out of reach today: what was found earlier stays.
            _keep(path, found if found["counts"] else _kept(path, float("inf")) or found)
        except Exception as error:  # Only a help: the page works without it.
            print(f"[Music] The styles of a model could not be looked up: {error}", flush=True)
        finally:
            with _LOCK:
                _RUNNING.discard(repository)

    start(target=run, name="rf-music-styles", daemon=True).start()
    return kept


def repository_of(checkpoint):
    """The Hugging Face repository a music model's file comes from, or None."""
    from ruinedfooocus.backends.comfy import template_classes
    from ruinedfooocus.features.generation import comfy_templates
    from ruinedfooocus.features.models import comfy_template_catalogue

    name = Path(str(checkpoint)).name
    template = template_classes.template_for_file(name) or comfy_templates.template_for(checkpoint)
    for item in comfy_template_catalogue.required_files(template) or [] if template else []:
        if item["name"] == (template_classes.load().get(template) or {}).get("file"):
            return item.get("repository")
    return None


def _helps(theirs, own, style):
    """Whether another model knows a style, or at least the wider one in it, better:
    "phonk" for "brazilian phonk"."""
    wider = [one for one in found_genres(style, frozenset(theirs["counts"])) if one != style]
    return level(theirs, style) == "known" or any(
        level(theirs, one) == "known" and level(own, one) != "known" for one in wider
    )


def singers():
    """[(template, title, model file, repository)] of every workflow that writes songs."""
    from ruinedfooocus.backends.comfy import template_classes
    from ruinedfooocus.features.generation import comfy_templates
    from ruinedfooocus.features.models import model_tasks

    found = []
    for entry in model_tasks._templates("audio"):
        template = entry["template"]
        file = (template_classes.load().get(template) or {}).get("file")
        if "Text to Music" not in (entry.get("tags") or []) or not file:
            continue
        if not comfy_templates.runs_here(template):
            continue
        repository = next(
            (one.get("repository") for one in entry["files"] if one["name"] == file), None
        )
        if repository:
            found.append((template, entry["name"], file, repository))
    return found


def advice(checkpoint, text, *, offline=False):
    """What the Music page shows for a model and a description: the styles it knows, those of
    the description it does not, and the models that know them."""
    folder = _folder()
    repository = repository_of(checkpoint)
    styles = known_styles(repository, offline=offline) if repository else None
    if not styles or not styles.get("counts"):
        waits = bool(repository) and styles is None and not offline
        return {"state": "loading" if waits else "none", "known": [], "asked": [], "better": []}
    ranked = sorted(styles["counts"].items(), key=lambda one: -one[1])
    known = [name for name, _ in ranked if level(styles, name) == "known"]
    asked = found_genres(text, all_genres(folder))
    # "brazilian phonk" says more than the "phonk" in it.
    asked = {one for one in asked if not any(one != other and one in other for other in asked)}
    # Example prompts show what a model knows, not what it does not.
    counted = (styles.get("total") or 0) >= WORD_LIST
    weak = sorted(one for one in asked if counted and level(styles, one) != "known")
    better = []
    for template, title, file, other in singers():
        if other == repository or not weak:
            continue
        theirs = known_styles(other, offline=offline)
        if theirs and all(_helps(theirs, styles, one) for one in weak):
            better.append({"template": template, "title": title, "model": file})
    return {
        "state": "ready",
        "source": styles["source"],
        "known": [_spelling().get(one, one) for one in known[:150]],
        "asked": [
            {"name": _spelling().get(one, one), "level": level(styles, one)}
            for one in sorted(asked)
            if counted
        ],
        "better": better[:3],
    }
