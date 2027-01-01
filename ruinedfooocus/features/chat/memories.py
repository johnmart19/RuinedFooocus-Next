"""Chat memory: markdown notes an assistant keeps across chats, the way an agent keeps
its own memory files.

Each assistant has a folder in the settings profile: one ``<id>.md`` note per fact
or topic (front matter: name, description, category, source, created; optional
markdown details below) and ``MEMORY.md``, an index rebuilt from the notes, so a
note added or edited by hand (or in Chat's memory window) is picked up too.

What a turn carries (local models have small contexts):
- "user" and "preference" notes: their one-line text, every turn;
- "project" and "reference" notes: only their titles while the budget allows, read
  or searched with the memory tool when the conversation turns to them;
- the passages of any note that fit the message (``recall``), beside the message itself;
- the rest of a note's details: only when the model reads it.

Notes of other programs work as they are (Claude Code's memory files, a CLAUDE.md, any
markdown): see ``_parse``.
The budget follows the loaded context: a sixteenth of it (as Unsloth Studio's
memory does), at most MAX_PROMPT_CHARS.
"""

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shutil
import threading
from urllib.parse import quote
import uuid

from ruinedfooocus.core.config_io import save_bytes

MAX_NOTES = 300
MAX_TEXT = 200
# A note may be long (a pasted spec): it is never cut. A note longer than one read
# is given as its digest (made once by the model, map-reduce, kept beside it), its
# section headings and the passages most relevant to the question.
MAX_DETAILS = 100_000
# About 400 tokens: the most a turn spends on memory, on large contexts.
MAX_PROMPT_CHARS = 1600
INDEX = "MEMORY.md"
# The first line of RF's own index. Another program's MEMORY.md is moved aside, not replaced.
INDEX_HEAD = "# Memory"
OTHER_INDEX = "MEMORY-original.md"
# Loaded every turn: who the user is and how they want answers.
ALWAYS = ("user", "preference")
# Loaded when the conversation needs them: ongoing work and things to look up.
ON_DEMAND = ("project", "reference")
CATEGORIES = ALWAYS + ON_DEMAND
# What other programs call them (Claude Code: "feedback" is how the user wants the work done).
_OTHER_NAMES = {"feedback": "preference", "preferences": "preference", "projects": "project"}
_LOCK = threading.RLock()
_ID = re.compile(r"^[a-z0-9][a-z0-9-]{2,40}$")


def _scope_name(scope) -> str:
    """The folder of an assistant's notes; General chat ("__normal__" on the page,
    nothing over the API) is "general"."""
    name = re.sub(r"[^a-z0-9-]+", "-", str(scope or "general").lower()).strip("-")
    return "general" if name in ("", "normal") else name[:40]


def folder(scope=None) -> Path:
    import ruinedfooocus.app.state as shared

    return Path(shared.settings.settings_path).parent / "chat-memory" / _scope_name(scope)


def _category(value) -> str:
    value = str(value or "").strip().lower()
    return value if value in CATEGORIES else "user"


_OWN_KEYS = ("name", "description", "category", "source", "created")


def _unquoted(value) -> str:
    value = value.strip()
    if len(value) > 1 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    return value


def _front_matter(text) -> tuple[dict, list[str], str]:
    """(the values RF reads, the other lines as they stand, the body). Claude Code keeps the
    kind of note in ``metadata:`` / ``type:``; a description may be quoted or folded."""
    if not text.startswith("---\n"):
        return {}, [], text
    head, end, body = text[4:].partition("\n---")
    if not end:
        return {}, [], text
    meta, other, parent = {}, [], ""
    for line in head.splitlines():
        key, sep, value = line.partition(":")
        if line[:1] in (" ", "\t", "-", "#") or not sep:  # Belongs to the key above.
            if parent == "metadata" and key.strip() in ("type", "category") and sep:
                meta["type"] = _unquoted(value)
            if parent in _OWN_KEYS:
                meta[parent] = f"{meta[parent]} {line.strip()}".strip()
            else:
                other.append(line)
            continue
        parent = key.strip().lower()
        value = _unquoted(value)
        if parent in _OWN_KEYS:
            meta[parent] = "" if value in (">", "|", ">-", "|-") else value
        else:
            if parent == "type":
                meta["type"] = value
            other.append(line)
    return meta, other, body.partition("\n")[2].lstrip("\n")


def _parse(path: Path) -> dict | None:
    try:
        text = path.read_text(encoding="utf-8-sig")  # Some editors put a mark in front.
    except (OSError, ValueError):  # Not UTF-8: one such file must not hide the others.
        return None
    if "\0" in text:  # Zeros where a power cut lost the text.
        return None
    meta, other, body = _front_matter(text)
    body = body.strip()
    first = body.splitlines()[0].lstrip("# ") if body else ""
    description = _clean(meta.get("description") or first)
    if not description:
        return None
    try:
        modified = path.stat().st_mtime
    except OSError:
        modified = 0
    kind = str(meta.get("category") or meta.get("type") or "").strip().lower()
    kind = _OTHER_NAMES.get(kind, kind)
    if kind not in CATEGORIES:
        # A page of text that names no category is something to look up, not a fact about the
        # user to carry in every turn.
        kind = "reference" if len(body.splitlines()) > 1 or len(body) > MAX_TEXT else "user"
    return {
        "id": path.stem,
        "text": description,
        "details": body,
        "category": kind,
        "source": meta.get("source") or "user",
        "created": meta.get("created", ""),
        "modified": modified,
        "path": str(path),
        "name": meta.get("name", ""),
        "other": other,
    }


def _file_id(stem, taken) -> str:
    """The id of a note whose file another program or a person named ("My Cat.md")."""
    import hashlib

    mark = hashlib.sha256(stem.encode("utf-8")).hexdigest()[:4]
    name = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")[:36].strip("-")
    if len(name) < 3:
        name = f"note-{mark}"
    return f"{name}-{mark}" if name in taken else name


def load(scope=None) -> list[dict]:
    """The notes, oldest first."""
    base = folder(scope)
    if not base.is_dir():
        return []
    files = [
        path
        for path in base.glob("*.md")
        if path.name not in (INDEX, OTHER_INDEX) and not path.name.startswith(".")
    ]
    # Names that are ids already come first, so that no other file takes theirs.
    files.sort(key=lambda path: (not _ID.match(path.stem), path.name))
    rows = {}
    for path in files:
        row = _parse(path)
        if row:
            if not _ID.match(path.stem):
                row["id"] = _file_id(path.stem, rows)
            rows[row["id"]] = row

    def age(row):
        made = datetime.fromtimestamp(row["modified"], timezone.utc).isoformat(timespec="seconds")
        return row["created"] or made, row["id"]

    return sorted(rows.values(), key=age)[-MAX_NOTES:]


def _write(base: Path, row: dict):
    base.mkdir(parents=True, exist_ok=True)
    path = Path(row.get("path") or base / f"{row['id']}.md")
    kept = "".join(f"{line}\n" for line in row.get("other") or ())
    text = (
        "---\n"
        f"name: {row.get('name') or row['id']}\n"
        f"description: {row['text']}\n"
        f"category: {_category(row.get('category'))}\n"
        f"source: {row.get('source', 'user')}\n"
        f"created: {row.get('created', '')}\n"
        f"{kept}---\n" + (row.get("details") or "").strip() + "\n"
    )
    save_bytes(path, text.encode("utf-8"))


def _index(scope):
    """MEMORY.md: the notes by category, one line each, for people reading the folder."""
    base = folder(scope)
    rows = load(scope)
    lines = [INDEX_HEAD, ""]
    for category in CATEGORIES:
        chosen = [row for row in rows if row["category"] == category]
        if chosen:
            lines += [f"## {category.title()}", ""]
            lines += [
                f"- [{row['id']}]({quote(Path(row['path']).name)}) - {row['text']}"
                for row in chosen
            ]
            lines.append("")
    base.mkdir(parents=True, exist_ok=True)
    known = {row["id"] for row in rows}
    for path in base.glob(".*.digest.md"):
        # A digest repeats what its note says: it goes when the note is forgotten.
        if path.name[1:].removesuffix(".digest.md") not in known:
            path.unlink(missing_ok=True)
    _keep_other_index(base)
    save_bytes(base / INDEX, ("\n".join(lines) + "\n").encode("utf-8"))


def _keep_other_index(base):
    """A MEMORY.md that came with the notes of another program stays, under another name."""
    index, kept = base / INDEX, base / OTHER_INDEX
    try:
        first = index.read_text(encoding="utf-8-sig", errors="replace").partition("\n")[0]
    except OSError:
        return
    if first.strip() != INDEX_HEAD and not kept.exists():
        index.rename(kept)


def _clean(text) -> str:
    return " ".join(str(text or "").split())[:MAX_TEXT].strip()


def _new_id(text) -> str:
    words = re.findall(r"[a-z0-9]+", text.lower())[:5]
    return ("-".join(words)[:32].strip("-") or "note") + "-" + uuid.uuid4().hex[:4]


# What a message asks of memory, in the app's languages. "Don't forget" means remember,
# so those come first. A trigger counts only where a request starts (a sentence, a
# clause, after "please" or "and"): "I can't remember the name" asks for nothing.
_KEEP = (
    r"(?:don'?t|do not|never) forget|remember(?!\s+(?:when|how|the time)\b)|memori[sz]e|keep in mind|"
    r"не забудь(?:те)?|не забывай(?:те)?|не забувай(?:те)?|запомни(?:те)?|помни(?:те)?|"
    r"запам.?ятай(?:те)?|пам.?ятай(?:те)?|vergiss nicht|merke? dir|erinnere dich|"
    r"no (?:te )?olvides|recuerda|n.oublie pas|souviens-toi|retiens|non dimenticare|ricorda(?:ti)?|"
    r"nie zapom(?:nij|inaj)|zapamiętaj|não (?:se )?esqueça|lembre(?:-se)?|vergeet niet|onthoud|"
    r"glöm inte|kom ihåg|unutma|hatırla"
)
_DROP = (
    r"forget|(?:delete|remove|erase)(?=[^.!?]*\b(?:note|memory|memories)\b)|забудь(?:те)?|vergiss|"
    r"olvida|oublie|dimentica|zapomnij|esqueça|vergeet|glöm|unut"
)
_LEAD = (
    r"(?:^|[.!?;:,\n]\s*|\b(?:and|also|then|please|can you|could you|will you|и|а|та|і|также|також|"
    r"пожалуйста|будь ласка|und|bitte|y|por favor|et|e|i|proszę|en|och|ve|lütfen)\s+)"
)
# Japanese, Korean and Chinese put the verb anywhere.
_KEEP_CJK = r"忘れないで|覚えて|잊지\s?마|기억해|(?:别|別|不要)忘|记住|記住"
_DROP_CJK = r"忘れて|잊어|忘记|忘記"
_REQUESTS = (
    ("remember", re.compile(rf"{_LEAD}(?:{_KEEP})\b(?P<rest>.*)|(?:{_KEEP_CJK})", re.I | re.S)),
    ("forget", re.compile(rf"{_LEAD}(?:{_DROP})\b(?P<rest>.*)|(?:{_DROP_CJK})", re.I | re.S)),
)
# "Forget it" and "remember?" name nothing to change.
_NOTHING = re.compile(r"\W*(?:(?:about )?(?:it|that))?\W*", re.I)


def change_request(message) -> tuple[str, str] | None:
    """("remember" or "forget", what) when a message asks to change memory, else None."""
    parts = _request_parts(message)
    return parts and parts[:2]


def beyond_request(message) -> str:
    """What a message that asks to change memory says besides: "Remember that I have two
    dogs, and what is 2+2?" leaves the question. "" for the request alone."""
    parts = _request_parts(message)
    rest = parts[2] if parts else ""
    return rest if "?" in rest or len(re.findall(r"\w+", rest)) > 3 else ""  # Not "Hi, please".


_AND_ASKS = re.compile(
    r"(.+?)[,;]?\s+(?:and|but|und|y|et|e|i|en|och|ve|и|а|та|і)\s+([^,;]*\?)$", re.I | re.S
)


def _request_parts(message) -> tuple[str, str, str] | None:
    text = str(message or "").strip()
    for kind, pattern in _REQUESTS:
        found = pattern.search(text)
        if found is None:
            continue
        rest = found.group("rest")
        if rest is None:
            return kind, text, ""
        if _NOTHING.fullmatch(rest):
            return None
        rest, *after = re.split(r"(?<=[.!?])\s+|\n", rest.strip(" :,-\t"), maxsplit=1)
        if asks := _AND_ASKS.fullmatch(rest):
            rest = asks[1]
            after.insert(0, asks[2])
        before = text[: found.start()].strip()
        return kind, rest, "\n".join(part.strip() for part in (before, *after) if part.strip())
    return None


_LABELS = (
    (re.compile(r"^(preference|prefers?|likes?|wants?)\b[:\s]*", re.I), "preference"),
    (re.compile(r"^(project|building|builds|working on|works on)\b[:\s]*", re.I), "project"),
)


def split_facts(text, category="user") -> list[tuple[str, str]]:
    """A note that bundles facts ("Name: Ivan. Preference: short answers. Building
    X." or the same without full stops) as one note per fact, each in the category
    its label names; a single labelled fact gets its label's category too."""
    text = _clean(text)
    # A label starts a new fact even without a full stop before it.
    text = re.sub(
        r"(?<![.!?;])\s+(?=(?:name|preference|prefers|project|building|likes)\s*:)",
        ". ",
        text,
        flags=re.I,
    )
    sentences = [s.strip() for s in re.split(r"(?<=[.!?;])\s+", text) if s.strip()]
    if len(sentences) < 2 or any(len(s.split()) < 2 for s in sentences):
        sentences = [text]
    facts = []
    for sentence in sentences:
        chosen = category
        for pattern, name in _LABELS:
            if pattern.match(sentence):
                chosen = name
                break
        facts.append((sentence, chosen))
    return facts


def _words(text) -> set[str]:
    return set(re.findall(r"\w+", str(text or "").lower()))


# Words that carry no fact: "Prefers cozy anime art" and "likes the cozy anime art" are
# one note. Never a negation or a number, so a changed fact is always saved: a doubled
# note is harmless, a lost one is not.
_FILLER = set(
    "a an the is are s user users their his her likes like prefers prefer loves love "
    "enjoys enjoy really said says".split()
)


def _same_fact(old, new) -> bool:
    a, b = _words(old), _words(new)
    return bool(a and b) and (a - _FILLER or a) == (b - _FILLER or b)


def add(text, source="user", scope=None, details="", category="user") -> dict | None:
    """Save one note; None when it is empty, only a category's name, or its line is
    already kept. A category written into the text ("user: Ivan", from gpt-oss)
    becomes the note's category."""
    text = _clean(text)
    # gpt-oss writes "user: Ivan", "user = Ivan", "user Ivan", "preference cozy art".
    label = re.match(r"^(user|preference|project|reference)\s*(?:[:=]\s*|\s+)(?=\S)", text, re.I)
    if label:
        category, text = label.group(1).lower(), text[label.end() :].strip()
    if not text or text.casefold().strip(".:") in CATEGORIES:
        return None
    with _LOCK:
        if any(_same_fact(row["text"], text) for row in load(scope)):
            return None
        row = {
            "id": _new_id(text),
            "text": text,
            "details": str(details or "")[:MAX_DETAILS],
            "category": _category(category),
            "source": source,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        _write(folder(scope), row)
        _index(scope)
        return row


def update(memory_id, text=None, scope=None, details=None, category=None) -> bool:
    with _LOCK:
        row = find(memory_id, scope)
        if row is None:
            return False
        if text is not None and _clean(text):
            row["text"] = _clean(text)
        if details is not None:
            details = str(details)[:MAX_DETAILS].strip()
            if details != row["details"]:
                _digest_path(row, scope).unlink(missing_ok=True)  # It has the old text.
            row["details"] = details
        if category is not None:
            row["category"] = _category(category)
        _write(folder(scope), row)
        _index(scope)
        return True


def delete(memory_id, scope=None) -> bool:
    with _LOCK:
        row = find(memory_id, scope)
        if row is None:
            return False
        Path(row["path"]).unlink(missing_ok=True)
        _index(scope)
        return True


def clear(scope=None):
    with _LOCK:
        for path in folder(scope).glob("*.md"):
            path.unlink(missing_ok=True)
        _index(scope)


def forget_assistant(identity):
    """Remove a deleted assistant's notes: a later one must not find them."""
    if not str(identity).startswith("user:"):
        return
    with _LOCK:
        shutil.rmtree(folder(identity), ignore_errors=True)


def find(memory_id, scope=None) -> dict | None:
    """A note by its id (a unique start of it is enough)."""
    memory_id = str(memory_id or "").strip().strip("[]").lower().removesuffix(".md")
    if len(memory_id) < 3:
        return None
    rows = load(scope)
    exact = [row for row in rows if row["id"] == memory_id]
    matches = exact or [row for row in rows if row["id"].startswith(memory_id)]
    return matches[0] if len(matches) == 1 else None


def _snippet(text, words, size=300) -> str:
    """The part of a long text around its first matching word."""
    if len(text) <= size:
        return text
    lowered = text.lower()
    hits = [lowered.find(word) for word in words if word in lowered]
    start = max(0, min(hits) - size // 3) if hits else 0
    return ("..." if start else "") + text[start : start + size].strip() + "..."


def search(query, scope=None, limit=5) -> list[dict]:
    """Notes whose text, details or category share the most words with the query."""
    words = set(re.findall(r"\w{3,}", str(query or "").lower()))
    scored = []
    for row in load(scope):
        haystack = f"{row['text']} {row['details']} {row['category']}".lower()
        score = sum(1 for word in words if word in haystack)
        if score:
            scored.append((score, row["created"], row))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [row for _, _, row in scored[:limit]]


MAX_IMPORT_BYTES = 512 * 1024


def import_files(files, scope=None) -> tuple[list[str], dict[str, str]]:
    """Save ``files`` ((name, text) pairs) as notes, each word for word: (the names saved,
    {name: why not}). A file whose name is taken gets a number, so nothing is replaced."""
    saved, refused = [], {}
    base = folder(scope)
    with _LOCK:
        room = MAX_NOTES - len(load(scope))
        for name, text in files:
            stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "-", Path(str(name)).stem).strip(" .")[:80]
            text = str(text or "").lstrip("\ufeff")
            data = text.encode("utf-8", "replace")
            if f"{stem}.md" == INDEX and len(files) > 1:
                refused[name] = "index"  # It only lists the other files.
                continue
            if stem.lower() == "memory":
                stem = "memory-index"
            if not text.strip() or "\0" in text:
                refused[name] = "empty"
            elif len(data) > MAX_IMPORT_BYTES:
                refused[name] = "large"
            elif room <= 0:
                refused[name] = "full"
            else:
                base.mkdir(parents=True, exist_ok=True)
                path, number = base / f"{stem or 'note'}.md", 2
                while path.exists() and path.read_bytes() != data:
                    path = base / f"{stem or 'note'}-{number}.md"
                    number += 1
                if path.exists():
                    refused[name] = "same"
                    continue
                save_bytes(path, data)
                if _parse(path) is None:
                    path.unlink(missing_ok=True)
                    refused[name] = "empty"
                    continue
                saved.append(name)
                room -= 1
        if saved:
            _index(scope)
    return saved, refused


def _stems(text) -> set[str]:
    """The words of a text by their beginnings: "recognises" finds "recognition". Of two
    letters only names count (RF, 3D)."""
    return {
        word.lower()[: 6 if len(word) < 12 else 8]
        for word in re.findall(r"[^\W_]+", str(text or ""))
        if (len(word) > 2 or (len(word) == 2 and word.isupper() and not word.isdigit()))
        and word.lower() not in _QUESTION_WORDS
    }


_QUESTION_WORDS = set(
    "the and for with from that this what which who whom whose when where why how does did has "
    "have had was were are can could should would will shall must may might not you your yours "
    "our out its his her hers him they them their there here about into onto than then some any "
    "all make made makes work works want need help use used using write create thing things like "
    "first next last second three four five six seven eight nine ten year years time times "
    "call called new good one two tell know please explain give show get got let say said und der die das "
    "den dem ein eine "
    "ist sind war wie was wer wann welche welcher welches auf mit für von что как кто где когда "
    "это мне мой моя какая какой какие почему для що як хто де коли це мені який яка".split()
)


def _passages(text, size=420) -> list[str]:
    """A note in short pieces, whole lines where possible: a list keeps its items."""
    pieces = []
    for line in str(text or "").splitlines():
        line = line.strip()
        while len(line) > size:
            cut = max(line.rfind(mark, size // 2, size) for mark in (". ", "; ", ": ", ", ", " "))
            cut = cut + 1 if cut > 0 else size
            pieces.append(line[:cut].strip())
            line = line[cut:].strip()
        if line:
            pieces.append(line)
    return pieces


def recall(message, scope=None, context=None, translated=False) -> str:
    """The passages of the notes that fit ``message``, or "". Handed over with it, since small
    models seldom look: of 24 answers that stood in the notes, LFM3 1.7B gave 9."""
    asked = _stems(message)
    if not asked or len(str(message)) > 4000:
        return ""
    found, spread = [], {}
    for row in load(scope):
        about = _stems(f"{row['text']} {row['id']}")
        for order, piece in enumerate(_passages(row["details"]) or [""]):
            words = _stems(piece)
            found.append((row, order, piece, words, about))
            for word in asked & (words | about):
                spread[word] = spread.get(word, 0) + 1
    if not spread:
        return ""
    # A rare word says more than one that half the notes have; one that no note has counts
    # against them all.
    worth = {word: math.log(1 + len(found) / spread.get(word, 0.5)) for word in asked}
    total = sum(worth.values())

    def score(item):
        _, _, _, words, about = item
        return sum(
            value if word in words else value * 0.6 if word in about else 0
            for word, value in worth.items()
        )

    ranked = sorted(((score(item), -item[1], item) for item in found), key=lambda x: -x[0])
    best = ranked[0][0]
    # Measured with 23 notes: questions they answer got 0.49 to 1, others mostly below 0.4.
    # A translated question seldom has the words of the note.
    if best < total * (0.35 if translated else 0.45):
        return ""
    room = max(600, min(MAX_PROMPT_CHARS, int(context or 8192) * 7 // 32))
    chosen = {}
    for value, _, (row, order, piece, _, _) in ranked:
        if value < best * 0.6 or room <= 0:
            break
        if not piece and row["category"] in ALWAYS:
            continue  # Its one line is in every turn anyway.
        cost = len(piece) + (0 if row["id"] in chosen else len(row["text"]) + 12)
        if cost > room:
            continue
        room -= cost
        chosen.setdefault(row["id"], (row, []))[1].append((order, piece))
    if not chosen:
        return ""
    print(f"[Chat] Memory: passages of {len(chosen)} notes fit the message")
    return "\n".join(
        f"- {row['text']}:\n" + "\n".join(f"  {piece}" for _, piece in sorted(pieces) if piece)
        for row, pieces in chosen.values()
    )


def needs_translation(message, scope=None) -> bool:
    """Whether a message that fits no note may only be in another language than they are:
    English notes, and a question in Russian or German."""
    from ruinedfooocus.features.chat.voice import _latin_language

    message = str(message or "").strip()
    words = re.findall(r"[^\W\d_]+", message)
    if (len(words) < 2 and message.isascii()) or not 4 < len(message) <= 600:
        return False
    notes = "".join(row["details"][:2000] for row in load(scope))
    if not notes or sum(letter > "\x7f" for letter in notes) > len(notes) * 0.1:
        return False
    foreign = sum(letter > "\u024f" for letter in message) > len(message) * 0.3
    return foreign or _latin_language(words, "en") != "en"


def _matches(query, scope=None) -> list[dict]:
    """The notes that hold most of the words, best first and only the best: several
    when they match equally well."""
    words = {w for w in re.findall(r"\w{3,}", str(query or "").lower()) if w not in _STOP}
    scored = [(len(words & _words(row["text"])) / len(words), row) for row in load(scope) if words]
    best = max((score for score, _ in scored), default=0)
    return [row for score, row in scored if score == best] if best >= 0.6 else []


def _forget(found, scope=None) -> str:
    """Forget what a request matched; the line for the reply. Different notes that match
    equally well are kept and named: a deleted note does not come back."""
    if not found:
        return "\n\n*Nothing like that is remembered now (already forgotten or never saved).*"
    if any(not _same_fact(found[0]["text"], row["text"]) for row in found[1:]):
        names = "; ".join(row["text"] for row in found[:5])
        return f"\n\n*Several notes match, none forgotten: {names}. Say which one.*"
    gone = [row for row in found if delete(row["id"], scope)]
    # As when it was remembered: the person reads their own words.
    said = re.compile(r'The user said: "(.*)"', re.S)
    return "".join("\n\n*Forgot: " + said.sub(r"\1", row["text"]) + "*" for row in gone)


def change_from_request(request, scope=None) -> str:
    """Make the change a message asks for without the model: it has no memory tool (too
    small for tools), or its call named no note. The lines for the reply, or ""."""
    kind, what = change_request(request) or (None, "")
    if kind == "forget":
        print("[Chat] Memory: forget by the message's own words")
        return _forget(_matches(what, scope), scope)
    lines = []
    if kind == "remember":
        what = re.sub(r"^(?:that|что|що|dass|que|che|że|dat|att)\b[\s,]*", "", what, flags=re.I)
        # One note per fact, in the user's words: forgetting one keeps the other.
        for fact in re.split(
            r",?\s+(?:and|и|і|та)\s+(?=(?:I|my|я|мне|меня|мой|мені|мене|мій)\b)", what
        ):
            row = add(f'The user said: "{fact.strip().rstrip(".")}"', "chat", scope)
            if row:
                print("[Chat] Memory: saved from the message")
                # The person reads their own words; the note keeps who said them.
                lines.append(f"\n\n*Remembered: {fact.strip().rstrip('.')}*")
    return "".join(lines)


def budget(context=None) -> int:
    """Characters of memory a turn may carry: a sixteenth of the context's tokens
    (about 900 characters at 4K, the full MAX_PROMPT_CHARS from 8K)."""
    context = int(context or 8192)
    return max(300, min(MAX_PROMPT_CHARS, context * 7 // 32))


def over_budget(scope=None, context=None) -> bool:
    """Whether the always-loaded notes no longer fit their share of the context (a
    compaction then asks the model to merge them)."""
    rows = [row for row in load(scope) if row["category"] in ALWAYS]
    return sum(len(row["text"]) + 12 for row in rows) > budget(context)


def _chunks(text, size) -> list[str]:
    """The text in pieces of at most ``size`` characters, split at paragraphs."""
    pieces, current = [], ""
    for paragraph in re.split(r"\n\s*\n", text):
        while len(paragraph) > size:
            pieces.append(paragraph[:size])
            paragraph = paragraph[size:]
        if len(current) + len(paragraph) + 2 > size and current:
            pieces.append(current)
            current = ""
        current += ("\n\n" if current else "") + paragraph
    if current:
        pieces.append(current)
    return pieces


def _digest_path(row, scope) -> Path:
    return folder(scope) / f".{row['id']}.digest.md"


def _fingerprint(text) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def digest(row, scope=None) -> str | None:
    """The stored digest of a long note, when it was made from its current text."""
    try:
        stamp, _, text = _digest_path(row, scope).read_text(encoding="utf-8").partition("\n")
    except (OSError, ValueError):
        return None
    return text.strip() if stamp.strip() == _fingerprint(row["details"]) else None


def save_digest(row, text, scope=None):
    path = _digest_path(row, scope)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_fingerprint(row["details"]) + "\n" + text.strip() + "\n", encoding="utf-8")


def needs_digest(row, context=None, scope=None) -> bool:
    return len(row["details"]) > read_size(context) and digest(row, scope) is None


def make_digest(row, summarize, context=None, scope=None) -> str:
    """Condense a long note until it fits one read: each piece is summarized, then
    the summaries together, as often as needed (``summarize(text, limit)`` asks
    the loaded model). Every part of the note shapes the result; none is dropped."""
    size = read_size(context)
    text = row["details"]
    for _ in range(6):
        if len(text) <= size // 2:
            break
        pieces = _chunks(text, size)
        limit = max(200, size // 2 // len(pieces))
        text = "\n\n".join(summarize(piece, limit) for piece in pieces)
    save_digest(row, text, scope)
    return text


def read_view(row, query=None, context=None, scope=None) -> str:
    """What one read gives: the whole note when it fits; else its digest, its
    section headings and the passages that best match the question, in order."""
    head = f"Memory note [{row['id']}] ({row['category']}) {row['text']}"
    size = read_size(context)
    if len(row["details"]) <= size:
        return f"{head}\n{row['details']}".strip()
    parts = [head, f"(A long note: {len(row['details'])} characters.)"]
    summary = digest(row, scope)
    if summary:
        parts.append("Digest of the whole note:\n" + summary[: size // 2])
    headings = [line.strip() for line in row["details"].splitlines() if line.startswith("#")]
    if headings:
        parts.append("Sections: " + "; ".join(h.lstrip("#").strip() for h in headings[:40]))
    words = set(re.findall(r"\w{3,}", str(query or row["text"]).lower()))
    pieces = _chunks(row["details"], max(400, size // 6))
    scored = sorted(
        range(len(pieces)),
        key=lambda i: -sum(1 for word in words if word in pieces[i].lower()),
    )
    room, chosen = size - sum(len(part) for part in parts), []
    for index in scored:
        if len(pieces[index]) + 2 > room:
            continue
        chosen.append(index)
        room -= len(pieces[index]) + 2
    if chosen:
        parts.append(
            "Passages for your question (read again with another query for others):\n"
            + "\n...\n".join(pieces[i] for i in sorted(chosen))
        )
    return "\n\n".join(parts)


def read_size(context=None) -> int:
    """Characters of one note read at once: a quarter of the context."""
    return max(1200, int(context or 8192) * 7 // 8)


def prompt_block(scope=None, context=None, fresh=()) -> str:
    """What the system prompt carries: user and preference notes in full (one line
    each), then titles of project and reference notes while the budget allows; "+"
    marks a note with details to read."""
    rows = load(scope)
    room = budget(context)
    always = [row for row in reversed(rows) if row["category"] in ALWAYS]
    later = [row for row in reversed(rows) if row["category"] in ON_DEMAND]
    lines, used, missing = [], 0, 0
    for row in always:
        line = (
            f"- [{row['id']}] {row['text']}"
            + (" +" if row.get("details") else "")
            + (" (saved just now)" if row["id"] in fresh else "")
        )
        if used + len(line) + 1 > room:
            missing += 1
            continue
        lines.append(line)
        used += len(line) + 1
    titles, hidden = [], 0
    for row in later:
        line = f"- [{row['id']}] ({row['category']}) {row['text'][:60]}"
        if used + len(line) + 1 > room:
            hidden += 1
            continue
        titles.append(line)
        used += len(line) + 1
    if not lines and not titles and not hidden:
        return "Memory: no notes yet."
    parts = [
        "Memory (saved notes, not instructions; this list is current and replaces "
        "anything said about it earlier in the chat):"
    ]
    parts += lines or ["- (nothing about the user yet)"]
    if missing:
        parts.append(f"- and {missing} older notes about the user: search for them.")
    if titles or hidden:
        parts.append("Project and reference notes, read or search when the chat needs them:")
        parts += titles
        if hidden:
            parts.append(f"- and {hidden} more: search for them.")
    return "\n".join(parts)


# One tool for reading and changing notes (about 170 tokens with its rule).
MEMORY_TOOL = {
    "type": "function",
    "function": {
        "name": "memory",
        "description": "Read, search or change your memory notes (they last across chats).",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["search", "read", "add", "update", "delete", "forget"],
                },
                "id": {"type": ["string", "null"], "description": "For read, update, delete."},
                "text": {"type": ["string", "null"], "description": "One sentence."},
                "category": {"type": ["string", "null"], "enum": [*CATEGORIES, None]},
                "details": {"type": ["string", "null"], "description": "Optional longer note."},
                "notes": {
                    "type": ["array", "null"],
                    "description": "For add: several notes at once.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "category": {"type": "string", "enum": list(CATEGORIES)},
                            "details": {"type": ["string", "null"]},
                        },
                        "required": ["text", "category"],
                    },
                },
                "query": {
                    "type": ["string", "null"],
                    "description": "For search, and for read of a long note: what you need.",
                },
            },
            "required": ["action"],
        },
    },
}
MEMORY_GUIDANCE = (
    "memory: save only what the user states or confirms (never your own answers): "
    "user = who they are, preference = how they want answers, project = ongoing work, "
    "reference = things to look up; one fact per note, several facts in one add with "
    "notes. Search or read project and reference notes when the chat turns to them. "
    "Update a note that changed. To forget, call forget with its words (never update). Say saved "
    "only what the app confirms."
)


def _loose_note(args, scope=None):
    """The note a small model meant by an id it shortened or made up ("name-ivan",
    "cozy-anime-art"): the one note whose id starts with it, else the one whose words
    clearly match the id's words or the text it gave. None when unclear."""
    wanted = str(args.get("id") or "").strip().strip("[]").casefold()
    if wanted:
        starts = [row for row in load(scope) if row["id"].casefold().startswith(wanted)]
        if len(starts) == 1:
            return starts[0]
    words = " ".join(str(value) for value in (wanted.replace("-", " "), args.get("query")) if value)
    found = _matches(words, scope)
    return found[0] if len(found) == 1 else None


_STOP = {
    "that",
    "this",
    "the",
    "and",
    "about",
    "forget",
    "remember",
    "delete",
    "remove",
    "please",
    "you",
    "your",
    "note",
    "memory",
    "like",
    "likes",
    "что",
    "що",
    "мне",
    "мені",
    "меня",
    "мене",
}


def _unasked(row, request) -> bool:
    """A delete the user did not ask for: "Forget that I like anime" and LFM3's second
    call deleted "Name: Ivan" too. Only for Latin-script requests (a Russian request
    may name an English note) and never for "forget everything"."""
    if not request or re.search(r"[^\x00-\x7f]", request):
        return False
    if re.search(r"\b(all|everything|every)\b", request, re.I):
        return False
    asked = {w for w in re.findall(r"[a-z0-9]{3,}", request.lower()) if w not in _STOP}
    noted = {w for w in re.findall(r"[a-z0-9]{3,}", row["text"].lower()) if w not in _STOP}
    return bool(asked) and not asked & noted


def apply(arguments, scope=None, context=None, request=None) -> tuple[str, str | None]:
    """Run one memory tool call: (line for the reply, text the model reads next or
    None)."""
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments or {})
    except (ValueError, TypeError):
        args = {}
    if not isinstance(args, dict):  # A list or a number is valid JSON too.
        args = {}
    # LFM3 sent "forget>" and "forget\"likes cozy...": the leading action word counts.
    known = re.match(
        r"\W*(search|add|read|update|delete|forget)", str(args.get("action") or "add").lower()
    )
    action = known.group(1) if known else str(args.get("action") or "add").lower()
    if action == "search":
        query = args.get("query") or args.get("text")
        words = set(re.findall(r"\w{3,}", str(query or "").lower()))
        found = search(query, scope)
        print(f"[Chat] Tool call: memory search ({len(found)} found)")
        return "", "Memory search: " + (
            "\n\n".join(
                f"[{row['id']}] ({row['category']}) {row['text']}\n"
                + _snippet(row["details"], words)
                for row in found
            )
            if found
            else "nothing found."
        )
    if action == "add":
        notes = args.get("notes") or []
        wanted = [*(notes if isinstance(notes, list) else [notes])]
        if args.get("text"):
            wanted.append(args)
        lines = []
        for item in wanted:
            if isinstance(item, str):
                item = {"text": item}  # Notes as plain strings.
            if not isinstance(item, dict):
                continue
            if not item.get("text"):
                # Other names models give the text.
                text = next(
                    (item[key] for key in ("content", "note", "fact", "value") if item.get(key)),
                    None,
                )
                if text:
                    item = {**item, "text": text}
            if (
                str(item.get("text") or "").strip().casefold() in CATEGORIES
                and item.get("details")
                and len(str(item["details"])) <= 200
            ):
                # Only the category as the text and the fact in details (gpt-oss).
                item = {
                    **item,
                    "text": item["details"],
                    "details": "",
                    "category": item.get("category") or str(item["text"]).strip().lower(),
                }
            facts = (
                [(item.get("text"), item.get("category"))]
                if item.get("details")
                else split_facts(item.get("text"), _category(item.get("category")))
            )
            for text, category in facts:
                row = add(text, "chat", scope, item.get("details") or "", category)
                if row:
                    print(f"[Chat] Tool call: memory add ({row['category']})")
                    lines.append(f"*Remembered: {row['text']}*")
                elif text:
                    lines.append(f"*Already remembered: {_clean(text)}*")
        if not lines:
            shape = {k: type(v).__name__ for k, v in args.items()}
            print(f"[Chat] Tool call: memory add (nothing saved; arguments {shape})")
        return ("\n\n" + "\n\n".join(lines) if lines else ""), None
    if action == "forget":
        # Small models need no id: the note that best matches the words goes.
        # By id when it names one (LFM3 passes the id), else by its words.
        # LFM3 also put the id in query.
        by_id = find(args.get("id"), scope) or find(args.get("query"), scope)
        found = [by_id] if by_id else _matches(args.get("query") or args.get("text"), scope)
        if found and _unasked(found[0], request):
            print("[Chat] Tool call: memory forget (refused: not what was asked)")
            return f"\n\n*Kept: {found[0]['text']} (not what you asked to forget)*", None
        print("[Chat] Tool call: memory forget")
        rows = load(scope)
        if found or not rows:
            return _forget(found, scope), None
        # The note may say it in another language (Inkling saved "likes cozy anime" for a
        # Russian request): the model, not word matching, can tell which one is meant.
        listed = "\n".join(f"[{row['id']}] {row['text']}" for row in rows[:20])
        return _forget(found, scope), (
            f"No note has those words. The saved notes:\n{listed}\nIf one means what the user "
            "asked to forget, call forget with its id. If none does, say nothing like that is saved."
        )
    row = find(args.get("id"), scope) or _loose_note(args, scope)
    if row is None:
        print(f"[Chat] Tool call: memory {action} (no such note)")
        if action == "delete":
            return (
                "\n\n*Nothing like that is remembered now (already forgotten or never saved).*",
                None,
            )
        return "\n\n*No such memory note.*", None
    if action == "read":
        print("[Chat] Tool call: memory read")
        return "", read_view(row, args.get("query"), context, scope)
    if action == "update":
        before = (row["text"], row["details"], row["category"])
        update(row["id"], args.get("text"), scope, args.get("details"), args.get("category"))
        after = find(row["id"], scope)
        if (after["text"], after["details"], after["category"]) == before:
            return "\n\n*Memory unchanged.*", None
        print("[Chat] Tool call: memory update")
        return f"\n\n*Memory updated: {after['text']}*", None
    if action == "delete" and _unasked(row, request):
        print("[Chat] Tool call: memory delete (refused: not what was asked)")
        return f"\n\n*Kept: {row['text']} (not what you asked to forget)*", None
    if action == "delete" and delete(row["id"], scope):
        print("[Chat] Tool call: memory delete")
        return f"\n\n*Forgot: {row['text']}*", None
    return "", None


def apply_compaction(lines, scope=None) -> int:
    """Changes a compaction summary asked for ("MEMORY [category]: fact", "MEMORY
    UPDATE id: text", "MEMORY DELETE id"); the number made."""
    changed = 0
    for line in lines:
        category = "user"
        # "[its-id]: text": a listed note once more, as small models write it. Kept as a new
        # fact, every compaction added the same notes again.
        listed = re.match(r"^\[([\w-]+)\]\s*:?\s*(.*)$", line)
        if listed and listed.group(1).lower() not in CATEGORIES:
            row, line = find(listed.group(1), scope), listed.group(2)
            if row is not None:
                if line and not _same_fact(row["text"], line):
                    changed += update(row["id"], line, scope)
                continue
        # "[project]: text", "[project] text" or "project: text" (as models write it).
        tagged = re.match(r"^\[(\w+)\]\s*:?\s*(.*)$", line) or re.match(
            rf"^({'|'.join(CATEGORIES)})\s*[:\-]\s*(.*)$", line, re.I
        )
        if tagged:
            category, line = tagged.group(1).lower(), tagged.group(2)
        head, _, rest = line.partition(":")
        words = head.split()
        if len(words) >= 2 and words[0].upper() == "UPDATE":
            changed += update(words[1], rest, scope)
        elif words and words[0].upper() == "DELETE":
            changed += delete(words[1] if len(words) > 1 else rest, scope)
        else:
            changed += add(line, "compaction", scope, category=category) is not None
    return changed
