"""A font that can write a text: the bundled Latin one, or one installed on this PC."""

from functools import lru_cache
import os
from pathlib import Path
import subprocess
import unicodedata

# Sans-serif fonts that come with Windows and with the usual Linux desktops, by script.
INSTALLED = (
    "segoeui.ttf",
    "YuGothM.ttc",
    "malgun.ttf",
    "msyh.ttc",
    "msjh.ttc",
    "LeelawUI.ttf",
    "Nirmala.ttc",
    "ebrima.ttf",
    "seguisym.ttf",
    "NotoSans-Regular.ttf",
    "DejaVuSans.ttf",
    "NotoSansCJK-Regular.ttc",
    "NotoSansSymbols2-Regular.ttf",
)


def _folders():
    if os.name == "nt":
        return (
            Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft/Windows/Fonts",
        )
    home = Path.home()
    return (
        home / ".local/share/fonts",
        home / ".fonts",
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
    )


@lru_cache(maxsize=1)
def _installed():
    """(path, face number) of the known fonts found, in the order of INSTALLED."""
    found = {}
    for folder in _folders():
        if folder.is_dir():
            for path in folder.rglob("*.tt[fc]"):
                found.setdefault(path.name.lower(), str(path))
    return tuple((found[name.lower()], 0) for name in INSTALLED if name.lower() in found)


def _from_fontconfig(characters):
    """The font Linux itself picks for these characters."""
    if os.name == "nt":
        return ()
    wanted = " ".join(f"{ord(char):x}" for char in characters)
    try:
        answer = subprocess.run(
            ["fc-match", "-f", "%{file}|%{index}", f"sans-serif:charset={wanted}"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
        path, index = answer.rsplit("|", 1)
        return ((path, int(index) & 0xFFFF),)
    except (OSError, ValueError, subprocess.SubprocessError):
        return ()


def _font(name, size):
    from PIL import ImageFont

    if name is None:
        return ImageFont.load_default(size=size)
    return ImageFont.truetype(name[0], size, index=name[1])


def _missing(font, characters):
    """The characters a font has no picture for: it draws its box, or nothing."""

    def picture(char):
        mask = font.getmask(char)
        return mask.size, bytes(mask)

    boxes = {picture("\uffff"), picture("\U0010ffff")}
    return [c for c in characters if picture(c) in boxes or font.getmask(c).getbbox() is None]


def _needs_shaping(char):
    """Right-to-left and Indic letters come out in the wrong order, or not joined, without
    Pillow's text shaping, which its Windows build lacks."""
    return unicodedata.bidirectional(char) in ("R", "AL") or "\u0900" <= char <= "\u0dff"


@lru_cache(maxsize=16)
def font_for(text):
    """(path, face number) of a font for ``text``, None for the bundled one.

    ValueError names the characters no font here can write."""
    from PIL import features

    characters = [
        char
        for char in dict.fromkeys(text)
        if not char.isspace() and unicodedata.category(char) not in ("Cc", "Cf", "Mn")
    ]
    best = characters
    if not features.check("raqm") and any(map(_needs_shaping, characters)):
        best = [char for char in characters if _needs_shaping(char)]
    else:
        for name in (None, *_installed(), *_from_fontconfig(characters)):
            try:
                missing = _missing(_font(name, 32), characters)
            except OSError:  # Not a font Pillow can read.
                continue
            if not missing:
                return name
            best = min(best, missing, key=len)
    from ruinedfooocus.core.translation_manager import localize, request_locale

    raise ValueError(
        localize(
            "No installed font can write these characters: {characters}",
            request_locale(),
            characters=" ".join(best[:12]),
        )
    )


class TextFonts:
    """Stands in for Pillow's ImageFont in ComfyUI's text node, which knows one Latin font."""

    def __init__(self, text):
        self.name = font_for(text)

    def load_default(self, size):
        return _font(self.name, size)
