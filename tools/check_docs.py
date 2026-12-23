"""Check the guides against the app.

    python tools/check_docs.py

Links and headings must exist, files named in the text must be in the repository, launch
options must be real, and a direction such as "Settings → Maintenance" must start with a
place the app has. When a page gains or loses a tab, change ``PLACES``.
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# What each page shows first, in English (frontend/src/pages).
PLACES = {
    "Models": {"Installed", "Download", "Refresh", "Sort into media folders"},
    "Images": {"Generate", "Edit & Inpaint", "Main", "Models", "From image", "Prompt tools"},
    "Video": {"Generate", "Process & Edit"},
    "3D": {"Generate", "Process & Texture"},
    "Audio": {"Generate", "Process & Clone", "ComfyUI Audio", "Audio"},
    "Settings": {
        "Appearance & Language",
        "Profiles & Storage",
        "Hardware & Runtime",
        "Connections & Keys",
        "API & Security",
        "Model Library",
        "Maintenance",
    },
}
# The release history and other people's notices name things that are gone.
SKIPPED = {"update_log.md", "ruinedfooocus/resources/chat_templates/NOTICE.md"}
# Options of compilers the AMD guide explains.
STYLES = Path(__file__).resolve().parents[1] / "frontend" / "src" / "styles" / "index.css"
OTHER_PROGRAMS = {"--offload-arch", "--cuda-device-only"}
CODE = (".py", ".ts", ".tsx", ".rs", ".js", ".bat", ".sh", ".toml", ".json", ".yml")


def tracked():
    names = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout.splitlines()
    return [name for name in names if (ROOT / name).is_file()]


def slug(heading):
    heading = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading).replace("`", "").replace("*", "")
    return re.sub(r"[^\w\- ]", "", heading).strip().lower().replace(" ", "-")


def prose(text):
    return re.sub(r"```.*?```", "", text, flags=re.S)


def link_problems(path, text):
    for link in re.findall(r'\]\(([^)\s]+)\)|src="([^"]+)"', text):
        target, _, anchor = (link[0] or link[1]).partition("#")
        if re.match(r"[a-z]+:", target):
            continue
        file = (path.parent / target).resolve() if target else path
        if not file.exists():
            yield f"no such file: {target}"
        elif anchor and file.suffix == ".md":
            headings = re.findall(r"^#+ (.+)$", prose(file.read_text(encoding="utf-8")), re.M)
            if anchor not in map(slug, headings):
                yield f"no such heading: {target}#{anchor}"


def name_problems(text, files, code):
    """Paths and options written as code."""
    tops = {name.split("/")[0] for name in files if "/" in name} - {"models"}
    for item in set(re.findall(r"`([^`\n]+)`", prose(text))):
        for option in re.findall(r"^--[a-z][a-z0-9-]+", item):
            if option.startswith("--rf-"):  # A theme's color, not a start option.
                if f"{option}:" not in STYLES.read_text(encoding="utf-8"):
                    yield f"no such theme color: {option}"
            elif option not in code and option not in OTHER_PROGRAMS:
                yield f"no such option: {option}"
        name = item.split(":")[0].rstrip("/")
        if (
            re.fullmatch(r"[\w.\-]+(/[\w.\-]+)+", name)
            and name.split("/")[0] in tops
            and re.search(r"\.(py|tsx?|md|json|yml|js|css|bat|sh)$", name)
            and name not in files
            and name not in code
        ):
            yield f"no such file: {name}"


def direction_problems(text):
    flat = re.sub(r"\s+", " ", prose(text)).replace("**", "").replace(".cpp", "")
    step = r"[^.,;:|()`→]*[^.,;:|()`→ ]"
    # In "Images → Models → LoRAs" only the step after the page is checked.
    for chain in re.findall(rf"{step}(?: → {step})+", flat):
        first, second = chain.split(" → ")[:2]
        page = next(
            (page for page in PLACES if re.search(rf"(?<!Memory )(?<!Windows )\b{page}$", first)),
            None,
        )
        if page and not any(second.startswith(place) for place in PLACES[page]):
            yield f"no such place: {page} → {second[:40].strip()}"


def main():
    names = tracked()
    code = "".join(
        (ROOT / name).read_text(encoding="utf-8", errors="ignore")
        for name in names
        if name.endswith(CODE)
    )
    files, found = set(names), 0
    for name in names:
        if not name.endswith(".md") or name in SKIPPED:
            continue
        path = ROOT / name
        text = path.read_text(encoding="utf-8")
        problems = [
            *link_problems(path, text),
            *name_problems(text, files, code),
            *direction_problems(text),
        ]
        for problem in problems:
            print(f"{name}: {problem}")
        found += len(problems)
    print(f"{found} problems" if found else "The guides match the app.")
    return 1 if found else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
