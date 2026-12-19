"""Check that every download in RF's bundled model catalogue still resolves.

RF keeps its own catalogue only for files no updatable source lists (utility tools,
chat models, fallback encoders); a pinned revision dies when a publisher rewrites a
repository. This asks each link's headers (no download) and lists the dead ones.

    venv/Scripts/python.exe tools/check_model_links.py [--workers 8]

Exit status 1 when a link is dead; links that need a token (401/403) are reported
but do not fail.
"""

import argparse
import json
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CATALOGUE = Path(__file__).resolve().parents[1] / "ruinedfooocus" / "resources" / "model_catalogue"


def entries():
    for path in sorted(CATALOGUE.glob("*.json")):
        for key, entry in json.loads(path.read_text(encoding="utf-8")).items():
            if isinstance(entry, dict) and entry.get("url"):
                yield path.name, key, entry["url"]


def status(row):
    request = urllib.request.Request(row[2], method="HEAD", headers={"User-Agent": "RuinedFooocus"})
    try:
        return row, urllib.request.urlopen(request, timeout=40).status
    except urllib.error.HTTPError as error:
        return row, error.code
    except Exception as error:  # network trouble: report, retry later
        return row, type(error).__name__


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    rows = list(entries())
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(status, rows))
    dead = [(row, code) for row, code in results if code not in (200, 302, 401, 403)]
    gated = [(row, code) for row, code in results if code in (401, 403)]
    print(
        f"{len(rows)} links: {len(rows) - len(dead) - len(gated)} live, {len(gated)} need a token, {len(dead)} dead"
    )
    for (name, key, url), code in dead:
        print(f"DEAD {code}  {name}  {key}\n      {url}")
    return 1 if dead else 0


if __name__ == "__main__":
    sys.exit(main())
