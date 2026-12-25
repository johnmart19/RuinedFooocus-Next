"""Small RuinedFooocus REST API examples; --help imports no application runtime."""

import argparse
import os
import sys
from urllib.parse import quote, urlsplit

import requests


class ExampleError(ValueError):
    """A safe, actionable example error without credentials or server internals."""


def base_url(value):
    parts = urlsplit(value)
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
    ):
        raise argparse.ArgumentTypeError("Use an HTTP(S) app URL without credentials or query.")
    return value.rstrip("/")


def positive_timeout(value):
    number = float(value)
    if not 0 < number <= 86400:
        raise argparse.ArgumentTypeError("Timeout must be greater than zero and at most 86400.")
    return number


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    search = commands.add_parser("search", help="Print matching gallery image URLs")
    search.add_argument("text", nargs="?", default="")
    search.add_argument("--max-results", type=int, default=25)
    llama = commands.add_parser("llama", help="Request a reply from the configured Chat model")
    llama.add_argument("prompt", nargs="?", default="Please tell me a joke about generative AI.")
    llama.add_argument("--system", default="You are a witty AI. Please help the user.")
    image = commands.add_parser("image", help="Generate one image using the current app settings")
    image.add_argument("prompt", nargs="?", default="A small robot tending a garden")
    for command in (search, llama, image):
        command.add_argument("--base-url", type=base_url, default="http://localhost:7860")
        command.add_argument("--timeout", type=positive_timeout, default=300)
    return root


def headers(environ):
    """The desktop app's session token, or an API key (Settings > API & Security)."""
    if token := environ.get("RF_SESSION_TOKEN"):
        return {"X-RF-Token": token}
    key = environ.get("RF_API_KEY")
    return {"Authorization": f"Bearer {key}"} if key else {}


def run(options, *, environ=None):
    env = os.environ if environ is None else environ
    req_headers = headers(env)
    if options.command == "search":
        resp = requests.get(
            f"{options.base_url}/api/v1/gallery",
            params={"q": options.text, "page_size": options.max_results},
            headers=req_headers,
            timeout=options.timeout,
        )
        resp.raise_for_status()
        items = resp.json().get("items", [])
        return [
            f"{options.base_url}/api/v1/media/file?path={quote(item['path'], safe='/:')}"
            for item in items
        ]
    if options.command == "llama":
        resp = requests.post(
            f"{options.base_url}/api/v1/chat/completions",
            json={
                "messages": [
                    {"role": "system", "content": options.system},
                    {"role": "user", "content": options.prompt},
                ],
                "stream": False,
            },
            headers=req_headers,
            timeout=options.timeout,
        )
        resp.raise_for_status()
        return [resp.json()["choices"][0]["message"]["content"]]
    if options.command == "image":
        resp = requests.post(
            f"{options.base_url}/v1/images/generations",
            json={"prompt": options.prompt, "response_format": "url"},
            headers=req_headers,
            timeout=options.timeout,
        )
        resp.raise_for_status()
        data = resp.json().get("data", [])
        return [item["url"] for item in data if item.get("url")]
    raise ExampleError(f"Unsupported command: {options.command}")


def main(argv=None):
    options = parser().parse_args(argv)
    try:
        for line in run(options):
            print(line)
        return 0
    except Exception as error:
        print(f"API example failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
