"""Generate the readme illustrations in .github/assets.

    venv/Scripts/python.exe tools/generate_readme_art.py
    venv/Scripts/python.exe tools/generate_readme_art.py --app http://127.0.0.1:7861

The first form rewrites the hero, models, runtimes and architecture SVGs; edit their
content here when the app changes. With ``--app`` it also redraws the app's window from
a running RF: a private headless Edge or Chrome opens the page and
``tools/data/page_to_svg.js`` turns what is on screen into SVG shapes, so the picture
has the app's own layout, colours, icons and text. It shows the page RF opens with.
"""

import argparse
import asyncio
import base64
import io
import json
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
FONT = "Segoe UI, -apple-system, BlinkMacSystemFont, Inter, Arial, sans-serif"
# The app's dark theme (frontend/src/styles/index.css).
BG, SIDEBAR, PANEL, INPUT, EDGE = "#141414", "#1b1b1b", "#1e1e1e", "#262626", "#2e2e2e"
INK, BODY, DIM, FAINT = "#ededed", "#c8c8c8", "#a8a8a8", "#7a7a7a"
ACCENT = "#e05a1b"
ORANGE, TEAL, RED, VIOLET, GOLD, GREEN, SKY = (
    ACCENT,
    "#2dd4bf",
    "#ef4444",
    "#a78bfa",
    "#eab308",
    "#4ade80",
    "#38bdf8",
)


def t(x, y, s, size=12, fill=BODY, weight=None, anchor=None, extra=""):
    w = f' font-weight="{weight}"' if weight else ""
    a = f' text-anchor="{anchor}"' if anchor else ""
    return f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}"{w}{a}{extra}>{escape(s)}</text>'


def frame(w, h, title, label):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{escape(label)}">
  <title>{escape(title)}</title>
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="{FAINT}"/></marker>
  </defs>
  <rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="12" fill="{BG}" stroke="{EDGE}"/>
  <g font-family="{FONT}">
'''


def logo(x, y, size, rx=10):
    """The app's own logo, square, as the sidebar shows it."""
    from PIL import Image

    image = Image.open(ROOT / "ruinedfooocus/resources/assets/logo.png").convert("RGB")
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    image = image.crop((left, top, left + side, top + side)).resize((size * 2, size * 2))
    data = io.BytesIO()
    image.save(data, "JPEG", quality=88)
    href = base64.b64encode(data.getvalue()).decode()
    return (
        f'<clipPath id="logo"><rect x="{x}" y="{y}" width="{size}" height="{size}" rx="{rx}"/></clipPath>'
        f'<image x="{x}" y="{y}" width="{size}" height="{size}" clip-path="url(#logo)" '
        f'href="data:image/jpeg;base64,{href}"/>'
    )


END = "  </g>\n</svg>\n"


def box(x, y, w, h, accent=None, fill=PANEL, rx=9):
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{EDGE}"/>'
    if accent:
        s += f'<rect x="{x}" y="{y + 12}" width="3" height="{h - 24}" rx="1.5" fill="{accent}"/>'
    return s


def pill(x, y, text, color=ORANGE, size=11.5, h=26):
    w = round(len(text) * size * 0.53 + 26)
    s = (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h / 2}" fill="{color}" fill-opacity="0.10" '
        f'stroke="{color}" stroke-opacity="0.45"/>'
        + t(
            x + w / 2,
            y + h / 2 + size * 0.36,
            text,
            size,
            INK,
            600,
            "middle",
        )
    )
    return s, w


def pills(x, y, items, color, maxw, size=11.5, gap=8, line=34):
    out, cx, cy = [], x, y
    for item in items:
        w = round(len(item) * size * 0.53 + 26)
        if cx + w > x + maxw:
            cx, cy = x, cy + line
        s, w = pill(cx, cy, item, color, size)
        out.append(s)
        cx += w + gap
    return "".join(out), cy + line


def heading(x, y, title, sub=None, w=880):
    s = t(x, y, title, 18, INK, 800)
    if sub:
        s += t(w - 30, y, sub, 12, DIM, None, "end")
    return s


# ---------------------------------------------------------------- hero
def hero():
    s = frame(
        880,
        210,
        "RuinedFooocus",
        "RuinedFooocus: a local desktop app for images and Chat on your own GPU, running ComfyUI's official workflows",
    )
    s += logo(30, 28, 100)
    s += t(148, 72, "RuinedFooocus", 36, INK, 800, extra=' letter-spacing="-0.5"')
    b, w = pill(446, 50, "DESKTOP APP · WINDOWS · LINUX", GOLD, 11, 24)
    s += b
    b2, _ = pill(446 + w + 8, 50, "GPL-3.0", GREEN, 11, 24)
    s += b2
    s += t(
        148,
        100,
        "Make images, video, audio and 3D, and chat, on your own GPU. Nothing leaves your machine.",
        14.5,
        BODY,
    )
    s += t(
        148,
        121,
        "Every model runs its official ComfyUI workflow, so new models and their options arrive with ComfyUI.",
        12.5,
        DIM,
    )
    s += f'<line x1="30" y1="146" x2="850" y2="146" stroke="{EDGE}" stroke-width="1"/>'
    chips = [
        ("ComfyUI official workflows", ORANGE),
        ("llama.cpp · audio.cpp", TEAL),
        ("CUDA · ROCm · XPU · CPU", RED),
        ("REST · OpenAI API · MCP", VIOLET),
        ("Python 3.11–3.14", GOLD),
    ]
    x = 30
    for label, color in chips:
        w = round(len(label) * 11 * 0.53 + 32)
        s += (
            f'<rect x="{x}" y="160" width="{w}" height="30" rx="7" fill="{PANEL}" stroke="{EDGE}"/>'
            f'<circle cx="{x + 15}" cy="175" r="4" fill="{color}"/>'
            + t(x + 26, 179, label, 11, INK, 600)
        )
        x += w + 8
    return s + END


# ---------------------------------------------------------------- workspace
BROWSERS = (
    "msedge",
    "google-chrome",
    "chromium",
    "chrome",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
)
READY = """(() => {
  const text = document.body.innerText;
  return !/Loading|Starting/.test(text) && [...document.images].every(
    (i) => i.complete || i.getBoundingClientRect().top > innerHeight
  );
})()"""


async def read_page(url, width, height, port=9377):
    """The page at ``url`` as SVG shapes, once it has finished loading."""
    import websockets

    browser = next((found for name in BROWSERS if (found := shutil.which(name))), None)
    if browser is None:
        raise SystemExit("Drawing the app needs Microsoft Edge or Google Chrome.")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        process = subprocess.Popen(
            [
                browser,
                "--headless=new",
                f"--remote-debugging-port={port}",
                f"--user-data-dir={profile}",
                "--no-first-run",
                "--hide-scrollbars",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            for _ in range(50):
                try:
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/json", timeout=2
                    ) as reply:
                        tabs = json.load(reply)
                    break
                except OSError:
                    time.sleep(0.3)
            else:
                raise SystemExit("The browser did not start.")
            address = next(tab for tab in tabs if tab["type"] == "page")["webSocketDebuggerUrl"]
            async with websockets.connect(address, max_size=None) as socket:
                sent = 0

                async def call(method, **params):
                    nonlocal sent
                    sent += 1
                    await socket.send(json.dumps({"id": sent, "method": method, "params": params}))
                    while True:
                        reply = json.loads(await socket.recv())
                        if reply.get("id") == sent:
                            if "error" in reply or "exceptionDetails" in reply["result"]:
                                raise RuntimeError(json.dumps(reply)[:600])
                            return reply["result"]

                async def run(script):
                    result = await call(
                        "Runtime.evaluate",
                        expression=script,
                        awaitPromise=True,
                        returnByValue=True,
                    )
                    return result["result"].get("value")

                await call(
                    "Emulation.setDeviceMetricsOverride",
                    width=width,
                    height=height,
                    deviceScaleFactor=1,
                    mobile=False,
                )
                await call("Page.navigate", url=url)
                calm = 0
                for _ in range(90):
                    await asyncio.sleep(1)
                    calm = calm + 1 if await run(READY) else 0
                    if calm == 4:
                        break
                else:
                    raise SystemExit("The app did not finish loading.")
                page = await run((ROOT / "tools/data/page_to_svg.js").read_text(encoding="utf-8"))
                await call("Browser.close")
                return page
        finally:
            time.sleep(1)
            process.kill()


def workspace(url):
    """The app's window: its page under the title bar Windows gives it."""
    page = asyncio.run(read_page(url, 1280, 830))
    w, h, bar = page["width"], page["height"], 32
    head = frame(
        w, h + bar, "The desktop app", "The desktop app with its Images workspace open"
    ).replace(f'width="{w}" height="{h + bar}" role', 'width="100%" role')
    window = f'<clipPath id="window"><rect width="{w}" height="{h + bar}" rx="10"/></clipPath>'
    title = f'<rect width="{w}" height="{bar}" fill="{SIDEBAR}"/>' + logo(10, 8, 16, 2)
    title += t(34, 20.5, "RuinedFooocus", 12, INK)
    title += (
        f'<g fill="none" stroke="{INK}"><path d="M{w - 119} 16.5h10"/>'
        f'<rect x="{w - 73}.5" y="11.5" width="9" height="9" rx="1"/>'
        f'<path d="M{w - 27} 11.5l9 9M{w - 18} 11.5l-9 9"/></g>'
    )
    return (
        f'{head}{window}<g clip-path="url(#window)">{title}'
        f'<g transform="translate(0 {bar})">{page["body"]}</g></g>'
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h + bar - 1}" rx="10" fill="none" stroke="#3a3a3a"/>'
        f"{END}"
    )


# ---------------------------------------------------------------- models
def models():
    W = 880
    s = heading(
        30,
        40,
        "Models by medium",
        "ComfyUI's workflow index says what runs, what it needs and where it goes",
    )
    steps = [
        ("ComfyUI workflows", "267 in the pinned index", ORANGE),
        ("Medium and task", "images · video · audio · 3d", GOLD),
        ("Files it needs", "downloaded to models/<medium>", RED),
        ("Your own files", "models/autodetect sorts them", TEAL),
    ]
    x = 30
    for i, (a, b, c) in enumerate(steps):
        s += box(x, 58, 186, 52, c)
        s += t(x + 16, 80, a, 12.5, INK, 700)
        s += t(x + 16, 98, b, 10.5, DIM)
        if i < 3:
            s += f'<line x1="{x + 189}" y1="84" x2="{x + 209}" y2="84" stroke="{FAINT}" stroke-width="2" marker-end="url(#arrow)"/>'
        x += 212
    rows = [
        (
            "IMAGES",
            "151 workflows",
            ORANGE,
            [
                "Anima (default)",
                "SDXL · Pony · Illustrious · NoobAI",
                "Qwen Image · Edit · 2.1 · 2512",
                "FLUX.2 Klein · Dev",
                "FLUX 3 Image",
                "Ideogram 4.6",
                "Krea 2",
                "Z-Image Turbo",
                "HiDream",
                "MOSS Image",
                "SD 3.5",
                "Civitai checkpoints",
                "Edit · inpaint · ControlNet · upscale",
            ],
        ),
        (
            "VIDEO",
            "86 workflows",
            RED,
            [
                "Wan 2.1 · 2.2",
                "Wan Animate · InfiniteTalk",
                "LTX-2 · 2.3 · 2.5",
                "Hunyuan Video",
                "Kandinsky",
                "Stable Video Diffusion",
                "Upscale · interpolate · depth",
            ],
        ),
        (
            "3D",
            "14 workflows",
            GOLD,
            [
                "Hunyuan3D 2.1",
                "Pixal3D",
                "TRELLIS.2",
                "UltraTex texturing",
                "TripoSplat splats",
                "MoGe",
                "SAM 3D Body",
                "Mesh optimize · unwrap",
                "Sculta: STEP · 3MF",
            ],
        ),
        (
            "AUDIO",
            "16 + audio.cpp",
            VIOLET,
            [
                "ACE-Step",
                "Stable Audio",
                "YuE2",
                "audio.cpp: Kokoro",
                "Qwen3 TTS · ASR",
                "Drama 3",
                "Irodori",
                "SoulX-Singer",
                "Stable Audio 3",
            ],
        ),
        (
            "CHAT",
            "GGUF on llama.cpp",
            TEAL,
            [
                "LFM3 1.7B (default)",
                "LFM3-VL",
                "Qwen 3.8 · 4",
                "Gemma 4",
                "GPT-OSS",
                "MiniCPM-V",
                "Granite",
                "Ministral",
                "Your own GGUF",
            ],
        ),
    ]
    y = 128
    for label, count, color, items in rows:
        p, end = pills(170, y, items, color, 680)
        h = end - y - 4
        s += (
            f'<rect x="30" y="{y}" width="126" height="{h}" rx="8" fill="{PANEL}" stroke="{EDGE}"/>'
        )
        s += f'<rect x="30" y="{y}" width="4" height="{h}" rx="2" fill="{color}"/>'
        s += t(46, y + 18, label, 12, INK, 800, extra=' letter-spacing="0.6"')
        s += t(46, y + 33, count, 10, DIM)
        s += p
        y = end + 6
    s += t(
        30,
        y + 12,
        "Counts are ComfyUI workflows RF can run. Models with no ComfyUI workflow (SD 1.5, SD 2.x) are not offered.",
        11,
        FAINT,
    )
    H = y + 30
    head = frame(
        W,
        H,
        "Models",
        "Models by medium: images, video, 3D and audio from ComfyUI's workflows and audio.cpp; Chat on llama.cpp",
    )
    return head + s + END, H


# ---------------------------------------------------------------- runtimes
def runtimes():
    W, H = 880, 330
    s = frame(
        W,
        H,
        "Hardware and runtimes",
        "NVIDIA CUDA, AMD ROCm 10.2, Intel XPU and CPU, with the image and Chat runtime each uses",
    )
    s += heading(30, 40, "Hardware and runtimes", "The launcher picks the build for your GPU")
    cols = [
        (38, "HARDWARE"),
        (380, "IMAGE (COMFYUI · PYTORCH)"),
        (640, "CHAT (LLAMA.CPP)"),
    ]
    for x, c in cols:
        s += t(x, 72, c, 10.5, DIM, 700, extra=' letter-spacing="0.6"')
    rows = [
        (
            "NVIDIA",
            "Turing (RTX 20) and newer",
            "CUDA 13.4 · 13.2 · 13.0 · 12.8",
            "CUDA · Vulkan",
            GREEN,
        ),
        (
            "NVIDIA",
            "Maxwell and Pascal (GTX 750–10)",
            "CUDA 12.6 · 12.4",
            "CUDA · Vulkan",
            GOLD,
        ),
        (
            "AMD",
            "Radeon RX 5000–9000, RDNA 3.5 APUs",
            "ROCm 10.2 · Torch 2.15",
            "ROCm · Vulkan",
            RED,
        ),
        (
            "Intel",
            "Arc A/B-series, Core Ultra iGPUs",
            "XPU 2.15",
            "SYCL · Vulkan",
            SKY,
        ),
        ("CPU", "No supported GPU (slow)", "CPU", "CPU", "#94a3b8"),
    ]
    for i, (vendor, gen, img, chat, color) in enumerate(rows):
        y = 84 + i * 40
        s += box(30, y, 820, 34, color, rx=7)
        s += t(42, y + 22, vendor, 12, INK, 700)
        s += t(100, y + 22, gen, 10.5, BODY)
        s += t(380, y + 22, img, 11, INK)
        s += t(640, y + 22, chat, 11, INK)
    s += t(
        30,
        306,
        "Windows, Linux and WSL. Switch, choose CPU or repair in Settings → Hardware & Runtime; WSL asks before AMD's ROCm preview.",
        11,
        DIM,
    )
    return s + END


# ---------------------------------------------------------------- architecture
def architecture():
    W, H = 880, 380
    s = frame(
        W,
        H,
        "How RuinedFooocus fits together",
        "Launcher and bootstrap, then the desktop app, API and MCP share one worker that runs ComfyUI workflows and llama.cpp",
    )
    s += heading(
        30, 40, "How it fits together", "ComfyUI's workflows and nodes do the work; RF adds the app"
    )
    cols = [
        (30, "1 · START"),
        (236, "2 · INTERFACES"),
        (442, "3 · WORK"),
        (648, "4 · NATIVE RUNTIMES"),
    ]
    for x, c in cols:
        s += t(x, 70, c, 10.5, DIM, 700, extra=' letter-spacing="0.6"')

    def card(x, y, h, title, lines, color):
        out = box(x, y, 196, h, color)
        out += t(x + 14, y + 22, title, 13, INK, 700)
        for i, line in enumerate(lines):
            out += t(x + 14, y + 40 + i * 15, line, 10.5, BODY if i == 0 else DIM)
        return out

    s += card(30, 82, 70, "Launcher", ["RuinedFooocus.bat · .sh", "or the desktop app"], ORANGE)
    s += card(
        30,
        160,
        100,
        "Bootstrap",
        [
            "Python and venv",
            "Pinned, hash-checked packages",
            "PyTorch for your GPU",
            "Pinned ComfyUI and GGUF",
        ],
        GOLD,
    )
    s += card(
        236,
        82,
        70,
        "Desktop app",
        ["Tauri + React: exe, deb, AppImage", "REST and WebSocket /api/v1"],
        ORANGE,
    )
    s += card(236, 160, 48, "OpenAI-style API", ["API keys, guest accounts"], VIOLET)
    s += card(236, 216, 48, "MCP server", ["Settings → API & Security"], VIOLET)
    s += card(
        442,
        82,
        182,
        "Worker",
        [
            "One queue for generation,",
            "editing and Chat tools",
            "Picks the model's workflow,",
            "binds prompt, size, masks",
            "Downloads missing files",
            "Writes images with their",
            "settings as metadata",
        ],
        RED,
    )
    s += card(
        648, 82, 76, "ComfyUI", ["Official workflow templates,", "nodes and mesh tools"], ORANGE
    )
    s += card(648, 166, 48, "ComfyUI-GGUF · Sculta", ["GGUF models · CPU mesh, STEP"], GOLD)
    s += card(648, 222, 48, "llama.cpp · audio.cpp", ["Chat, voice, prompts, speech"], TEAL)
    for x1, y1, x2, y2 in [
        (226, 117, 236, 117),
        (432, 117, 442, 117),
        (432, 184, 442, 184),
        (432, 240, 442, 240),
        (638, 120, 648, 120),
        (638, 190, 648, 190),
        (638, 246, 648, 246),
    ]:
        s += f'<line x1="{x1 - 6}" y1="{y1}" x2="{x2 - 1}" y2="{y2}" stroke="{FAINT}" stroke-width="2" marker-end="url(#arrow)"/>'
    # data row
    s += box(30, 284, 820, 72, "#94a3b8")
    s += t(44, 306, "Your data", 13, INK, 700)
    data = [
        ("models/", "images · video · audio · 3d · chat"),
        ("models/autodetect/", "drop anything; it is sorted"),
        ("settings/", "profiles, accounts, API keys"),
        ("outputs/", "results with their settings"),
    ]
    x = 44
    for path, what in data:
        s += t(x, 330, path, 11, GOLD, 700) + t(x, 345, what, 10.5, DIM)
        x += 200
    s += t(836, 306, "RF_DATA_DIR keeps them elsewhere", 10.5, DIM, None, "end")
    return s + END


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--app", metavar="URL", help="Also redraw the window of a running RF")
    parser.add_argument("--out", type=Path, default=ROOT / ".github" / "assets")
    args = parser.parse_args()
    pictures = {
        "hero": hero(),
        "models": models()[0],
        "runtimes": runtimes(),
        "architecture": architecture(),
    }
    if args.app:
        pictures["workspace"] = workspace(args.app)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, picture in pictures.items():
        (args.out / f"{name}.svg").write_text(picture, encoding="utf-8", newline="\n")
        print(f"{name}.svg  {len(picture) // 1024} KB")


if __name__ == "__main__":
    main()
