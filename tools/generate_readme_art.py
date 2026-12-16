"""Generate the readme illustrations in .github/assets.

    venv/Scripts/python.exe tools/generate_readme_art.py

Edit the content here (pages, model examples, runtimes) when the app changes, then
run it; it rewrites hero, workspace, models, runtimes and architecture SVGs.
"""

import sys
from pathlib import Path
from xml.sax.saxutils import escape

OUT = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(__file__).resolve().parents[1] / ".github" / "assets"
)
FONT = "Segoe UI, -apple-system, BlinkMacSystemFont, Inter, Arial, sans-serif"
INK, BODY, DIM, FAINT = "#f8f3ea", "#c9bfb1", "#8f8577", "#6f665b"
PANEL, EDGE = "#17130f", "#30281f"
ORANGE, TEAL, RED, VIOLET, GOLD, GREEN, SKY = (
    "#f97316",
    "#2dd4bf",
    "#ef4444",
    "#a78bfa",
    "#fbbf24",
    "#4ade80",
    "#38bdf8",
)


def t(x, y, s, size=12, fill=BODY, weight=None, anchor=None, extra=""):
    w = f' font-weight="{weight}"' if weight else ""
    a = f' text-anchor="{anchor}"' if anchor else ""
    return f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}"{w}{a}{extra}>{escape(s)}</text>'


def frame(w, h, title, label, glow=True):
    g = f'<rect width="{w}" height="{h}" rx="12" fill="url(#glowL)"/>' if glow else ""
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{escape(label)}">
  <title>{escape(title)}</title>
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#0c0b0a"/><stop offset="55%" stop-color="#15120f"/><stop offset="100%" stop-color="#100e0c"/></linearGradient>
    <linearGradient id="ember" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#b91c1c"/><stop offset="35%" stop-color="#ea580c"/><stop offset="70%" stop-color="#f59e0b"/><stop offset="100%" stop-color="#fde047"/></linearGradient>
    <linearGradient id="glyph" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#fde68a"/><stop offset="55%" stop-color="#f59e0b"/><stop offset="100%" stop-color="#ea580c"/></linearGradient>
    <radialGradient id="glowL" cx="8%" cy="40%" r="45%"><stop offset="0%" stop-color="#f97316" stop-opacity="0.16"/><stop offset="100%" stop-color="#f97316" stop-opacity="0"/></radialGradient>
    <pattern id="grid" width="24" height="24" patternUnits="userSpaceOnUse"><path d="M 24 0 L 0 0 0 24" fill="none" stroke="#241f1a" stroke-width="0.7" opacity="0.5"/></pattern>
    <filter id="blur" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="5"/></filter>
    <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="#8a5a32"/></marker>
  </defs>
  <rect width="{w}" height="{h}" rx="12" fill="url(#bg)"/>
  <rect width="{w}" height="{h}" rx="12" fill="url(#grid)"/>
  {g}
  <rect x="0.75" y="0.75" width="{w - 1.5}" height="{h - 1.5}" rx="11.25" fill="none" stroke="#2e2620" stroke-width="1.5"/>
  <rect x="1" y="1" width="{w - 2}" height="3.5" rx="1.75" fill="url(#ember)"/>
  <g font-family="{FONT}">
'''


END = "  </g>\n</svg>\n"


def box(x, y, w, h, accent=None, fill=PANEL, rx=9):
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{EDGE}"/>'
    if accent:
        s += f'<rect x="{x}" y="{y + 12}" width="3" height="{h - 24}" rx="1.5" fill="{accent}"/>'
    return s


def pill(x, y, text, color=ORANGE, size=11.5, h=26):
    w = round(len(text) * size * 0.53 + 20)
    s = (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h / 2}" fill="{color}" fill-opacity="0.10" '
        f'stroke="{color}" stroke-opacity="0.45"/>'
        + t(
            x + w / 2,
            y + h / 2 + size * 0.36,
            text,
            size,
            "#fde7cf" if color == ORANGE else INK,
            600,
            "middle",
        )
    )
    return s, w


def pills(x, y, items, color, maxw, size=11.5, gap=8, line=34):
    out, cx, cy = [], x, y
    for item in items:
        w = round(len(item) * size * 0.53 + 20)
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
    s += """<g transform="translate(30 32)">
      <rect width="96" height="96" rx="8" fill="#16130f" stroke="#3b332b" stroke-width="2"/>
      <g fill="#2a241e" stroke="#4a4037" stroke-width="1.2"><rect x="6" y="6" width="18" height="10" rx="2"/><rect x="72" y="6" width="18" height="10" rx="2"/><rect x="6" y="80" width="18" height="10" rx="2"/><rect x="72" y="80" width="18" height="10" rx="2"/></g>
      <path d="M48 8 L88 48 L48 88 L8 48 Z" fill="#1d1915" stroke="#5a4d40" stroke-width="3" stroke-linejoin="round"/>
      <path d="M48 8 L56 20 M88 48 L74 52 M48 88 L42 76 M8 48 L22 44" stroke="#8a5a32" stroke-width="1.4" opacity="0.8"/>
      <text x="48" y="58" text-anchor="middle" font-size="30" font-weight="900" fill="#f59e0b" filter="url(#blur)" opacity="0.75">RF</text>
      <text x="48" y="58" text-anchor="middle" font-size="30" font-weight="900" fill="url(#glyph)">RF</text>
    </g>"""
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
    s += '<line x1="30" y1="146" x2="850" y2="146" stroke="#2a231d" stroke-width="1"/>'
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
            + t(x + 26, 179, label, 11, "#e8dfd2", 600)
        )
        x += w + 8
    return s + END


# ---------------------------------------------------------------- workspace
def workspace():
    W, H = 880, 440
    s = frame(
        W,
        H,
        "The desktop app",
        "The desktop app: Images, Video, 3D, Audio, Gallery, Models, Chat and Settings",
    )
    s += heading(
        30,
        40,
        "Dedicated media workspaces",
        "Independent drafts, generation and processing per medium",
    )
    # window mock
    X, Y, WW, WH = 30, 60, 470, 352
    s += f'<rect x="{X}" y="{Y}" width="{WW}" height="{WH}" rx="10" fill="#141414" stroke="#3a3a3a"/>'
    s += f'<rect x="{X}" y="{Y}" width="{WW}" height="22" rx="10" fill="#1b1b1b"/><rect x="{X}" y="{Y + 12}" width="{WW}" height="10" fill="#1b1b1b"/>'
    s += t(X + 12, Y + 15, "RuinedFooocus", 9.5, DIM, 600)
    for i, c in enumerate(("#3a3a3a", "#3a3a3a", "#3a3a3a")):
        s += f'<circle cx="{X + WW - 14 - i * 14}" cy="{Y + 11}" r="3.5" fill="{c}"/>'
    # sidebar
    SY = Y + 22
    s += f'<rect x="{X}" y="{SY}" width="96" height="{WH - 22}" fill="#1b1b1b"/>'
    s += f'<rect x="{X + 96}" y="{SY}" width="1" height="{WH - 22}" fill="#2e2e2e"/>'
    s += t(X + 12, SY + 22, "RuinedFooocus", 9, INK, 700)
    nav = ["Images", "Video", "3D", "Audio", "Gallery", "Models", "Chat", "Settings"]
    for i, n in enumerate(nav):
        yy = SY + 36 + i * 21
        if i == 0:
            s += f'<rect x="{X + 6}" y="{yy - 11}" width="84" height="18" rx="5" fill="#2e2e2e"/>'
        s += f'<circle cx="{X + 16}" cy="{yy - 2}" r="3" fill="{"#e05a1b" if i == 0 else "#7a7a7a"}"/>'
        s += t(X + 26, yy + 2, n, 9, INK if i == 0 else "#a8a8a8", 600 if i == 0 else None)
    s += f'<rect x="{X + 10}" y="{Y + WH - 26}" width="34" height="14" rx="7" fill="#4ade80" fill-opacity="0.15" stroke="#4ade80" stroke-opacity="0.5"/>'
    s += t(X + 27, Y + WH - 16, "Online", 7.5, GREEN, 600, "middle")
    # preview
    PX, PY = X + 108, SY + 12
    s += (
        f'<rect x="{PX}" y="{PY}" width="214" height="214" rx="8" fill="#1e1e1e" stroke="#2e2e2e"/>'
    )
    s += f"""<g transform="translate({PX + 107} {PY + 107})">
      <circle r="62" fill="#e05a1b" fill-opacity="0.10"/><circle r="40" fill="#e05a1b" fill-opacity="0.16"/>
      <path d="M-60 40 L-20 -8 L6 20 L26 0 L60 40 Z" fill="#3a2a20"/><circle cx="28" cy="-30" r="10" fill="#f59e0b" fill-opacity="0.8"/></g>"""
    s += f'<rect x="{PX}" y="{PY + 224}" width="150" height="44" rx="7" fill="#262626" stroke="#2e2e2e"/>'
    s += t(PX + 10, PY + 242, "a fox in a misty forest…", 9, "#a8a8a8")
    s += f'<rect x="{PX + 158}" y="{PY + 224}" width="56" height="44" rx="7" fill="#e05a1b"/>'
    s += t(PX + 186, PY + 250, "Generate", 9, "#ffffff", 700, "middle")
    # inspector
    IX = PX + 224
    s += f'<rect x="{IX}" y="{SY}" width="{X + WW - IX}" height="{WH - 22}" fill="#1b1b1b"/>'
    ty = SY + 12
    tab_specs = [("Main", 36), ("Models", 42), ("Conditioning", 56)]
    tx = IX + 8
    for i, (tab, tw) in enumerate(tab_specs):
        s += f'<rect x="{tx}" y="{ty}" width="{tw}" height="16" rx="4" fill="{"#2e2e2e" if i == 0 else "#1b1b1b"}"/>'
        s += t(tx + tw / 2, ty + 11, tab, 6.8, INK if i == 0 else "#a8a8a8", 600, "middle")
        tx += tw + 4
    rows = [
        ("Image model", "Anima Base"),
        ("Size", "1024×1024 · ComfyUI"),
        ("Sampling", "Model defaults"),
        ("Model options", "Workflow · Turbo mode"),
        ("Styles", "3 selected"),
        ("Seed", "random"),
    ]
    for i, (k, v) in enumerate(rows):
        yy = ty + 32 + i * 40
        s += t(IX + 10, yy, k, 7.5, "#a8a8a8")
        s += f'<rect x="{IX + 10}" y="{yy + 5}" width="{X + WW - IX - 20}" height="18" rx="4" fill="#262626" stroke="#2e2e2e"/>'
        s += t(IX + 16, yy + 17, v, 8, INK)
    # captions
    cards = [
        (
            "Images & Editing",
            ORANGE,
            "Image models, LoRAs, Conditioning & Edit.",
            "Crop, layout & curve editors; masks & upscaling.",
        ),
        (
            "Video, 3D & Audio",
            RED,
            "Workspaces on ComfyUI and audio.cpp; 3D mesh",
            "tools: optimize, unwrap, STEP and 3MF export.",
        ),
        (
            "Gallery",
            GOLD,
            "Images, videos, audio and 3D, filtered by type;",
            "large viewer, full screen, reuse the setup.",
        ),
        (
            "Models",
            VIOLET,
            "Images, Video, 3D, Audio and Chat tabs by task;",
            "Autodetect sorts any file into its folder.",
        ),
        (
            "Chat",
            TEAL,
            "Local GGUF models with vision, files,",
            "Markdown replies and image actions.",
        ),
        (
            "Settings",
            "#94a3b8",
            "Profiles, 16 languages, runtimes, Repair;",
            "API & Security: accounts, keys, MCP, network.",
        ),
    ]
    cx, cy = 516, 60
    for i, (name, color, l1, l2) in enumerate(cards):
        yy = cy + i * 59
        s += box(cx, yy, 334, 52, color)
        s += t(cx + 16, yy + 20, name, 13, INK, 700)
        s += t(cx + 16, yy + 35, l1, 10, BODY)
        s += t(cx + 16, yy + 47, l2, 10, DIM)
    return s + END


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
        ("ComfyUI workflows", "262 in the pinned index", ORANGE),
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
            s += f'<line x1="{x + 189}" y1="84" x2="{x + 209}" y2="84" stroke="#8a5a32" stroke-width="2" marker-end="url(#arrow)"/>'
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
                "Ideogram",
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
            "83 workflows",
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
            "12 workflows",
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
                "Qwen 3.5 · 3.8",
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
    s += card(648, 222, 48, "llama.cpp · audio.cpp", ["Chat, prompt tools, speech"], TEAL)
    for x1, y1, x2, y2 in [
        (226, 117, 236, 117),
        (432, 117, 442, 117),
        (432, 184, 442, 184),
        (432, 240, 442, 240),
        (638, 120, 648, 120),
        (638, 190, 648, 190),
        (638, 246, 648, 246),
    ]:
        s += f'<line x1="{x1 - 6}" y1="{y1}" x2="{x2 - 1}" y2="{y2}" stroke="#8a5a32" stroke-width="2" marker-end="url(#arrow)"/>'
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
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hero.svg").write_text(hero(), encoding="utf-8", newline="\n")
    (OUT / "workspace.svg").write_text(workspace(), encoding="utf-8", newline="\n")
    body, _ = models()
    (OUT / "models.svg").write_text(body, encoding="utf-8", newline="\n")
    (OUT / "runtimes.svg").write_text(runtimes(), encoding="utf-8", newline="\n")
    (OUT / "architecture.svg").write_text(architecture(), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
