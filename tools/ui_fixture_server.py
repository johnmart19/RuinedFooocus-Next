"""Serve the built frontend against fixture API responses, for UI checks.

Standard library only: nothing of the app is imported, so no model, ComfyUI or
GPU is touched. Every request that would run something (a Create job, an Editor
run, a download or install) is blocked and recorded instead.

    venv/Scripts/python.exe tools/ui_fixture_server.py [--port 7890] [--locale de]

Control, from the page or a test:
    GET /__fixture/set?route_delay=1500&route_fail=1&config_fail=<workflow>
    GET /__fixture/log        recorded requests; "live" counts blocked job/run calls
    GET /__fixture/reset
Placeholder media is drawn on the fly and labelled as a fixture, never a result.
"""

import argparse
import json
import mimetypes
import re
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "frontend" / "dist"
TRANSLATIONS = ROOT / "ruinedfooocus" / "resources" / "translations"

STATE = {
    "route_delay": 0,
    "route_fail": False,
    "route_unresolved": "",
    "config_fail": "",
    "config_delay": 0,
}
UPLOADS = {}  # upload id -> (content type, bytes), in memory only
LOG = []
LOCK = threading.Lock()

SAMPLERS = ["euler", "euler_ancestral", "dpmpp_2m", "dpmpp_2m_sde", "heun", "uni_pc"]
SCHEDULERS = ["normal", "karras", "simple", "sgm_uniform", "beta"]

ANIMA = "anima-base-v1.0.safetensors"
KREA = "krea2_turbo_int8_convrot.safetensors"
MING = "ming_image_01_fixture.safetensors"
WAN = "wan2.2_ti2v_5B_fp16.safetensors"
PIXAL = "pixal3d_fixture.safetensors"
ACE = "ace_step_v1_3.5b.safetensors"
KOKORO = "audiocpp:kokoro_82m_q8_0"

CHECKPOINTS = [
    {"label": "Anima Base", "value": ANIMA, "kind": "image"},
    {"label": "Krea 2 Turbo", "value": KREA, "kind": "image"},
    {"label": "Ming Image 01 (fixture)", "value": MING, "kind": "image"},
    {
        "label": "Wan 2.2 5B",
        "value": WAN,
        "kind": "video",
        "from_prompt": True,
        "accepts": ["image"],
    },
    {
        "label": "Pixal3D (fixture)",
        "value": PIXAL,
        "kind": "3d",
        "from_prompt": False,
        "needs": ["image"],
        "accepts": ["image"],
    },
    {"label": "ACE-Step", "value": ACE, "kind": "audio", "from_prompt": True},
    {"label": "Kokoro 82M (audio.cpp)", "value": KOKORO, "kind": "audio", "from_prompt": True},
]


def _opt(template, name, label, kind, default, **extra):
    option = {
        "name": name,
        "label": label,
        "kind": kind,
        "default": default,
        "info": extra.pop("info", None),
        "advanced": extra.pop("advanced", False),
        "min": extra.pop("min", None),
        "max": extra.pop("max", None),
        "step": extra.pop("step", None),
        "choices": extra.pop("choices", []),
        "multiline": extra.pop("multiline", False),
        "targets": [{"template": template, "key": name}],
        "modes": extra.pop("modes", []),
    }
    for key in ("requires", "requires_all"):
        if key in extra:
            extra[key] = [{"template": template, **gate} for gate in extra[key]]
    option.update(extra)
    return option


def _row(key, label, kind, value, choices=None):
    row = {
        "key": key,
        "label": label,
        "kind": kind,
        "value": value,
        "sourceKind": "default",
        "sourceLabel": "Workflow",
        "sourceTitle": "Workflow",
        "sourceUrl": None,
    }
    if choices:
        row["choices"] = choices
    return row


KREA_T2I = "image_krea2_turbo_t2i_int8"
KREA_STYLE = "image_krea2_turbo_int8_image_style_reference"
ANIMA_DEPTH = "image_anima_lllite_depth_control_to_image"
MING_EDIT = "image_ming_image_01_design_image_edit"
PIXAL_T = "3d_pixal3d_multi_views"

# Installed models as GET /api/v1/models/installed lists them; one with a very
# long name to check wrapping and truncation.
INSTALLED = [
    {
        "kind": "checkpoints",
        "name": "anima-base-v1.0.safetensors",
        "display_name": "Anima Base 1.0",
        "family": "Anima",
        "path": "D:/fixture/models/checkpoints/anima-base-v1.0.safetensors",
        "size_bytes": 6_938_000_000,
        "preview_url": "/fixture-media/anima_768x1024.svg",
        "trigger_words": [],
    },
    {
        "kind": "checkpoints",
        "name": "illustrious_xl_noob_v_pred_1.1_epsilon_merge_final_fp16_pruned_with_extra_long_name.safetensors",
        "display_name": "Illustrious XL NoobAI V-Pred 1.1 Epsilon Merge Final FP16 Pruned (with an extra long name)",
        "family": "SDXL",
        "path": "D:/fixture/models/checkpoints/illustrious_xl_noob_v_pred_1.1_epsilon_merge_final_fp16_pruned_with_extra_long_name.safetensors",
        "size_bytes": 6_617_000_000,
        "preview_url": None,
        "trigger_words": [],
    },
    {
        "kind": "checkpoints",
        "name": "krea2_turbo_int8_convrot.safetensors",
        "display_name": "Krea 2 Turbo",
        "family": "Krea2",
        "path": "D:/fixture/models/checkpoints/krea2_turbo_int8_convrot.safetensors",
        "size_bytes": 12_400_000_000,
        "preview_url": "/fixture-media/krea_1024x768.svg",
        "trigger_words": [],
    },
    {
        "kind": "checkpoints",
        "name": "ming_image_01_fixture.safetensors",
        "display_name": "Ming Image 01",
        "family": "Ming",
        "path": "D:/fixture/models/checkpoints/ming_image_01_fixture.safetensors",
        "size_bytes": 9_100_000_000,
        "preview_url": None,
        "trigger_words": [],
    },
    {
        "kind": "loras",
        "name": "style.safetensors",
        "display_name": "Ink wash style",
        "family": None,
        "path": "D:/fixture/models/loras/style.safetensors",
        "size_bytes": 151_000_000,
        "preview_url": "/fixture-media/style_512x512.svg",
        "trigger_words": ["ink wash", "sumi-e"],
    },
    {
        "kind": "loras",
        "name": "anima-turbo-lora.safetensors",
        "display_name": "Anima Turbo",
        "family": None,
        "path": "D:/fixture/models/loras/anima-turbo-lora.safetensors",
        "size_bytes": 87_000_000,
        "preview_url": None,
        "trigger_words": [],
    },
    {
        "kind": "embeddings",
        "name": "easynegative.safetensors",
        "display_name": "EasyNegative",
        "family": None,
        "path": "D:/fixture/models/embeddings/easynegative.safetensors",
        "size_bytes": 25_000,
        "preview_url": "/fixture-media/neg_256x256.svg",
        "trigger_words": [],
    },
    {
        "kind": "loras",
        "name": "watercolor_style_v2.safetensors",
        "display_name": "Watercolor style v2",
        "family": None,
        "path": "D:/fixture/models/loras/watercolor_style_v2.safetensors",
        "size_bytes": 228_000_000,
        "preview_url": None,
        "trigger_words": ["watercolor", "soft wash"],
    },
]

MING_BOXES = [
    {
        "x": 0,
        "y": 0,
        "width": 896,
        "height": 1152,
        "metadata": {
            "type": "obj",
            "text": "",
            "desc": "the whole poster sheet",
            "palette": ["#F5F0E3", "#E4B23C"],
        },
    },
    {
        "x": 57,
        "y": 205,
        "width": 193,
        "height": 350,
        "metadata": {"type": "obj", "text": "", "desc": "the left arch", "palette": ["#4E86C8"]},
    },
]


def _templates(checkpoint, workflow, locale):
    workflows = [{"value": "", "label": "Automatic", "images": 0}]
    options = []
    modes, labels = ["Text to Image"], ["Text to image"]
    if checkpoint == KREA:
        modes, labels = ["Text to Image", "Image Edit"], ["Text to image", "Edit"]
        workflows += [
            {"value": KREA_T2I, "label": "Krea 2: Text to image", "images": 0},
            {"value": KREA_STYLE, "label": "Krea 2: Style reference, 1 input images", "images": 1},
        ]
        t2i = [
            _opt(KREA_T2I, "value_1", "Prompt enhance (Text to image)", "BOOLEAN", True),
            _opt(
                KREA_T2I,
                "7.max_tokens",
                "LLM max token (Prompt enhance on) (Text to image)",
                "INT",
                512,
                min=1,
                max=4096,
                requires_all=[{"key": "value_1", "value": True}],
            ),
        ]
        style = [
            _opt(KREA_STYLE, "value", "Prompt enhance (Edit)", "BOOLEAN", False),
            _opt(
                KREA_STYLE,
                "8.max_tokens",
                "LLM max token (Prompt enhance on) (Edit)",
                "INT",
                512,
                min=1,
                max=4096,
                requires=[{"key": "value", "value": True}],
            ),
        ]
        options = t2i if workflow == KREA_T2I else style if workflow == KREA_STYLE else t2i + style
    elif checkpoint == ANIMA:
        workflows += [
            {"value": "image_anima_base_t2i", "label": "Anima Base v1: Text to Image", "images": 0},
            {
                "value": ANIMA_DEPTH,
                "label": "Anima LLLite: Depth Control to Image, 1 input images",
                "images": 1,
            },
        ]
        if workflow == ANIMA_DEPTH:
            options = [
                _opt(
                    ANIMA_DEPTH, "strength", "Control strength", "FLOAT", 1, min=0, max=2, step=0.05
                ),
                _opt(ANIMA_DEPTH, "value", "Turbo mode", "BOOLEAN", True),
                _opt(
                    ANIMA_DEPTH,
                    "693.output",
                    "Output type",
                    "COMBO",
                    "depth",
                    choices=["depth", "sky_mask"],
                    node_input=True,
                ),
            ]
    elif checkpoint == MING:
        modes, labels = ["Text to Image", "Image Edit"], ["Text to image", "Edit"]
        workflows += [
            {"value": MING_EDIT, "label": "Ming: Design edit, 1 input images", "images": 1}
        ]
        if workflow == MING_EDIT:
            options = [
                _opt(
                    MING_EDIT,
                    "91.editor_state",
                    "Layout boxes",
                    "BOXES",
                    MING_BOXES,
                    canvas={"width": 896, "height": 1152},
                    info="Draw bounding boxes and set each box type, text, description, color palette.",
                ),
                _opt(
                    MING_EDIT,
                    "93.color_palette",
                    "Color palette",
                    "COLORS",
                    ["#E4B23C", "#2F5FA8", "#9E3B2E", "#8FA05A", "#F5F0E3", "#1E2A38"],
                    info="Hex color codes that steer the image's dominant colors. Up to 16 entries.",
                ),
            ]
    elif checkpoint == PIXAL:
        modes, labels = ["Image to 3D"], ["Image to 3D"]
        workflows += [
            {"value": PIXAL_T, "label": "Pixal3D: Multi views, 1 input images", "images": 1}
        ]
        options = [
            _opt(
                PIXAL_T,
                f"{node}.crop_region",
                f"Crop Image: crop region {i + 1}/4",
                "BOX",
                {"x": x, "y": 0, "width": w, "height": 2688},
                extent={"width": 6336, "height": 2688},
            )
            for i, (node, x, w) in enumerate(
                [("338", 0, 1669), ("341", 1652, 1492), ("342", 3182, 1476), ("345", 4728, 1608)]
            )
        ]
    return {
        "picked": workflow,
        "modes": modes,
        "mode_labels": labels,
        "summary": "",
        "workflows": workflows,
        "options": options,
    }


MEDIA = {
    WAN: {
        "kind": "video",
        "template": "video_wan2_2_5B_ti2v",
        "length": {"default": 121, "min": 1, "max": 241, "step": 4},
        "frame_rate": {"default": 24, "min": 1, "max": 60, "step": 1},
        "from_image": True,
        "from_prompt": True,
        "accepts": ["image"],
        "ways": [[], ["image"]],
        "inputs": ["positive", "negative", "width", "height", "steps", "cfg"],
    },
    PIXAL: {
        "kind": "3d",
        "template": PIXAL_T,
        "length": None,
        "frame_rate": None,
        "from_image": True,
        "from_prompt": False,
        "needs": ["image"],
        "accepts": ["image"],
        "ways": [["image"]],
        "inputs": [],
    },
    ACE: {
        "kind": "audio",
        "template": "audio_ace_step_1_t2a_song",
        "length": None,
        "frame_rate": None,
        "duration": {"default": 30, "min": 5, "max": 240, "step": 1},
        "from_image": False,
        "from_prompt": True,
        "ways": [[]],
        "inputs": ["positive"],
    },
}


def model_config(checkpoint, workflow, locale="en"):
    family = {
        ANIMA: "Anima",
        KREA: "Krea2",
        MING: "MingImage",
        WAN: "Wan22",
        PIXAL: "Pixal3D",
        ACE: "ACEStep",
    }.get(checkpoint, "")
    config = {
        "checkpoint": checkpoint,
        "family": family,
        "uses_cfg": True,
        "pixel_space": False,
        "is_sdxl": False,
        "is_layered": False,
        "supports_yaml_recipe": False,
        "family_flags": {},
        "performance_choices": ["Model Defaults", "Custom"],
        "selected_performance": "Model Defaults",
        "sampling": {
            "rows": [
                _row("custom_steps", "Steps", "int", 30),
                _row("cfg", "CFG", "float", 3.5),
                _row("sampler_name", "Sampler", "select", "euler", SAMPLERS),
                _row("scheduler", "Scheduler", "select", "simple", SCHEDULERS),
            ]
        },
        "templates": _templates(checkpoint, workflow, locale),
        "resolutions": ["1024x1024 (1:1)", "896x1152 (7:9)", "Custom..."],
        "recommendedResolution": "1024x1024 (1:1)",
        "recommendedSize": [1024, 1024],
        "samplers": SAMPLERS,
        "schedulers": SCHEDULERS,
        "guidance_fields": [],
        "media": MEDIA.get(checkpoint),
    }
    return config


def bootstrap(locale):
    messages = {}
    if locale != "en":
        en = json.loads((TRANSLATIONS / "en.json").read_text(encoding="utf-8"))
        other = json.loads((TRANSLATIONS / f"{locale}.json").read_text(encoding="utf-8"))
        messages = {en[key]: other[key] for key in en if key in other}
    return {
        "health": {
            "status": "ok",
            "version": "fixture",
            "comfy_revision": "fixture",
            "torch_platform": "fixture",
            "cpu": True,
            "offline": True,
            "guest": False,
            "api_enabled": False,
        },
        "locale": {
            "locale": locale,
            "locales": {
                "en": {"name": "English", "review": ""},
                "de": {"name": "Deutsch", "review": ""},
            },
            "messages": messages,
        },
        "default_image_url": "/fixture-media/welcome.svg",
        "defaults": {},
        "checkpoints": CHECKPOINTS,
        "selected_checkpoint": ANIMA,
        "loras": ["style.safetensors", "anima-turbo-lora.safetensors"],
        "embeddings": ["easynegative.safetensors"],
        "upscalers": ["4x-UltraSharp"],
        "upscaler_factors": {"4": ["4x-UltraSharp"]},
        "hires_upscalers": ["Latent"],
        "styles": ["Fooocus V2", "Cinematic"],
        "resolutions": ["1024x1024 (1:1)", "896x1152 (7:9)", "Custom..."],
    }


GALLERY = [
    {
        "path": f"D:/fixture/outputs/sample_{i}.png",
        "relative_path": f"sample_{i}.png",
        "image_url": f"/fixture-media/sample_{i}.svg",
        "thumbnail_url": f"/fixture-media/sample_{i}.svg",
        "filename": f"sample_{i}.png",
        "kind": "image",
        "width": 1024,
        "height": 1024,
        "prompt": f"fixture prompt {i}",
        "model": ANIMA,
        "seed": i,
        "duration": None,
        "recycles": True,
    }
    for i in range(1, 9)
]

CURVES = [
    {"points": [[0, 0], [0.39, 0.53], [0.74, 0.45], [1, 1]], "interpolation": "monotone_cubic"},
    {"points": [[0, 0], [0.51, 0.58], [0.70, 0.42], [1, 1]], "interpolation": "monotone_cubic"},
    {"points": [[0, 0], [0.42, 0.68], [0.65, 0.61], [1, 1]], "interpolation": "monotone_cubic"},
    {"points": [[0, 0], [1, 1]], "interpolation": "monotone_cubic"},
]


def editor_workflows():
    basic = "basic_image_color_adjustment"
    curve_options = [
        _opt(basic, f"10:{4 + i}.curve", name, "CURVE", CURVES[i], node_input=True)
        for i, name in enumerate(["RGB Master", "Red", "Green", "Blue"])
    ]
    row = {
        "prompt": False,
        "negative": False,
        "template": basic,
        "title": "Color Adjustment Blueprints Showcase",
        "tasks": ["Node Basics"],
        "images": 1,
        "installed": True,
        "missing": [],
        "model": None,
        "source": "tool",
        "mask": False,
        "options": curve_options
        + [_opt(basic, "13.value", "Preserve Luminosity", "BOOLEAN", True)],
    }
    ming = {
        **row,
        "prompt": True,
        "template": MING_EDIT,
        "title": "Ming: Design edit",
        "tasks": ["Image Edit"],
        "source": "model",
        "options": _templates(MING, MING_EDIT, "en")["options"],
    }
    return {"model": [ming], "tools": [row]}


def placeholder(name):
    """A labelled fixture placeholder, never shown as a result. A name ending
    in _<w>x<h> sets its size ("sheet_3168x1344")."""
    sized = re.search(r"_(\d+)x(\d+)$", name)
    if sized:
        width, height = int(sized.group(1)), int(sized.group(2))
    else:
        width, height = (6336, 2688) if "sheet" in name else (1024, 1024)
    hue = sum(map(ord, name)) % 360
    label = "Fixture placeholder" if "welcome" not in name else "RuinedFooocus fixture"
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"
viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="hsl({hue},25%,22%)"/>
<g stroke="hsl({hue},30%,35%)" stroke-width="{width // 400}">
{"".join(f'<line x1="{x}" y1="0" x2="{x}" y2="{height}"/>' for x in range(0, width, width // 8))}
</g><text x="50%" y="50%" fill="#ddd" font-family="sans-serif" font-size="{min(width // 28, height // 14)}"
text-anchor="middle">{label} · {name} · {width}×{height}</text></svg>""".encode()


BLOCKED = re.compile(
    r"^/api/v1/(generation/jobs$|editor/sessions/[^/]+/run|editor/sessions/[^/]+/workflow"
    r"|models/.*/(download|install)|models/tasks/download|audio-cpp/.*install|prompting/)"
)


class Handler(SimpleHTTPRequestHandler):
    locale = "en"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DIST), **kwargs)

    def log_message(self, *args):
        pass

    def _json(self, payload, status=200):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _record(self, method, path, body=None):
        with LOCK:
            LOG.append({"t": round(time.time(), 3), "method": method, "path": path, "body": body})

    def _body(self):
        size = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(size) if size else b""
        try:
            return json.loads(raw) if raw else None
        except ValueError:
            return None

    def do_GET(self):
        url = urlparse(self.path)
        query = {k: v[-1] for k, v in parse_qs(url.query, keep_blank_values=True).items()}
        path = url.path
        if path.startswith("/__fixture/"):
            return self._control(path, query)
        if path.startswith("/fixture-upload/"):
            found = UPLOADS.get(path.rsplit("/", 1)[-1])
            if not found:
                return self._json({"detail": "no such upload"}, 404)
            self.send_response(200)
            self.send_header("Content-Type", found[0])
            self.send_header("Content-Length", str(len(found[1])))
            self.end_headers()
            return self.wfile.write(found[1])
        uploaded = re.search(r"(?:/fixture/uploads/|/fixture-upload/)(u\d+)", query.get("path", ""))
        if path == "/api/v1/media/file" and uploaded:
            self.path = f"/fixture-upload/{uploaded.group(1)}"
            return self.do_GET()
        if path.startswith("/fixture-media/") or path == "/api/v1/media/file":
            name = Path(query.get("path", path)).stem
            body = placeholder(name)
            self.send_response(200)
            self.send_header("Content-Type", "image/svg+xml")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return self.wfile.write(body)
        if not path.startswith("/api/"):
            if not (DIST / path.lstrip("/")).is_file():
                self.path = "/index.html"
            return super().do_GET()
        self._record("GET", path)
        return self._api("GET", path, query, None)

    def do_POST(self):
        self._write("POST")

    def do_PUT(self):
        self._write("PUT")

    def do_DELETE(self):
        self._write("DELETE")

    def do_PATCH(self):
        self._write("PATCH")

    def _write(self, method):
        url = urlparse(self.path)
        if url.path == "/api/v1/media/upload":
            return self._upload()
        body = self._body()
        self._record(method, url.path, body)
        if BLOCKED.search(url.path):
            return self._json(
                {"detail": "Blocked by the UI fixture: nothing runs in this check."}, 403
            )
        query = {k: v[-1] for k, v in parse_qs(url.query, keep_blank_values=True).items()}
        return self._api(method, url.path, query, body)

    def _upload(self):
        """A file kept in memory and served back from /fixture-upload/<id>."""
        from email.parser import BytesParser
        from email.policy import default

        size = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(size)
        message = BytesParser(policy=default).parsebytes(
            f"Content-Type: {self.headers.get('Content-Type')}\r\n\r\n".encode() + raw
        )
        part = next((p for p in message.iter_parts() if p.get_filename()), None)
        if part is None:
            return self._json({"detail": "no file"}, 400)
        data = part.get_payload(decode=True) or b""
        upload_id = f"u{len(UPLOADS) + 1}"
        UPLOADS[upload_id] = (part.get_content_type(), data)
        self._record("POST", "/api/v1/media/upload", {"filename": part.get_filename()})
        return self._json(
            {
                "upload_id": upload_id,
                "filename": part.get_filename(),
                "path": f"D:/fixture/uploads/{upload_id}_{part.get_filename()}",
                "url": f"/fixture-upload/{upload_id}",
            }
        )

    def _control(self, path, query):
        if path == "/__fixture/set":
            for key, value in query.items():
                if key in ("route_delay", "config_delay"):
                    STATE[key] = int(value)
                elif key == "route_fail":
                    STATE[key] = value in ("1", "true")
                else:
                    STATE[key] = value
            return self._json(STATE)
        if path == "/__fixture/reset":
            STATE.update(
                route_delay=0, route_fail=False, route_unresolved="", config_fail="", config_delay=0
            )
            with LOCK:
                LOG.clear()
            return self._json(STATE)
        if path == "/__fixture/log":
            with LOCK:
                live = [e for e in LOG if BLOCKED.search(e["path"]) and e["method"] != "GET"]
                return self._json({"live": len(live), "log": LOG[-200:]})
        return self._json({}, 404)

    def _api(self, method, path, query, body):
        if path == "/api/v1/auth/me":
            return self._json({"authenticated": True, "login_required": False})
        if path == "/api/v1/bootstrap":
            return self._json(bootstrap(self.locale))
        if path == "/api/v1/generation/model-config":
            workflow = query.get("workflow", "")
            if STATE["config_delay"]:
                time.sleep(STATE["config_delay"] / 1000)
            if STATE["config_fail"] and STATE["config_fail"] == workflow:
                return self._json({"detail": "Fixture: model settings failed"}, 500)
            return self._json(model_config(query.get("checkpoint", ANIMA), workflow))
        if path == "/api/v1/generation/model-overrides":
            config = model_config(body.get("checkpoint", ANIMA), body.get("workflow", ""))
            for row in config["sampling"]["rows"]:
                if row["key"] == body.get("field"):
                    row["value"] = body.get("value")
                    row["sourceKind"] = "override"
            return self._json(config)
        if path == "/api/v1/generation/route":
            if STATE["route_delay"]:
                time.sleep(STATE["route_delay"] / 1000)
            if STATE["route_fail"]:
                return self._json({"detail": "Fixture: route lookup failed"}, 500)
            checkpoint = (body or {}).get("checkpoint")
            with_image = bool(
                (body or {}).get("reference_images") or (body or {}).get("img2img_image")
            )
            if STATE["route_unresolved"] and not with_image:
                # HTTP 200 without a template until a source is added.
                return self._json(
                    {"template": None, "mode": None, "reason": STATE["route_unresolved"]}
                )
            if checkpoint == KREA:
                template, mode = (KREA_STYLE, "Edit") if with_image else (KREA_T2I, "Text to image")
                return self._json({"template": template, "mode": mode, "reason": None})
            return self._json({"template": None, "mode": None, "reason": "one workflow"})
        if path == "/api/v1/generation/jobs":
            return self._json({"jobs": []})
        if path == "/api/v1/editor/workflows":
            return self._json(editor_workflows())
        if path == "/api/v1/editor/sessions" and method == "POST":
            return self._json(
                {
                    "session_id": "fixture-session",
                    "snapshot": {
                        "current_url": "/fixture-media/source.svg",
                        "current_path": "D:/fixture/source.png",
                        "width": 1024,
                        "height": 1024,
                        "can_undo": False,
                        "can_redo": False,
                        "history": [],
                    },
                }
            )
        if path == "/api/v1/access/tools":
            return self._json({"tools": [], "api_running": True, "mcp_enabled": False, "keys": 1})
        if path.startswith("/api/v1/access"):
            now = time.time()
            if path == "/api/v1/access/api-keys" and method == "POST":
                return self._json({"id": "k2", "key": "rf-fixture-key-shown-once", "state": ACCESS})
            ACCESS["connections"][0]["last_seen"] = now
            return self._json(ACCESS)
        if path == "/api/v1/changelog":
            log = ROOT / "update_log.md"
            text = log.read_text(encoding="utf-8")[: 32 * 1024] if log.is_file() else ""
            return self._json({"markdown": text})
        if path == "/api/v1/editor/media-workflows":
            # The audio list is a reply captured from the real backend (tests use it too).
            if query.get("kind") == "audio":
                captured = (
                    ROOT
                    / "frontend/src/lib/__tests__/fixtures/editor-audio-workflows-untargeted.json"
                )
                return self._json(json.loads(captured.read_text(encoding="utf-8")))
            return self._json({"workflows": []})
        if path == "/api/v1/gallery/folders":
            return self._json({"folders": [{"label": "Outputs", "path": "D:/fixture/outputs"}]})
        if path == "/api/v1/gallery":
            q = query.get("q", "").casefold()
            rows = [g for g in GALLERY if q in (g["prompt"] + g["filename"]).casefold()]
            return self._json(
                {
                    "items": rows,
                    "total": len(rows),
                    "page": 1,
                    "pages": 1,
                    "page_size": 48,
                    "outputs_root": "D:/fixture/outputs",
                }
            )
        if path.startswith("/api/v1/chat/models"):
            return self._json({"models": [], "loaded": None})
        if path.startswith("/api/v1/chat/assistants"):
            return self._json({"assistants": []})
        if path.startswith("/api/v1/models/tasks"):
            return self._json({"tasks": [], "groups": []})
        if path.startswith("/api/v1/models/downloads"):
            return self._json({"downloads": []})
        if path == "/api/v1/models/installed":
            q = query.get("q", "").casefold()
            kind = query.get("kind", "all")
            rows = [
                r
                for r in INSTALLED
                if q in r["display_name"].casefold() and kind in ("all", r["kind"])
            ]
            return self._json({"items": rows})
        if path.startswith("/api/v1/models/catalogue"):
            return self._json({"items": []})
        if path.startswith("/api/v1/models/popular"):
            return self._json({"items": []})
        if path == "/api/v1/settings":
            SETTINGS["values"].update((body or {}).get("values") or {})
            return self._json(SETTINGS)
        if path == "/api/v1/settings/paths":
            return self._json(PATHS)
        if path == "/api/v1/hardware":
            return self._json(HARDWARE)
        if path == "/api/v1/maintenance/cache-stats":
            return self._json({"roots": ["D:/fixture/cache"], "categories": []})
        if path == "/api/v1/models/library":
            return self._json(
                {
                    "scan": {"running": False},
                    "result": None,
                    "outdated": False,
                    "quarantine": [],
                }
            )
        return self._json({})


# Settings as the real backend reports them: the fields the page reads.
SETTINGS = {
    "active_profile": "default",
    "next_launch_profile": "default",
    "profiles": ["default", "fixture"],
    "values": {"theme": "dark", "ui_language": "auto", "startup_port": 7860},
    "locales": [
        {"code": "auto", "name": "Auto (system language)"},
        {"code": "en", "name": "English"},
        {"code": "de", "name": "Deutsch"},
    ],
    "compute_choices": {"image_attention": ["Auto"]},
    "compute_fields": {},
    "rag_embedding_choices": [],
    "rag_embedding_auto": None,
    "reasoning_choices": {
        "chat_mode": ["Auto"],
        "chat_effort": ["Auto", "Low", "Medium", "High"],
        "rewrite_mode": ["Auto"],
        "rewrite_effort": ["Auto", "Low", "Medium", "High"],
    },
}
PATHS = {
    "app_root": "D:/fixture",
    "data_root": "D:/fixture",
    "folders": [],
    "archive_folders": [],
}
HARDWARE = {
    "os_label": "Fixture OS",
    "adapters": [],
    "runtimes": {"torch": "fixture", "kind": "cpu"},
    "torch_platform": "cpu",
    "native_update_channel": "stable",
    "native_sources": {"repos": []},
    "reinstall_torch_pending": False,
    "support_matrix": {
        "groups": [
            {
                "id": "image",
                "title": "Image generation",
                "rows": [
                    {
                        "id": "image:auto",
                        "label": "Automatic (recommended)",
                        "runtimeLabel": "ComfyUI / PyTorch",
                        "detail": "Uses your detected GPU automatically",
                        "status": "installed",
                        "statusLabel": "Ready",
                        "isMain": True,
                        "canSetMain": True,
                        "canInstall": False,
                    }
                ],
            }
        ],
        "cpuForced": False,
    },
}

_T = time.time()
# Settings -> API & Security as the real backend reports it.
ACCESS = {
    "require_login": True,
    "desktop_lock": False,
    "login_ready": True,
    "blocked_ips": ["192.168.1.77"],
    "accounts": [
        {
            "username": "john",
            "role": "owner",
            "blocked": False,
            "created": _T - 9e5,
            "last_login": _T - 600,
            "last_ip": "192.168.1.20",
        },
        {
            "username": "living-room-tv",
            "role": "guest",
            "blocked": False,
            "created": _T - 4e5,
            "last_login": _T - 7200,
            "last_ip": "192.168.1.31",
        },
        {
            "username": "old-laptop",
            "role": "owner",
            "blocked": True,
            "created": _T - 3e6,
            "last_login": None,
            "last_ip": None,
        },
    ],
    "api_keys": [
        {
            "id": "k1",
            "name": "Open WebUI",
            "hint": "rf-AbC1…x9Z2",
            "created": _T - 8e5,
            "last_used": _T - 90,
            "last_ip": "127.0.0.1",
            "uses": 412,
        },
    ],
    "connections": [
        {
            "ip": "127.0.0.1",
            "who": "Desktop app",
            "kind": "desktop",
            "first_seen": _T - 800,
            "last_seen": _T,
            "requests": 310,
            "agent": "Tauri",
        },
        {
            "ip": "192.168.1.20",
            "who": "john",
            "kind": "account",
            "first_seen": _T - 700,
            "last_seen": _T - 30,
            "requests": 54,
            "agent": "Firefox",
        },
        {
            "ip": "127.0.0.1",
            "who": "API client",
            "kind": "api",
            "first_seen": _T - 400,
            "last_seen": _T - 90,
            "requests": 12,
            "agent": "python-httpx",
        },
        {
            "ip": "192.168.1.52",
            "who": "MCP client",
            "kind": "mcp",
            "first_seen": _T - 300,
            "last_seen": _T - 200,
            "requests": 5,
            "agent": "claude-desktop",
        },
    ],
    "sessions": [
        {
            "id": "a1b2c3d4e5f6",
            "user": "john",
            "role": "owner",
            "ip": "192.168.1.20",
            "agent": "Firefox",
            "created": _T - 600,
            "last_seen": _T - 30,
        },
    ],
    "live_sockets": 2,
    "live": [
        {
            "who": "Desktop app",
            "kind": "desktop",
            "ip": "127.0.0.1",
            "agent": "Tauri",
            "since": _T - 800,
        },
        {
            "who": "john",
            "kind": "account",
            "ip": "192.168.1.20",
            "agent": "Firefox",
            "since": _T - 600,
        },
    ],
    "lan_addresses": ["192.168.1.10"],
    "running": {
        "api": True,
        "mcp": False,
        "listen": "0.0.0.0",
        "port": 7890,
        "legacy_login": False,
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7890)
    parser.add_argument("--locale", default="en")
    args = parser.parse_args()
    if not (DIST / "index.html").is_file():
        raise SystemExit("Build the frontend first (frontend: npm run build).")
    Handler.locale = args.locale
    mimetypes.add_type("application/javascript", ".js")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"UI fixture server on http://127.0.0.1:{args.port} (nothing runs)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
