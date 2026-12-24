"""Shared request profiles for native and embedded llama.cpp clients."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from functools import lru_cache
import math
from pathlib import Path
import shlex

from ruinedfooocus.features.models.model_registry import load_registry, RegistryError
from ruinedfooocus.core.paths import resource_path

COMPACT_CANDIDATE = "LFM2.5-1.2B-Instruct-Q8_0.gguf"
COMPACT_SHA256 = "f6b981dcb86917fa463f78a362320bd5e2dc45445df147287eedb85e5a30d26a"
COMPACT_TEMPLATE_SHA256 = "ba551d58630afa3190b1be3602e28301f3d2e9bbac978dfc49d6d825171648b6"
COMPACT_TEMPLATE = "lfm25-instruct-publisher.jinja"
QWEN3_CANDIDATE = "Qwen3-1.7B-Q8_0.gguf"
QWEN3_SHA256 = "061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a"


@dataclass(frozen=True)
class ChatLoadProfile:
    settings: dict
    native_defaults: tuple = ()
    candidate: bool = False
    template_path: Path | None = None
    template: str | None = None
    template_sha256: str | None = None
    batch: int | None = None
    microbatch: int | None = None

    @property
    def identity(self):
        return (self.template_sha256, self.batch, self.microbatch)


def chat_load_profile(artifact, values):
    """Resolve load defaults only from an already content-verified annotation.

    Callers obtain artifact through verified_local_artifact; catalogue membership
    or a same-named missing/custom file must never supply this argument. Template
    correction is independent of the publisher-sampling preference. Saved values
    (including zero/None) and explicit native CLI remain authoritative.
    """
    settings = deepcopy(values)
    native = (
        tuple(native_load_defaults(artifact)) if values.get("llm_use_model_defaults", True) else ()
    )
    if (
        artifact is not None
        and artifact.get("id") == "existing:llm/" + QWEN3_CANDIDATE
        and artifact.get("profile_id") == "language:qwen3_1_7b"
        and artifact.get("artifact", {}).get("bytes") == 1834426016
        and artifact.get("artifact", {}).get("sha256") == QWEN3_SHA256
    ):
        settings.setdefault("llm_n_ctx", 2048)
        settings.setdefault("llm_n_predict", 256)
        # Use the verified artifact's own publisher template. The initialized
        # client binds reasoning controls to those actual template bytes.
        return ChatLoadProfile(
            settings,
            native + ("--batch-size", "256", "--ubatch-size", "128"),
            candidate=True,
            batch=256,
            microbatch=128,
        )
    if (
        artifact is not None
        and artifact.get("profile_id") == "language:inkling_2_mini"
        and values.get("llm_use_model_defaults", True)
        and str(settings.get("llm_kv_cache_type", "Auto") or "Auto") == "Auto"
    ):
        # Inkling 2 Mini is a 26.4B looped MoE with 5:1 SWA; q8_0 KV cache (which
        # also enables Flash Attention) keeps 128k context comfortably on 24 GB GPUs.
        settings["llm_kv_cache_type"] = "q8_0"
    if not (
        artifact is not None
        and artifact.get("id") == "existing:llm/" + COMPACT_CANDIDATE
        and artifact.get("profile_id") == "language:lfm25_1_2b"
        and artifact.get("artifact", {}).get("bytes") == 1246253888
        and artifact.get("artifact", {}).get("sha256") == COMPACT_SHA256
    ):
        return ChatLoadProfile(settings, native)
    settings.setdefault("llm_n_ctx", 2048)
    settings.setdefault("llm_n_predict", 256)
    native += ("--batch-size", "256", "--ubatch-size", "128")
    flags = {
        token.partition("=")[0] for token in shlex.split(settings.get("llama_server_args", ""))
    }
    custom_template = settings.get("llm_runtime", "llama.cpp") == "llama.cpp" and any(
        flag in ("--chat-template", "--chat-template-file", "--no-jinja") for flag in flags
    )
    if custom_template:
        return ChatLoadProfile(settings, native, candidate=True, batch=256, microbatch=128)
    path = resource_path("chat_templates", COMPACT_TEMPLATE)
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != COMPACT_TEMPLATE_SHA256:
        raise ValueError(
            "The bundled LFM2.5 publisher template has changed; restore the shipped resource."
        )
    return ChatLoadProfile(
        settings,
        native + ("--chat-template-file", str(path)),
        candidate=True,
        template_path=path,
        template=payload.decode("utf-8"),
        template_sha256=COMPACT_TEMPLATE_SHA256,
        batch=256,
        microbatch=128,
    )


def configure_embedded_profile(params, profile):
    """Apply the same verified load plan to the installed embedded binding."""
    if profile.candidate:
        params.n_batch = profile.batch
        params.n_ubatch = profile.microbatch
        if profile.template is not None:
            params.chat_template = profile.template


SAMPLERS = {
    "temperature": (0, None),
    "top_p": (0, 1),
    "top_k": (0, None),
    "min_p": (0, 1),
    "typical_p": (0, 1),
    "top_n_sigma": (None, None),
    "repeat_penalty": (0, None),
    "repeat_last_n": (-1, None),
    "presence_penalty": (None, None),
    "frequency_penalty": (None, None),
    "dry_multiplier": (0, None),
    "dry_base": (0, None),
    "dry_allowed_length": (0, None),
    "dry_penalty_last_n": (-1, None),
    "xtc_probability": (0, 1),
    "xtc_threshold": (0, 1),
    "dynatemp_range": (0, None),
    "dynatemp_exp": (0, None),
}
_INT_SAMPLERS = frozenset({"top_k", "repeat_last_n", "dry_allowed_length", "dry_penalty_last_n"})
CLI_SAMPLERS = {
    "--temp": "temperature",
    "--typical": "typical_p",
    "--top-nsigma": "top_n_sigma",
    **{"--" + key.replace("_", "-"): key for key in SAMPLERS},
}


def validate_sampling(values):
    if not isinstance(values, Mapping):
        raise ValueError("Chat sampling overrides must be an object.")
    result = {}
    for name, value in values.items():
        if name not in SAMPLERS:
            raise ValueError(f"Unsupported Chat sampling option: {name}")
        low, high = SAMPLERS[name]
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or (low is not None and value < low)
            or (high is not None and value > high)
            or (name == "top_k" and type(value) is not int)
            or (name in _INT_SAMPLERS and not float(value).is_integer())
        ):
            raise ValueError(f"Invalid Chat sampling value: {name}")
        if name in _INT_SAMPLERS and type(value) is float:
            value = int(value)
        result[name] = value
    return result


def cli_sampling(arguments):
    tokens = shlex.split(arguments or "")
    result = {}
    for index, token in enumerate(tokens):
        flag, separator, value = token.partition("=")
        name = CLI_SAMPLERS.get(flag)
        if name:
            value = value if separator else tokens[index + 1] if index + 1 < len(tokens) else ""
            try:
                result[name] = int(value) if name in _INT_SAMPLERS else float(value)
            except ValueError:
                raise ValueError(f"{flag} requires a numeric value.") from None
    return validate_sampling(result)


def profile_for(artifact):
    try:
        return (
            (load_registry().profile(artifact["profile_id"]) or {}) if artifact is not None else {}
        )
    except RegistryError:
        return {}


def native_load_defaults(artifact):
    # LFM3 runs with its template thinking off (see is_lfm3) and a zero native
    # reasoning budget. Explicit server arguments follow and override this.
    return (
        ["--reasoning-budget", "0"]
        if artifact is not None
        and artifact["profile_id"] in ("language:lfm3_1_7b", "language:atomic_lfm3_1_7b_uncensored")
        else []
    )


def reasoning_kwargs(profile, effort):
    if effort is None:
        return {}
    if not isinstance(effort, str):
        raise ValueError("Choose a listed reasoning effort.")
    thinking = profile.get("capabilities", {}).get("thinking", {})
    control = thinking.get("control") or {}
    if "reasoning_effort" in control:
        allowed = thinking.get("allowed", ("low", "medium", "high"))
        if effort.lower() not in allowed:
            raise ValueError(f"This model supports reasoning effort: {', '.join(allowed)}.")
        return {"reasoning_effort": effort.lower()}
    if "enable_thinking" in control:
        return {"enable_thinking": False if is_lfm3(profile) else effort.lower() != "low"}
    return {}


def is_lfm3(profile):
    """LFM3 templates open a think block by default. With the zero native budget the
    model can close it mid-answer and repeat itself, so Chat keeps thinking off."""
    return profile.get("identity", {}).get("gguf_architecture") == "lfm3"


def validate_reasoning_request(values):
    """Keep enabled state separate from the model's optional effort levels."""
    if not isinstance(values, Mapping) or set(values) - {"mode", "effort"}:
        raise ValueError("Reasoning must contain mode and optional effort.")
    mode, effort = values.get("mode", "Auto"), values.get("effort", "Auto")
    if mode not in ("Auto", "Off", "On"):
        raise ValueError("Choose reasoning Auto, Off or On.")
    if effort not in ("Auto", "Minimal", "Low", "Medium", "High", "Xhigh", "Max"):
        raise ValueError("Choose a listed reasoning effort or Auto.")
    return {"mode": mode, "effort": effort}


def _template_variables(template):
    from jinja2 import Environment, meta
    from jinja2.ext import Extension

    class _GenerationExtension(Extension):
        """Accept HuggingFace {% generation %}...{% endgeneration %} template tags."""

        tags = {"generation"}

        def parse(self, parser):
            next(parser.stream)
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return body

    return meta.find_undeclared_variables(
        Environment(extensions=[_GenerationExtension]).parse(template)
    )


THINKING_KEYS = ("enable_thinking", "reasoning_effort")
EFFORT_ORDER = ("minimal", "low", "medium", "high", "xhigh", "max")


def _render_template(template, **kwargs):
    from jinja2.ext import Extension, loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class _GenerationExtension(Extension):
        tags = {"generation"}

        def parse(self, parser):
            next(parser.stream)
            return parser.parse_statements(("name:endgeneration",), drop_needle=True)

    def raise_exception(message):
        raise ValueError(message)

    environment = ImmutableSandboxedEnvironment(
        extensions=[_GenerationExtension, loopcontrols], trim_blocks=True, lstrip_blocks=True
    )
    environment.globals.update(raise_exception=raise_exception, strftime_now=lambda f: "")
    return environment.from_string(template).render(
        messages=[{"role": "user", "content": "Hi"}],
        add_generation_prompt=True,
        bos_token="",
        eos_token="",
        **kwargs,
    )


@lru_cache(maxsize=32)
def template_reasoning_choices(template):
    """What a model's own chat template accepts for thinking, found by rendering it.

    Templates differ: gpt-oss takes low/medium/high, Qwen 3.8 low/medium/xhigh,
    Qwen4 off/low/high/xhigh, Inkling none..max, Gemma only an on/off flag. A value
    counts when the template names it, renders with it and the prompt changes.
    Returns {"Off": kwargs, "On": kwargs, "Low": kwargs, ...}; empty without control.
    """

    def render(**kwargs):
        # llama-server passes enable_thinking=true unless a request sets it, so a
        # choice is tested as the server renders it (Qwen4 refuses effort "off"
        # beside it: its Off is enable_thinking=false).
        try:
            return _render_template(template, **{"enable_thinking": True, **kwargs})
        except Exception:
            return None

    named = {
        value
        for value in (*EFFORT_ORDER, "none", "off")
        if f"'{value}'" in template or f'"{value}"' in template
    }
    choices = {}
    if "reasoning_effort" in template:
        candidates = [value for value in EFFORT_ORDER if value in named]
        if len(candidates) < 2:
            # Free text (gpt-oss writes "Reasoning: <effort>" and names only its
            # default): the low/medium/high such templates are trained on.
            candidates = ["low", "medium", "high"]
        efforts = {value: render(reasoning_effort=value) for value in candidates}
        efforts = {value: text for value, text in efforts.items() if text is not None}
        if len(set(efforts.values())) > 1:
            choices.update((value.title(), {"reasoning_effort": value}) for value in efforts)
            on = efforts[max(efforts, key=EFFORT_ORDER.index)]
            for off in ("none", "off"):
                text = off in named and render(reasoning_effort=off)
                if text and text != on:
                    choices["Off"] = {"reasoning_effort": off}
                    break
    if "enable_thinking" in template:
        on, off = render(enable_thinking=True), render(enable_thinking=False)
        if on and off and on != off:
            choices["On"] = {"enable_thinking": True}
            choices.setdefault("Off", {"enable_thinking": False})
    return choices


def chat_reasoning(choices, level):
    """The template kwargs for Chat's Low/Medium/High: the named effort, else the
    nearest one the template takes; with only an on/off switch, Low is Off."""
    level = str(level or "").lower()
    if level not in ("low", "medium", "high"):
        return None
    efforts = [value for value in EFFORT_ORDER if value.title() in choices]
    if efforts:
        wanted = EFFORT_ORDER.index(level)
        best = min(
            efforts,
            key=lambda value: (abs(EFFORT_ORDER.index(value) - wanted), -EFFORT_ORDER.index(value)),
        )
        return dict(choices[best.title()])
    if level == "low" and "Off" in choices:
        return dict(choices["Off"])
    if level != "low" and "On" in choices:
        return dict(choices["On"])
    return None


def level_kwargs(capability, level):
    """Template kwargs for Chat's Low/Medium/High on any loaded model, or None."""
    control = (capability or {}).get("control")
    if control == "template":
        return chat_reasoning(capability["choices"], level)
    if control == "reasoning_effort":
        choices = {effort: {"reasoning_effort": effort.lower()} for effort in capability["efforts"]}
        if "Off" in capability["modes"]:
            choices["Off"] = {"reasoning_effort": "none"}
        return chat_reasoning(choices, level)
    if control == "enable_thinking":
        return chat_reasoning(
            {"Off": {"enable_thinking": False}, "On": {"enable_thinking": True}}, level
        )
    return None


def least_thinking(capability):
    """The model's own off switch, else its lowest effort, else nothing. A fixed
    enable_thinking=False + reasoning_effort=low broke Qwen4's template, which
    rejects that pair as conflicting."""
    capability = capability or {}
    if capability.get("control") == "template":
        choices = capability["choices"]
        return dict(choices.get("Off") or chat_reasoning(choices, "low") or {})
    if "Off" in capability.get("modes", ()):
        return controlled_reasoning_kwargs(capability, {"mode": "Off", "effort": "Auto"})
    return level_kwargs(capability, "low") or {}


def _template_reasoning(result, values, template):
    """Reasoning controls read from an unprofiled model's own chat template."""
    if values.get("llm_runtime", "llama.cpp") == "llama.cpp":
        flags = {
            token.partition("=")[0] for token in shlex.split(values.get("llama_server_args", ""))
        }
        if any(
            flag.startswith(("--chat-template", "--reasoning")) or flag in ("--no-jinja", "-rea")
            for flag in flags
        ):
            return {
                **result,
                "reason": "Custom template or server reasoning arguments control this load.",
            }
    choices = template_reasoning_choices(template)
    if not choices:
        return {**result, "reason": "This model's chat template has no thinking control."}
    efforts = tuple(value.title() for value in EFFORT_ORDER if value.title() in choices)
    return {
        **result,
        "modes": tuple(mode for mode in ("Auto", "Off", "On") if mode == "Auto" or mode in choices)
        + (("On",) if efforts and "On" not in choices else ()),
        "efforts": efforts,
        "control": "template",
        "choices": choices,
        "reason": "Read from the model's own chat template.",
    }


def initialized_reasoning(
    artifact, values, template, *, initialized=False, initialized_runtime=None
):
    """Advertise only controls present in this verified, initialized template.

    The loader supplies embedded GGUF template bytes after successful backend
    initialization. A custom native template/global reasoning switch invalidates
    that binding. Parsing a template proves transport support, not model quality.
    """
    result = {
        "modes": ("Auto",),
        "efforts": (),
        "control": None,
        "reason": "Load a verified model to configure reasoning.",
        "template_sha256": None,
    }
    if not initialized or not isinstance(template, str) or not template:
        return result
    result["template_sha256"] = hashlib.sha256(template.encode("utf-8")).hexdigest()
    if artifact is None or not artifact.get("artifact", {}).get("sha256"):
        # A model RF has no profile for: its own chat template decides.
        return _template_reasoning(result, values, template)
    if values.get("llm_runtime", "llama.cpp") == "llama.cpp":
        flags = {
            token.partition("=")[0] for token in shlex.split(values.get("llama_server_args", ""))
        }
        if any(
            flag.startswith(("--chat-template", "--reasoning")) or flag in ("--no-jinja", "-rea")
            for flag in flags
        ):
            return {
                **result,
                "reason": "Custom template or server reasoning arguments control this load. Remove them and reload to use these controls.",
            }
    from ruinedfooocus.features.models.model_capabilities import (
        configured_runtime,
        task_eligibility,
    )

    runtime = initialized_runtime or configured_runtime(values.get("llm_runtime", "llama.cpp"))
    decision = task_eligibility(artifact, runtime)
    if decision.status != "source_supported":
        return {
            **result,
            "reason": "Reasoning controls are not established for this initialized runtime build.",
        }
    profile = profile_for(artifact)
    if is_lfm3(profile):
        return {
            **result,
            "reason": "LFM3 answers with its template thinking off and a zero native reasoning budget, so it has no reasoning switch.",
        }
    from jinja2 import TemplateError

    try:
        variables = _template_variables(template)
    except TemplateError:
        return {
            **result,
            "reason": "The initialized template's reasoning controls could not be inspected.",
        }
    thinking = profile.get("capabilities", {}).get("thinking", {})
    control = thinking.get("control") or {}
    if "enable_thinking" in control and "enable_thinking" in variables:
        return {
            **result,
            "modes": ("Auto", "Off", "On"),
            "control": "enable_thinking",
            "reason": "Auto keeps the template default; Off/On sends its thinking flag. No graded effort is established.",
        }
    if "reasoning_effort" in control and "reasoning_effort" in variables:
        allowed = tuple(thinking.get("allowed", ()))
        efforts = tuple(
            value.title()
            for value in allowed
            if value in ("minimal", "low", "medium", "high", "xhigh", "max")
        )
        if efforts:
            if "none" in allowed:
                return {
                    **result,
                    "modes": ("Auto", "Off", "On"),
                    "efforts": efforts,
                    "control": "reasoning_effort",
                    "reason": "Auto keeps the template default; Off sends reasoning_effort=none; On sends the selected effort.",
                }
            return {
                **result,
                "modes": ("Auto", "On"),
                "efforts": efforts,
                "control": "reasoning_effort",
                "reason": "This model exposes reasoning effort. Low is not Off; no off switch is established.",
            }
    return {
        **result,
        "reason": "This initialized model/template has no established reasoning control.",
    }


def controlled_reasoning_kwargs(capability, values):
    request = validate_reasoning_request(values)
    mode, effort = request["mode"], request["effort"]
    if mode == "Auto" and effort == "Auto":
        return {}
    if capability["control"] is None:
        raise ValueError(capability["reason"])
    if mode not in capability["modes"]:
        raise ValueError("This model has no established reasoning off switch.")
    if effort != "Auto" and (effort not in capability["efforts"] or mode == "Off"):
        raise ValueError("This model/mode does not support that reasoning effort.")
    if capability["control"] == "template":
        choices = capability["choices"]
        if mode == "Off":
            return dict(choices["Off"])
        if effort != "Auto":
            return dict(choices[effort.title()])
        return dict(choices.get("On", {})) if mode == "On" else {}
    if capability["control"] == "enable_thinking":
        return {} if mode == "Auto" else {"enable_thinking": mode == "On"}
    if mode == "Off":
        return {"reasoning_effort": "none"}
    return {} if effort == "Auto" else {"reasoning_effort": effort.lower()}


# Below this, a model reads the tool instructions as a script: MiniCPM-V 1B called
# the image tool for "why is the sky blue?" and wrote unusable calls for real image
# requests, while LFM3 1.7B and larger chose correctly. Its tool prompt also costs
# more than such a model's whole answer.
MIN_TOOL_PARAMETERS = 1_500_000_000


@lru_cache(maxsize=64)
def _parameter_count(path, signature):
    from ruinedfooocus.features.models.gguf_metadata import read_gguf_header

    try:
        header, _architecture = read_gguf_header(path)
        return sum(
            math.prod(tensor["shape"]) for name, tensor in header.items() if name != "__metadata__"
        )
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def model_parameters(path):
    """Total weights in a GGUF file (its first part for a split model), or None."""
    from ruinedfooocus.features.models.model_identity import file_signature

    if not path:
        return None
    try:
        return _parameter_count(str(Path(path).resolve()), tuple(file_signature(path)))
    except (OSError, ValueError, TypeError, KeyError):
        return None


def initialized_image_tools(
    artifact,
    values,
    template,
    *,
    initialized=False,
    resources=(),
    vision=False,
    initialized_runtime=None,
    parameters=None,
):
    """Bind tool transport to a loaded runtime, exact template and file identities.

    This is source/template transport evidence, never behavior or image quality
    qualification. Explicit custom templates remain authoritative but unbound.
    """
    result = {
        "available": False,
        "binding": None,
        "template_sha256": None,
        "vision": False,
        "behavior_qualified": False,
        "reason": "Load a source-compatible model with its tool template first.",
    }
    if not initialized or not resources or not isinstance(template, str) or not template:
        return result
    if parameters and parameters < MIN_TOOL_PARAMETERS:
        return {
            **result,
            "too_small": True,
            "reason": (
                f"Too small for image tools ({parameters / 1e9:.1f}B weights): models under "
                f"{MIN_TOOL_PARAMETERS / 1e9:.1f}B call them unreliably. Chat still answers "
                "in text; use a larger model to make or edit pictures from Chat."
            ),
        }
    if artifact is None or not artifact.get("artifact", {}).get("sha256"):
        # A model RF has no profile for: its own chat template decides.
        return _template_image_tools(result, values, template, resources, vision)
    result["template_sha256"] = hashlib.sha256(template.encode("utf-8")).hexdigest()
    if values.get("llm_runtime", "llama.cpp") == "llama.cpp":
        flags = {
            token.partition("=")[0] for token in shlex.split(values.get("llama_server_args", ""))
        }
        if any(flag.startswith("--chat-template") or flag == "--no-jinja" for flag in flags):
            return {
                **result,
                "reason": "The explicit native template controls this load; image tools are not bound to it.",
            }
    from ruinedfooocus.features.models.model_capabilities import (
        configured_runtime,
        task_eligibility,
    )
    from jinja2 import TemplateError

    runtime = initialized_runtime or configured_runtime(values.get("llm_runtime", "llama.cpp"))
    # Only a build known not to run this model blocks its tools: an unaudited (newer)
    # llama.cpp build still applies the model's template, which decides below. An
    # exact audited build used to be required, so every update took tools away.
    if task_eligibility(artifact, runtime).status == "unsupported":
        return {
            **result,
            "reason": "This runtime build does not run this model.",
        }
    if profile_for(artifact).get("capabilities", {}).get("tools") is False:
        return {**result, "reason": "This model's profile says it does not call tools."}
    try:
        variables = _template_variables(template)
    except TemplateError:
        return {**result, "reason": "The initialized tool template could not be inspected."}
    if "tools" not in variables or "tool_calls" not in template:
        return {**result, "reason": "The initialized template does not expose tool calls."}
    identity = {
        "runtime": (runtime.name, runtime.build, runtime.package, runtime.origin),
        "artifact": artifact["artifact"]["sha256"],
        "template": result["template_sha256"],
        "resources": resources,
        "vision": bool(vision),
    }
    return {
        **result,
        "available": True,
        "binding": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
        "vision": bool(
            vision
            and len(resources) > 1
            and task_eligibility(artifact, runtime, "image").status == "source_supported"
        ),
        "reason": "Initialized source/template tool transport; model behavior and image quality remain unqualified.",
    }


@lru_cache(maxsize=256)
def _embedded_reasoning_template(path, signature):
    # The header reader skips the vocabulary; gguf's GGUFReader builds every token
    # (about 13 s for a 250k vocabulary, on each start for each listed model).
    from ruinedfooocus.features.models.gguf_metadata import read_scalar_strings

    try:
        found = read_scalar_strings(path, {"tokenizer.chat_template"}, max_string_bytes=1024 * 1024)
    except (OSError, ValueError):
        return ""
    template = found.get("tokenizer.chat_template", "")
    return template if isinstance(template, str) else ""


def _template_image_tools(result, values, template, resources, vision):
    """Tools for any loaded model whose own chat template takes tools and writes tool
    calls (Qwen, Gemma, Mistral, GPT-OSS and others), bound to the exact files and
    template loaded; a custom --chat-template keeps them off, as for known models."""
    from jinja2 import TemplateError

    result = dict(result, template_sha256=hashlib.sha256(template.encode("utf-8")).hexdigest())
    if values.get("llm_runtime", "llama.cpp") == "llama.cpp":
        flags = {
            token.partition("=")[0] for token in shlex.split(values.get("llama_server_args", ""))
        }
        if any(flag.startswith("--chat-template") or flag == "--no-jinja" for flag in flags):
            return {
                **result,
                "reason": "The explicit native template controls this load; image tools are not bound to it.",
            }
    try:
        variables = _template_variables(template)
    except TemplateError:
        return {**result, "reason": "The model's chat template could not be inspected."}
    if "tools" not in variables or "tool_calls" not in template:
        return {**result, "reason": "This model's chat template does not take tool calls."}
    identity = {
        "files": resources,
        "template": result["template_sha256"],
        "vision": bool(vision),
    }
    return {
        **result,
        "available": True,
        "binding": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
        "vision": bool(vision),
        "reason": "Read from the model's own chat template.",
    }


def embedded_reasoning_template(path):
    """Read GGUF metadata only, without importing a tensor/device runtime."""
    from ruinedfooocus.features.models.model_identity import file_signature

    try:
        signature = tuple(file_signature(path))
        template = _embedded_reasoning_template(str(Path(path).resolve()), signature)
        return template if signature == tuple(file_signature(path)) else ""
    except (OSError, ValueError, TypeError, KeyError):
        return ""


def publisher_sampling(profile, template):
    publisher = profile.get("publisher_settings", {})
    config = publisher.get("generation_config", {})
    values = {name: config[name] for name in SAMPLERS if name in config}
    if "repetition_penalty" in config:
        values["repeat_penalty"] = config["repetition_penalty"]
    for recommendation in publisher.get("recommendations", ()):
        task = recommendation.get("task", "").lower()
        if task and not any(word in task for word in ("general", "chat")):
            continue
        if "nonthinking" in task and template.get("enable_thinking", True):
            continue
        if (
            "thinking" in task
            and "nonthinking" not in task
            and not template.get("enable_thinking", True)
        ):
            continue
        values.update({name: recommendation[name] for name in SAMPLERS if name in recommendation})
        break
    return validate_sampling(values)


def compose_sampling(profile, user, cli, data, template):
    """The request and its displayed provenance use one validated precedence path."""
    explicit = validate_sampling({key: value for key, value in data.items() if key in SAMPLERS})
    layers = [("publisher_defaults", publisher_sampling(profile, template))]
    if data.get("_rf_task") == "prompt_enhancement":
        layers.append(("prompt_enhancement", {"temperature": 0.1}))
    layers += [("saved_overrides", user), ("native_cli", cli), ("request_overrides", explicit)]
    effective, origins = {}, {}
    for origin, values in layers:
        effective.update(values)
        origins.update(dict.fromkeys(values, origin))
    return effective, origins


class ProfiledChatClient:
    """One request boundary covers UI, API, streaming, completion and enhancement.

    Only verified artifacts or reviewed variant sources supply sampling defaults.
    Variant sampling qualification does not establish runtime/reasoning support.
    Request values win over
    server CLI, saved user overrides and publisher defaults. Never alter messages,
    native tool definitions, schemas or explicit JSON false/zero values.
    """

    def __init__(
        self,
        client,
        artifact,
        settings,
        *,
        close=None,
        template=None,
        initialized=False,
        sampling_source=None,
        resources=(),
        vision=False,
        initialized_runtime=None,
        parameters=None,
    ):
        self.client = client
        self.profile = profile_for(artifact) if settings.get("llm_use_model_defaults", True) else {}
        self.use_model_defaults = settings.get("llm_use_model_defaults", True)
        self.sampling_source = deepcopy(sampling_source or {})
        from ruinedfooocus.features.chat.sampling_sources import verified_sampling_profile

        self.sampling_profile = self.profile or (
            verified_sampling_profile(self.sampling_source) if self.use_model_defaults else {}
        )
        self.cli = (
            cli_sampling(settings.get("llama_server_args", ""))
            if settings.get("llm_runtime", "llama.cpp") == "llama.cpp"
            else {}
        )
        self.reasoning_capability = initialized_reasoning(
            artifact,
            settings,
            template,
            initialized=initialized,
            initialized_runtime=initialized_runtime,
        )
        self.image_tool_capability = initialized_image_tools(
            artifact,
            settings,
            template,
            initialized=initialized,
            resources=resources,
            vision=vision,
            initialized_runtime=initialized_runtime,
            parameters=parameters,
        )
        self.use_request_settings(settings)
        self._close = close

    def use_request_settings(self, settings):
        """The saved sampling and thinking choices: they go with each request, so a change
        needs no new load."""
        self.user = validate_sampling(settings.get("llm_sampling", {}))
        self.reasoning = settings.get("llm_rewrite_reasoning", "Low")
        self.reasoning_settings = {
            key: settings[key]
            for key in (
                "llm_chat_reasoning_mode",
                "llm_chat_reasoning_effort",
                "llm_rewrite_reasoning_mode",
                "llm_rewrite_reasoning_effort",
            )
            if key in settings
        }

    def sampling_state(self, data=None):
        """Effective explicit fields and their winning origins; never fetch metadata."""
        data = dict(data or {})
        template = self.reasoning_state(data)["template_kwargs"]
        effective, origins = compose_sampling(
            self.sampling_profile, self.user, self.cli, data, template
        )
        publisher_active = "publisher_defaults" in origins.values()
        if any(
            origin in ("saved_overrides", "native_cli", "request_overrides")
            for origin in origins.values()
        ):
            status = "user_overrides"
            message = (
                "User sampling overrides active; remaining fields use publisher defaults."
                if publisher_active
                else "User sampling overrides active; remaining fields use runtime defaults."
            )
        elif "prompt_enhancement" in origins.values():
            status = "task_defaults"
            message = (
                "Prompt enhancement temperature active; remaining fields use publisher defaults."
                if publisher_active
                else "Prompt enhancement temperature active; remaining fields use runtime defaults."
            )
        elif publisher_active:
            status = "publisher_defaults"
            message = (
                "Verified variant sampling baseline active."
                if self.sampling_source.get("status") == "reviewed_variant"
                else "Verified publisher sampling defaults active."
            )
        else:
            status = "runtime_defaults"
            if not self.use_model_defaults:
                message = "Publisher defaults disabled; runtime defaults apply."
            elif self.sampling_source.get("status") == "source_unverified":
                message = "Source metadata found; publisher and variant are unverified. Runtime defaults apply."
            elif self.sampling_source.get("status") == "offline":
                message = "Publisher recommendations unavailable offline; runtime defaults apply."
            else:
                message = "Publisher recommendations not found; runtime defaults apply."
        return dict(
            status=status,
            message=message,
            effective=effective,
            origins=origins,
            publisher_source=self.sampling_profile.get("publisher_settings", {}).get("source_url"),
            source_status=self.sampling_source.get("status", "not_found"),
        )

    def reasoning_state(self, data):
        task = data.get("_rf_task", "chat")
        rewrite = task in ("rewrite", "prompt_enhancement")
        prefix = "llm_rewrite" if rewrite else "llm_chat"
        explicit = "_rf_reasoning" in data
        legacy = (
            rewrite
            and self.reasoning_settings.get(prefix + "_reasoning_mode") is None
            and not explicit
        )
        requested = (
            data.get("_rf_reasoning")
            if explicit
            else {
                "mode": self.reasoning_settings.get(prefix + "_reasoning_mode", "Auto"),
                "effort": self.reasoning_settings.get(prefix + "_reasoning_effort", "Auto"),
            }
        )
        status = "Using the initialized template default."
        if legacy:
            try:
                kwargs = reasoning_kwargs(self.profile, self.reasoning)
                status = "Using the saved legacy rewrite policy; Low is model-specific."
            except ValueError:
                kwargs = {}
                status = "Saved legacy reasoning preference is inactive."
        else:
            try:
                kwargs = controlled_reasoning_kwargs(self.reasoning_capability, requested)
            except ValueError as error:
                if explicit:
                    raise
                # Unknown/unsupported saved preferences cannot break model startup.
                kwargs = {}
                status = "Saved reasoning preference is inactive: " + str(error)
        # Chat's Low/Medium/High (and the OpenAI-style field): the nearest setting
        # this model's template takes, never sent to llama-server as raw text.
        level = data.get("reasoning_effort")
        if isinstance(level, str) and level.lower() in ("low", "medium", "high"):
            chosen = level_kwargs(self.reasoning_capability, level)
            if chosen is None:
                status = f"Reasoning {level}: this model has no thinking control."
            else:
                kwargs = chosen
        if is_lfm3(self.profile):
            kwargs.setdefault("enable_thinking", False)
        override = data.get("chat_template_kwargs", {})
        if override is not None:
            if not isinstance(override, Mapping):
                raise ValueError("chat_template_kwargs must be a JSON object.")
            if any(key in override for key in THINKING_KEYS):
                # A request's own thinking choice (a review, a summary) replaces the
                # saved one: Qwen4 refuses enable_thinking=true beside effort "off".
                kwargs = {key: value for key, value in kwargs.items() if key not in THINKING_KEYS}
            kwargs.update(override)
        if kwargs:
            status = "Template request: " + ", ".join(
                f"{key}={value!r}" for key, value in kwargs.items()
            )
        return {
            "requested": deepcopy(requested),
            "template_kwargs": kwargs,
            "status": status,
            "template_sha256": self.reasoning_capability["template_sha256"],
        }

    def parameters(self, data):
        request = dict(data)
        request.pop("_rf_task", None)
        template = self.reasoning_state(data)["template_kwargs"]
        request.pop("_rf_reasoning", None)
        if isinstance(request.get("reasoning_effort"), str) and request[
            "reasoning_effort"
        ].lower() in ("low", "medium", "high"):
            request.pop("reasoning_effort")
        explicit_template = request.pop("chat_template_kwargs", {})
        explicit_template = {} if explicit_template is None else explicit_template
        thinking = self.profile.get("capabilities", {}).get("thinking", {})
        if "reasoning_effort" in explicit_template and thinking.get("allowed"):
            if explicit_template["reasoning_effort"] not in thinking["allowed"]:
                raise ValueError(
                    f"This model supports reasoning effort: {', '.join(thinking['allowed'])}."
                )
        sampling, _ = compose_sampling(self.sampling_profile, self.user, self.cli, data, template)
        sampling.update({key: value for key, value in request.items() if key not in SAMPLERS})
        if template:
            sampling["chat_template_kwargs"] = template
        return sampling

    def handle_chat_completions(self, data, callback=None):
        return self.client.handle_chat_completions(self.parameters(data), callback)

    def close(self):
        try:
            if self._close is not None:
                self._close()
        finally:
            self.client = None
            self._close = None
            self.image_tool_capability = {
                "available": False,
                "binding": None,
                "vision": False,
                "behavior_qualified": False,
                "reason": "The model was unloaded.",
            }
