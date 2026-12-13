"""Read-only selected-source evidence and initialized sampling presentation."""

from ruinedfooocus.features.chat.model_profiles import SAMPLERS, validate_sampling
from ruinedfooocus.features.chat.sampling_sources import cached_sampling_source, offline_mode
from ruinedfooocus.core.translation_manager import localize, request_locale


def active_runtime_status(model, result, *, locale=None):
    locale = request_locale() if locale is None else locale
    runtime = result.get("runtime_name") or localize("Unknown", locale)
    if result.get("runtime_label"):
        runtime += " · " + result["runtime_label"]
    rows = [
        localize("Active: {model}", locale, model=model),
        localize("Runtime: {runtime}", locale, runtime=runtime),
    ]
    if result.get("fallback_reason"):
        rows.append(
            localize("Backend selection: {reason}", locale, reason=result["fallback_reason"])
        )
    return "\n\n".join(rows)


def source_evidence(path):
    source = cached_sampling_source(path)
    status = source.get("status", "not_prepared")
    messages = {
        "reviewed": "Exact content verified; packaged publisher recommendations, when published, apply on load.",
        "reviewed_variant": "Exact content matched the reviewed variant revision; its packaged sampling advice, when published, applies on load. Runtime and reasoning support remain separate.",
        "source_unverified": "No publisher defaults for this file; runtime defaults and explicit overrides remain usable.",
        "offline": "Recommendations unavailable offline; runtime defaults and explicit overrides remain usable.",
        "not_found": "No qualified publisher recommendations found; runtime defaults and explicit overrides remain usable.",
        "not_prepared": "Source not prepared. Import, Load or Refresh sampling recommendations to inspect it.",
    }
    rows = [["Selected sampling source", messages.get(status, messages["not_prepared"])]]
    if offline_mode():
        rows.append(["Source mode", "Offline; cached evidence is retained."])
    if source.get("last_lookup") == "unavailable":
        rows.append(["Source refresh", "Lookup unavailable; current cached evidence retained."])
    for repository in source.get("repositories", ())[:4]:
        if isinstance(repository, str):
            rows.append(["Repository hint (not identity)", repository])
    if source.get("status") == "reviewed_variant":
        rows.append(
            [
                "Reviewed variant revision",
                f"{source.get('variant_repository', 'Unknown')} @ {source.get('variant_revision', 'Unknown')}",
            ]
        )
    for observation in source.get("observations", ())[:4]:
        if not isinstance(observation, dict):
            continue
        config = observation.get("generation_config", {})
        try:
            config = validate_sampling(config)
        except ValueError:
            continue
        if config:
            rows.append(
                [
                    "Reported source settings (not active)",
                    ", ".join(f"{key}: {value}" for key, value in config.items()),
                ]
            )
    return rows


def active_sampling_status(state, *, locale=None):
    locale = request_locale() if locale is None else locale
    if not isinstance(state, dict):
        return localize("No active Chat model sampling state.", locale)
    values = validate_sampling(
        {key: value for key, value in state.get("effective", {}).items() if key in SAMPLERS}
    )
    origins = state.get("origins", {})
    labels = {
        "publisher_defaults": localize("Publisher / verified variant", locale),
        "prompt_enhancement": localize("Task default", locale),
        "saved_overrides": localize("Saved override", locale),
        "native_cli": localize("Native server argument", locale),
        "request_overrides": localize("Explicit request", locale),
    }
    title = {
        "publisher_defaults": localize("Recommended settings", locale),
        "user_overrides": localize("Your overrides", locale),
        "task_defaults": localize("Task defaults", locale),
    }.get(state.get("status"), localize("Runtime defaults", locale))
    rows = ["**" + localize("{title} · active model", locale, title=title) + "**"]
    if values:
        table = [
            "| "
            + " | ".join(
                (
                    localize("Setting", locale),
                    localize("Effective value", locale),
                    localize("Source", locale),
                )
            )
            + " |",
            "|---|---|---|",
        ]
        table += [
            f"| {key} | {value} | {labels.get(origins.get(key), localize('Runtime', locale))} |"
            for key, value in values.items()
        ]
        rows.append("\n".join(table))
    rows.append(localize("Other values use runtime defaults.", locale))
    return "\n\n".join(rows)
