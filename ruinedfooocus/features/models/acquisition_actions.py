"""Selected-resource actions over local presence and native component contracts."""

from pathlib import Path

from ruinedfooocus.features.models.model_identity import file_signature


def validate_local_record(row):
    path = Path(row.get("local") or "")
    if (
        not row.get("local")
        or not row.get("size_matches", True)
        or not path.is_file()
        or file_signature(path) != row.get("local_signature")
    ):
        raise ValueError("The local file changed or is incomplete. Refresh and select it again.")
    return path


def component_targets(row, checkpoint, family, values, paths, overrides=None):
    """Compatible external roles on this checkpoint, never global file menus."""
    from ruinedfooocus.features.models.component_profiles import component_inventory
    from ruinedfooocus.features.models.component_candidates import installed_candidates

    if row.get("category") not in ("clip", "vae", "clip_vision") or not row.get("local"):
        return []
    target = validate_local_record(row).resolve()
    state = component_inventory(checkpoint, family, values, paths, overrides)
    choices = []
    for role in state["rows"]:
        if (
            role["category"] != row["category"]
            or role.get("locked")
            or role["status"] == "Embedded in checkpoint"
        ):
            continue
        for candidate in installed_candidates(role["key"], paths, companion_rows=state["rows"]):
            if (
                Path(candidate["path"]).resolve() == target
                and candidate["compatibility"] == "compatible"
            ):
                choices.append(
                    dict(key=role["key"], name=candidate["name"], checkpoint=str(checkpoint))
                )
                break
    return choices
