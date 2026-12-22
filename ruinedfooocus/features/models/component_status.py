"""Shared offline/component readiness helpers."""

import os


def started_offline():
    """RuinedFooocus runs with --offline: nothing may be downloaded, from any host."""
    from ruinedfooocus.app.arguments import args

    return bool(args.offline) or os.environ.get("RF_OFFLINE") == "1"


def offline():
    from ruinedfooocus.app.arguments import args

    return args.offline or any(
        os.environ.get(name, "").upper() in ("1", "TRUE", "YES", "ON")
        for name in ("RF_OFFLINE", "HF_HUB_OFFLINE")
    )
