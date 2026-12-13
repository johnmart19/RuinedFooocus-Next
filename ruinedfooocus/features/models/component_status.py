"""Shared offline/component readiness helpers."""

import os


def offline():
    from ruinedfooocus.app.arguments import args

    return args.offline or any(
        os.environ.get(name, "").upper() in ("1", "TRUE", "YES", "ON")
        for name in ("RF_OFFLINE", "HF_HUB_OFFLINE")
    )
