"""Launch RuinedFooocus from a clone or extracted distribution."""

from pathlib import Path
import os

# pip warns for every installed tool that the Python's Scripts folder is not on
# PATH; RF runs them through Python, so the warning is noise. pip stores this
# variable as the "warn" flag itself, hence 0.
os.environ.setdefault("PIP_NO_WARN_SCRIPT_LOCATION", "0")

os.chdir(Path(__file__).resolve().parent)
# The Backend Console in a browser shows this output from the start (standard library only).
from ruinedfooocus.server import console_buffer  # noqa: E402

console_buffer.install()
from ruinedfooocus.packaging.startup_options import python_problem  # noqa: E402

if problem := python_problem():
    raise SystemExit(problem)
from ruinedfooocus.app import bootstrap  # noqa: E402,F401
