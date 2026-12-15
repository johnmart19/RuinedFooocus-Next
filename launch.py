"""Launch RuinedFooocus from a clone or extracted distribution."""

from pathlib import Path
import os

# pip warns for every installed tool that the Python's Scripts folder is not on
# PATH; RF runs them through Python, so the warning is noise. pip stores this
# variable as the "warn" flag itself, hence 0.
os.environ.setdefault("PIP_NO_WARN_SCRIPT_LOCATION", "0")

os.chdir(Path(__file__).resolve().parent)
from ruinedfooocus.app import bootstrap  # noqa: E402,F401
