"""How many threads torch calculates with on Linux, set before it loads.

There it takes one per logical processor. Two on one core gain nothing, and they wait for
each other in a loop: beside other work, simple steps took 10 to 20 times as long with 16
threads on 8 cores. On Windows torch takes one per core itself."""

import os
from pathlib import Path
import sys

TOPOLOGY = Path("/sys/devices/system/cpu")


def physical_cores(topology=TOPOLOGY, allowed=None):
    """The cores this process may use, or None when the system does not say."""
    if allowed is None:
        try:
            allowed = os.sched_getaffinity(0)
        except (AttributeError, OSError):
            return None
    cores = set()
    for number in allowed:
        place = topology / f"cpu{number}" / "topology"
        try:
            cores.add(
                tuple(
                    (place / name).read_text().strip()
                    for name in ("physical_package_id", "core_id")
                )
            )
        except OSError:
            return None
    return len(cores) or None


def limit_threads(environ=os.environ, platform=sys.platform, cores=physical_cores):
    """One thread per core, unless the user chose a number."""
    if platform.startswith("linux") and not environ.get("OMP_NUM_THREADS"):
        if count := cores():
            environ["OMP_NUM_THREADS"] = str(count)
