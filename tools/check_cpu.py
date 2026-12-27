"""Run the CPU smoke tests with private data and no GPU access.

python tools/check_cpu.py                 # every tests/test_*.py
python tools/check_cpu.py test_x.py ...   # selected files
python tools/check_cpu.py --jobs 2        # in parts, two at a time; prints only failures
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]

RUNNER = """import os, sys, unittest
# Hide every GPU before torch loads; Windows drops variables set to ''.
hidden = '-1' if os.name == 'nt' else ''
os.environ.update(CUDA_VISIBLE_DEVICES=hidden, HIP_VISIBLE_DEVICES=hidden, ROCR_VISIBLE_DEVICES=hidden)
# --offline keeps background refreshes (template classes, catalogues) off the network.
sys.argv = [sys.argv[0], '--cpu', '--offline']
import torch
# Compiled parts load once per process: a test that puts sys.modules back would unload them.
import numpy.fft, numpy.random

def prohibit_gpu(*args, **kwargs):
    raise RuntimeError('CPU tests must not initialize a GPU')

torch.cuda._lazy_init = prohibit_gpu
patterns = {patterns!r}
suite = unittest.TestSuite(
    unittest.defaultTestLoader.discover('tests', pattern=pattern) for pattern in patterns
)
if suite.countTestCases() == 0:
    raise SystemExit('No tests matched ' + ', '.join(patterns))
result = unittest.TextTestRunner(verbosity=1).run(suite)
raise SystemExit(0 if result.wasSuccessful() else 1)
"""


PARTS = 12  # Small enough that one slow file does not hold up the rest.


def run(patterns, *, root=ROOT, timeout=900, **options):
    for pattern in patterns:
        if Path(pattern).name != pattern:
            raise ValueError("Test patterns are filenames inside tests/")
    (Path(root) / "tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rf-cpu-") as private_data:
        environment = dict(
            os.environ,
            RF_DATA_DIR=private_data,
            # What a test leaves in the temp folder goes with it.
            **dict.fromkeys(("TMP", "TEMP", "TMPDIR"), private_data),
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
        )
        sys.path.insert(0, str(ROOT))
        from ruinedfooocus.packaging.cpu_threads import limit_threads

        limit_threads(environment)  # As RF itself starts: Linux took 10 times as long.
        return subprocess.run(
            [sys.executable, "-c", RUNNER.format(patterns=list(patterns))],
            cwd=root,
            env=environment,
            timeout=timeout,
            check=False,
            **options,
        )


def split(names, sizes, parts=PARTS):
    """The files in at most ``parts`` groups of about the same size."""
    groups, weight = [[] for _ in range(parts)], [0] * parts
    for name in sorted(names, key=lambda name: (-sizes[name], name)):
        lightest = weight.index(min(weight))
        groups[lightest].append(name)
        weight[lightest] += sizes[name]
    return [group for group in groups if group]


def run_parts(patterns, jobs, *, root=ROOT, timeout=900):
    """Every matching file, ``jobs`` groups at a time and behind other programs. The report of
    a failed group is printed whole, of the others only the number of tests."""
    files = {
        path.name: path.stat().st_size for p in patterns for path in Path(root, "tests").glob(p)
    }
    if not files:
        raise ValueError("No tests matched " + ", ".join(patterns))
    quiet = {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS} if os.name == "nt" else {}

    def part(names):
        done = run(
            names,
            root=root,
            timeout=timeout,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            **quiet,
        )
        report = done.stdout + done.stderr
        count = re.search(r"^Ran (\d+) test", report, re.M)
        if done.returncode or not count:
            print(f"FAILED: {' '.join(names)}\n{report}", flush=True)
            return None
        return int(count[1])

    with ThreadPoolExecutor(jobs) as pool:
        counts = list(pool.map(part, split(files, files)))
    failed = counts.count(None)
    print(f"{sum(filter(None, counts))} tests passed; {failed} of {len(counts)} parts failed.")
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patterns", nargs="*", default=["test_*.py"])
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--jobs", type=int, default=0, help="run in parts, so many at a time")
    args = parser.parse_args()
    # A failure report may hold letters the console cannot show.
    sys.stdout.reconfigure(errors="replace")
    try:
        if args.jobs > 0:
            return run_parts(args.patterns, args.jobs, timeout=args.timeout)
        return run(args.patterns, timeout=args.timeout).returncode
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
