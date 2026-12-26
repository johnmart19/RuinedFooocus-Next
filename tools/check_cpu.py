"""Run the CPU smoke tests with private data and no GPU access.

python tools/check_cpu.py                 # every tests/test_*.py
python tools/check_cpu.py test_x.py ...   # selected files
"""

import argparse
import os
from pathlib import Path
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


def run(patterns, *, root=ROOT, timeout=900):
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
        ).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patterns", nargs="*", default=["test_*.py"])
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    try:
        return run(args.patterns, timeout=args.timeout)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
