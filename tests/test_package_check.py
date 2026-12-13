"""A package RF does not install cannot block startup through `pip check`."""

import subprocess
import unittest
from types import SimpleNamespace

from ruinedfooocus.packaging.package_plan import check_consistency

LEFTOVER = "gradio 6.33.0 has requirement tomlkit<0.15.0,>=0.12.0, but you have tomlkit 0.15.3.\n"
OWN = "transformers 5.27.1 has requirement tokenizers<0.23, but you have tokenizers 0.24.\n"


def plan(*names):
    return SimpleNamespace(artifacts=[SimpleNamespace(name=name) for name in names])


def runner(report):
    def run(args, **_):
        return SimpleNamespace(returncode=1 if report else 0, stdout=report, stderr="", args=args)

    return run


class PackageCheckTests(unittest.TestCase):
    def test_a_leftover_package_is_reported_not_fatal(self):
        check_consistency("python", plan("tomlkit", "transformers"), runner(LEFTOVER))

    def test_a_broken_rf_package_still_fails(self):
        with self.assertRaises(subprocess.CalledProcessError):
            check_consistency("python", plan("tomlkit", "transformers"), runner(LEFTOVER + OWN))

    def test_a_clean_environment_passes(self):
        check_consistency("python", plan("transformers"), runner(""))
