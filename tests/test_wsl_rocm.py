import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from ruinedfooocus.packaging import wsl_rocm


class WslRocmOptInTests(unittest.TestCase):
    def setUp(self):
        self.marker = Path(tempfile.mkdtemp()) / wsl_rocm.MARKER
        self.args = SimpleNamespace(rocm10=False)

    def ask(self, answer):
        return lambda _question: answer

    def test_explicit_choices_count(self):
        self.assertTrue(
            wsl_rocm.accepted(SimpleNamespace(rocm10=True), marker=self.marker, interactive=False)
        )
        self.assertTrue(
            wsl_rocm.accepted(
                self.args,
                marker=self.marker,
                environ={"TORCH_PLATFORM": "rocm10.2"},
                interactive=False,
            )
        )

    def test_terminal_yes_is_remembered(self):
        self.assertTrue(
            wsl_rocm.accepted(
                self.args, marker=self.marker, environ={}, ask=self.ask("y"), interactive=True
            )
        )
        self.assertTrue(self.marker.exists())
        self.assertTrue(
            wsl_rocm.accepted(self.args, marker=self.marker, environ={}, interactive=False)
        )

    def test_no_and_no_terminal_refuse(self):
        self.assertFalse(
            wsl_rocm.accepted(
                self.args, marker=self.marker, environ={}, ask=self.ask("n"), interactive=True
            )
        )
        self.assertFalse(self.marker.exists())
        self.assertFalse(
            wsl_rocm.accepted(self.args, marker=self.marker, environ={}, interactive=False)
        )

    def test_the_platform_rf_chose_itself_is_no_yes(self):
        import ast

        import ruinedfooocus.packaging as packaging

        # bootstrap.py runs on import, so its order is read: the user's choice is noted before
        # RF writes its own into TORCH_PLATFORM, and that note is what the question gets.
        source = (Path(packaging.__file__).parents[1] / "app/bootstrap.py").read_text("utf-8")
        ast.parse(source)
        noted = source.index('chosen_platform = os.environ.get("TORCH_PLATFORM")')
        self.assertLess(noted, source.index('os.environ["TORCH_PLATFORM"] = torch_platform'))
        call = source[source.index("wsl_rocm.accepted(") :][:220]
        self.assertIn('environ={"TORCH_PLATFORM": chosen_platform}', call)


class InstalledVendorPackagesTests(unittest.TestCase):
    """The packages of an installed Linux ROCm stack are looked up where they came from."""

    def test_amds_triton_comes_from_amd_and_nvidias_from_pypi(self):
        from ruinedfooocus.packaging.package_plan import preserved_torch_commands

        def indexes(**versions):
            commands = preserved_torch_commands({"versions": versions})
            return {command[0].partition("==")[0]: command[2] for command in commands}

        amd = indexes(
            torch="2.15.0+rocm10.2.0",
            torchvision="0.30.0+rocm10.2.0",
            triton="3.9.0+git0a6e13e6.rocm10.2.0",
        )
        self.assertEqual(set(amd.values()), {"https://stable.repo.amd.com/rocm/whl-next/"})
        nvidia = indexes(torch="2.15.0+cu130", torchvision="0.30.0+cu130", triton="3.9.0")
        self.assertEqual(nvidia["triton"], "https://pypi.org/simple")
        self.assertEqual(nvidia["torch"], "https://download.pytorch.org/whl/cu130")


if __name__ == "__main__":
    unittest.main()
