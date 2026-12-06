"""Source archives exclude user data and preserve an existing artifact."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import zipfile

from ruinedfooocus.packaging.distribution import (
    build_source_archive,
    build_windows_portable,
    source_checkout,
)

RUNTIME_SOURCE = dict(version="3.12.10", url="https://example.invalid/python.nupkg", sha512="x")


class DistributionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.git("init", "--quiet")
        files = {
            "launch.py": 'print("source")\n',
            "ruinedfooocus/app/bootstrap.py": 'git_repos = [{"name":"ComfyUI","hash":"pinned"}]\n',
            "ruinedfooocus/resources/prompt_presets/default.txt": "Default\nKeep the scene.",
            "settings/settings.json": '{"private":true}',
            "outputs/private.png": "private",
            "models/README.md": "# Model folders\n",
            "models/background_removal/put_birefnet_models_here": "Place BiRefNet here.\n",
            "models/diffusers/put_local_diffusers_bundles_here": "Place local bundles here.\n",
            "models/inbox/Place_models_to_be_sorted_here": "",
            "models/clip/put_text_encoder_models_here": "legacy alias",
            "models/diffusers/put_private_data_here": "unlisted marker-shaped file",
            "models/diffusers/example/model_index.json": "private bundle manifest",
            "models/diffusers/example/transformer/model.safetensors": "private bundle weights",
            "models/diffusers/example/put_local_diffusers_bundles_here": "private nested file",
            "models/private.safetensors": "original",
            "repositories/ComfyUI/runtime.py": "local runtime",
            "venv/pyvenv.cfg": "local interpreter",
            "nested/PRIVATE.GGUF": "original",
            "AGENTS.md": "local instructions",
        }
        for name, text in files.items():
            file = self.repo / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text, encoding="utf-8")
        self.git("add", ".")
        self.commit()

    def commit(self):
        self.git(
            "-c",
            "user.name=Archive Test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "core.hooksPath=" + str(self.root / "no-hooks"),
            "commit",
            "--quiet",
            "-m",
            "Source fixture",
        )

    def git(self, *arguments):
        return subprocess.check_output(["git", "-C", str(self.repo), *arguments], timeout=120)

    def test_archive_has_exact_source_and_resources_without_user_data_or_weights(self):
        output = self.root / "source.zip"
        revision = self.git("rev-parse", "HEAD").decode().strip()
        (self.repo / "launch.py").write_text("uncommitted", encoding="utf-8")
        marker = self.repo / "models/diffusers/put_local_diffusers_bundles_here"
        marker.write_text("uncommitted placement text", encoding="utf-8")
        self.git("add", str(marker))
        readme = self.repo / "models/README.md"
        readme.write_text("uncommitted model guide", encoding="utf-8")
        self.git("add", str(readme))
        result = build_source_archive(self.repo, output, revision)
        with zipfile.ZipFile(output) as archive:
            names = archive.namelist()
            self.assertEqual(archive.read("launch.py"), b'print("source")\n')
            self.assertIn("ruinedfooocus/resources/prompt_presets/default.txt", names)
            self.assertFalse(
                any(
                    name.startswith(("settings/", "outputs/", "repositories/", "venv/"))
                    for name in names
                )
            )
            self.assertEqual(
                {name for name in names if name.startswith("models/") and not name.endswith("/")},
                {"models/README.md"},
            )
            self.assertNotIn("models/clip/", names)
            self.assertNotIn("models/diffusers/example/", names)
            self.assertEqual(archive.read("models/README.md"), b"# Model folders\n")
            extracted = self.root / "extracted"
            archive.extractall(extracted)
            for directory in ("background_removal", "diffusers", "inbox"):
                self.assertFalse((extracted / "models" / directory).exists())
            self.assertNotIn("nested/PRIVATE.GGUF", names)
            self.assertNotIn("AGENTS.md", names)
            self.assertEqual(len(names), len(set(names)))
            self.assertEqual(json.loads(archive.read("distribution.json")), result)
        self.assertEqual(result["backend_pins"]["ComfyUI"], "pinned")
        self.assertEqual(result["source_commit"], revision)
        self.assertFalse(result["runtime_bundled"])
        self.assertFalse(result["models_bundled"])
        self.assertEqual((self.repo / "models/private.safetensors").read_text(), "original")

    def test_allowlisted_names_only_admit_small_regular_files(self):
        target = self.repo / "link-target"
        target.write_text("../private.safetensors", encoding="utf-8")
        blob = self.git("hash-object", "-w", str(target)).decode().strip()
        symlink = "models/README.md"
        self.git("update-index", "--add", "--cacheinfo", f"120000,{blob},{symlink}")
        directory = self.repo / "models/loras/put_loras_here"
        directory.mkdir(parents=True)
        (directory / "private.txt").write_text("arbitrary nested data", encoding="utf-8")
        oversized = self.repo / "models/vae/put_vae_here"
        oversized.parent.mkdir()
        oversized.write_bytes(b"x" * (16 * 1024 + 1))
        maximum = self.repo / "models/vae_approx/put_approximate_vae_decoders_here"
        maximum.parent.mkdir()
        maximum.write_bytes(b"x" * (16 * 1024))
        self.git("add", str(directory), str(oversized), str(maximum))
        self.commit()

        output = self.root / "source.zip"
        build_source_archive(self.repo, output)
        with zipfile.ZipFile(output) as archive:
            self.assertNotIn(symlink, archive.namelist())
            self.assertFalse(any(name.startswith("models/loras/") for name in archive.namelist()))
            self.assertNotIn("models/vae/put_vae_here", archive.namelist())
            self.assertNotIn(
                "models/vae_approx/put_approximate_vae_decoders_here", archive.namelist()
            )

    def test_readme_size_limit_and_directory_exclusion_are_preserved(self):
        readme = self.repo / "models/README.md"
        for size in (16 * 1024, 16 * 1024 + 1):
            with self.subTest(size=size):
                readme.write_bytes(b"x" * size)
                self.git("add", str(readme))
                self.commit()
                output = self.root / f"readme-{size}.zip"
                build_source_archive(self.repo, output)
                with zipfile.ZipFile(output) as archive:
                    self.assertEqual("models/README.md" in archive.namelist(), size == 16 * 1024)
                    if size == 16 * 1024:
                        self.assertEqual(archive.getinfo("models/README.md").file_size, size)
        readme.unlink()
        readme.mkdir()
        (readme / "private.txt").write_text("private nested data", encoding="utf-8")
        self.git("add", "-A", str(readme))
        self.commit()
        output = self.root / "readme-directory.zip"
        build_source_archive(self.repo, output)
        with zipfile.ZipFile(output) as archive:
            self.assertFalse(
                any(name.startswith("models/README.md") for name in archive.namelist())
            )

    def test_existing_artifact_is_never_overwritten_or_deleted(self):
        output = self.root / "source.zip"
        output.write_bytes(b"keep this artifact")
        with self.assertRaises(FileExistsError):
            build_source_archive(self.repo, output)
        self.assertEqual(output.read_bytes(), b"keep this artifact")

    def test_same_revision_produces_repeatable_archive_bytes(self):
        first, second = self.root / "first.zip", self.root / "second.zip"
        build_source_archive(self.repo, first)
        build_source_archive(self.repo, second)
        self.assertEqual(first.read_bytes(), second.read_bytes())

    def runtime(self, *, pip=True, torch=False):
        runtime = self.root / "runtime"
        (runtime / "Lib/site-packages").mkdir(parents=True)
        (runtime / "python.exe").write_bytes(b"MZ python")
        (runtime / "Lib/os.py").write_text("# stdlib", encoding="utf-8")
        (runtime / "Lib/__pycache__").mkdir()
        (runtime / "Lib/__pycache__/os.cpython-312.pyc").write_bytes(b"cache")
        if pip:
            (runtime / "Lib/site-packages/pip").mkdir()
            (runtime / "Lib/site-packages/pip/__init__.py").write_text("", encoding="utf-8")
        if torch:
            (runtime / "Lib/site-packages/torch").mkdir()
        return runtime

    def test_windows_portable_bundles_source_runtime_and_guide_without_user_data(self):
        output = self.root / "portable.zip"
        result = build_windows_portable(self.repo, output, self.runtime(), RUNTIME_SOURCE)
        with zipfile.ZipFile(output) as archive:
            names = archive.namelist()
            self.assertTrue(all(name.startswith("RuinedFooocus/") for name in names))
            self.assertEqual(archive.read("RuinedFooocus/launch.py"), b'print("source")\n')
            self.assertEqual(archive.read("RuinedFooocus/python/python.exe"), b"MZ python")
            self.assertIn("RuinedFooocus/python/Lib/site-packages/pip/__init__.py", names)
            self.assertFalse(any("__pycache__" in name for name in names))
            self.assertIn(
                "Start RuinedFooocus.bat", archive.read("RuinedFooocus/PORTABLE.txt").decode()
            )
            self.assertFalse(
                any(
                    name.startswith(("RuinedFooocus/settings/", "RuinedFooocus/outputs/"))
                    or name.lower().endswith(".safetensors")
                    for name in names
                )
            )
            self.assertEqual(json.loads(archive.read("RuinedFooocus/distribution.json")), result)
        self.assertEqual(result["kind"], "windows-portable")
        self.assertTrue(result["runtime_bundled"])
        self.assertFalse(result["models_bundled"])
        self.assertEqual(result["python"]["folder"], "python")
        self.assertEqual(result["python"]["version"], "3.12.10")

    def test_windows_portable_refuses_incomplete_or_device_specific_runtimes(self):
        for options in (dict(pip=False), dict(torch=True)):
            with self.subTest(**options):
                runtime = self.runtime(**options)
                output = self.root / "portable.zip"
                with self.assertRaises(ValueError):
                    build_windows_portable(self.repo, output, runtime, RUNTIME_SOURCE)
                self.assertFalse(output.exists())
                import shutil

                shutil.rmtree(runtime)
        output = self.root / "existing.zip"
        output.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            build_windows_portable(self.repo, output, self.runtime(), RUNTIME_SOURCE)
        self.assertEqual(output.read_bytes(), b"keep")

    def test_portable_tool_verifies_the_package_and_keeps_extraction_inside_the_runtime(self):
        import runpy

        tool = runpy.run_path(
            str(Path(__file__).resolve().parents[1] / "tools/build_windows_portable.py")
        )
        package = self.root / "python.nupkg"
        package.write_bytes(b"not the published package")
        with self.assertRaisesRegex(ValueError, "SHA-512"):
            tool["verified_package"](package)
        with zipfile.ZipFile(package, "w") as archive:
            archive.writestr("tools/../../outside.txt", "escape")
        with self.assertRaisesRegex(ValueError, "outside its runtime"):
            tool["extract_runtime"](package, self.root / "extracted-runtime")
        self.assertFalse((self.root / "outside.txt").exists())

    def test_source_detection_accepts_worktrees_and_extracted_archive_has_no_git(self):
        self.assertTrue(source_checkout(self.repo))
        folder = self.root / "worktree"
        folder.mkdir()
        (folder / ".git").write_text("gitdir: elsewhere", encoding="utf-8")
        self.assertTrue(source_checkout(folder))
        (folder / ".git").unlink()
        self.assertFalse(source_checkout(folder))


if __name__ == "__main__":
    unittest.main()
