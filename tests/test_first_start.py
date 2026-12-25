"""The first start on other people's PCs: no Git, untested cards and systems, cut-off installs."""

import contextlib
import io
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from ruinedfooocus.packaging import (
    bootstrap_lock,
    git_transport,
    linux_gpu_prerequisites,
    startup_options,
)
from ruinedfooocus.packaging import gpu_route, package_plan, rocm_installer, runtime_support
from ruinedfooocus.packaging import vendor_admission as vendor

ROCM, XPU = "rocm10.2", "xpu"
NEW_AMD, NEW_INTEL = "32.0.32050.1000", "32.0.101.9000"


def adapter(name, maker="amd", pci="1002:73bf"):
    return dict(
        adapter_id="native:" + pci,
        name=name,
        pci_id=pci,
        vendor=maker,
        kind="gpu",
        location="native",
    )


def windows(card, platform=ROCM, build="26200", driver=NEW_AMD):
    """The admission of one card on a Windows PC."""
    vendor_id, device_id = card["pci_id"].split(":")
    row = dict(DeviceID=rf"PCI\VEN_{vendor_id}&DEV_{device_id}", DriverVersion=driver)
    with mock.patch.object(
        vendor, "windows_driver_inventory", return_value=dict(build=build, drivers=[row])
    ):
        return gpu_route.admit("Windows", platform, [card])


def eligible(admission, platform=ROCM, system="Windows"):
    """Whether the package plan would accept this admission."""
    target = package_plan.current_target()
    target = package_plan.replace(target, system=system, environment="native")
    candidate = runtime_support.RuntimeCandidate(
        backend=platform,
        operation="image",
        systems=(system,),
        machines=(target.machine,),
        adapter_id=admission.adapter["adapter_id"],
        vendor=admission.adapter["vendor"],
        hardware_supported=admission.hardware,
        driver_supported=admission.driver,
        native_payload=True,
        native_executable=True,
        closure_complete=True,
        trial=admission.trial,
    )
    return runtime_support.capability_decision(target, candidate, admission.adapters)["eligible"]


class NoGitTests(unittest.TestCase):
    def test_comfyuis_requirements_are_read_without_the_git_program(self):
        import pygit2

        with tempfile.TemporaryDirectory(prefix="rf git ü ") as folder:
            repo = pygit2.init_repository(folder)
            blob = repo.create_blob(b"torch\naiohttp\n")
            tree = repo.TreeBuilder()
            tree.insert("requirements.txt", blob, pygit2.GIT_FILEMODE_BLOB)
            author = pygit2.Signature("t", "t@example.com")
            commit = repo.create_commit("HEAD", author, author, "c", tree.write(), [])
            repo.free()
            with mock.patch.dict(os.environ, PATH=""):
                found = package_plan.committed_requirements(folder)
        self.assertEqual(found, (str(commit), b"torch\naiohttp\n"))


class AdmissionTests(unittest.TestCase):
    def test_listed_cards_install_without_a_trial(self):
        for card, platform, driver in (
            (adapter("Navi 31 [Radeon RX 7900 XT/7900 XTX/7900 GRE/7900M]"), ROCM, NEW_AMD),
            (adapter("Navi 48 [Radeon RX 9070/9070 XT/9070 GRE]"), ROCM, NEW_AMD),
            (adapter("DG2 [Arc A770]", "intel", "8086:56a0"), XPU, NEW_INTEL),
        ):
            with self.subTest(card["name"]):
                found = windows(card, platform, driver=driver)
                self.assertEqual((found.refused, found.trial), ("", False))
                self.assertTrue(eligible(found, platform))

    def test_unlisted_cards_and_newer_systems_are_tried(self):
        listed = adapter("Radeon RX 7900 XTX")
        for name, found in (
            ("RX 6800", windows(adapter("Navi 21 [Radeon RX 6800/6800 XT / 6900 XT]"))),
            ("RX 5700", windows(adapter("Navi 10 [Radeon RX 5700/5700 XT]"))),
            ("newer Windows", windows(listed, build="28000")),
            ("newer driver line", windows(listed, driver="33.0.1.1")),
        ):
            with self.subTest(name):
                self.assertEqual((found.refused, found.trial), ("", True))
                self.assertTrue(eligible(found))

    def test_old_windows_and_drivers_say_what_to_update(self):
        card = adapter("Radeon RX 7900 XTX")
        arc = adapter("DG2 [Arc A770]", "intel", "8086:56a0")
        for found, words in (
            (windows(card, build="19045"), "Windows 11 25H2.*19045"),
            (windows(card, driver="32.0.21030.2001"), "AMD Software 26.11.2.*32.0.21030.2001"),
            (windows(card, driver="31.0.24000.1"), "AMD Software 26.11.2"),
            (windows(arc, XPU, build="19045", driver=NEW_INTEL), "Windows 11"),
            (windows(arc, XPU, driver="31.0.101.1"), "Intel's graphics driver 32.0.101.8801"),
        ):
            with self.subTest(words):
                self.assertRegex(found.refused, words)

    def linux(self, gfx="gfx1100", platform=ROCM, name="Radeon", **facts):
        card = dict(adapter(name, "intel" if platform == XPU else "amd"), gfx=gfx)
        module = dict(loaded="1", installed="1")
        inventory = dict(
            os_release=dict(ID="ubuntu", VERSION_ID="26.04", PRETTY_NAME="Ubuntu 26.04.1 LTS"),
            kernel="7.0.0",
            packages={"amdgpu-core": "1:31.60.0", "amdgpu-dkms": "1"},
            modules=dict(amdgpu=module, xe=module),
            kfd=True,
            render_nodes=("renderD128",),
        )
        with (
            mock.patch.object(vendor, "linux_image_adapters", return_value=[card]),
            mock.patch.object(
                vendor, "linux_platform_inventory", return_value=dict(inventory, **facts)
            ),
        ):
            return gpu_route.admit("Linux", platform, [card])

    def test_linux_tries_what_amd_does_not_list(self):
        self.assertFalse(self.linux().trial)
        for name, found in (
            ("inbox driver", self.linux(packages={})),
            ("newer driver", self.linux(packages={"amdgpu-core": "1:31.70.1", "amdgpu-dkms": "1"})),
            ("Fedora", self.linux(os_release=dict(ID="fedora", VERSION_ID="43"), packages={})),
            ("Arch", self.linux(os_release=dict(ID="arch"), packages={})),
            ("RX 6700", self.linux("gfx1031")),
            ("RX 5700", self.linux("gfx1010")),
            ("Arc on Fedora", self.linux(None, XPU, "Arc A770", os_release=dict(ID="fedora"))),
        ):
            with self.subTest(name):
                self.assertEqual((found.refused, found.trial), ("", True))
        self.assertIn("/dev/kfd", self.linux(kfd=False).refused)
        module = dict(amdgpu=dict(loaded="1", installed="2"))
        self.assertIn("restart the computer", self.linux(modules=module).refused)
        self.assertIn("not supported", self.linux("gfx803").refused)

    def test_python_3_10_has_no_amd_or_intel_build(self):
        with mock.patch.object(gpu_route, "python_bundle_supported", return_value=False):
            self.assertIn("Python 3.11", windows(adapter("Radeon RX 7900 XTX")).refused)
        with (
            mock.patch.object(rocm_installer, "python_bundle_supported", return_value=False),
            mock.patch.object(rocm_installer, "detect_rocm_targets", return_value=["gfx1100"]),
            mock.patch.dict(os.environ, TORCH_PLATFORM=""),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertIsNone(rocm_installer.automatic_rocm_plan("Linux", "rocm6.2"))
            with self.assertRaisesRegex(RuntimeError, "Python 3.11"):
                rocm_installer.automatic_rocm_plan("Linux", "rocm6.2", force=True)

    def test_only_a_named_runtime_stops_the_start(self):
        automatic = SimpleNamespace(cpu=False, _user_torch_platform=None, rocm10=False)
        self.assertFalse(gpu_route.explicit_choice(automatic))
        with mock.patch.dict(os.environ), self.assertLogs(level="WARNING") as logged:
            self.assertEqual(gpu_route.use_cpu(automatic, "Update the driver"), "cpu")
            self.assertEqual(os.environ["TORCH_PLATFORM"], "cpu")
        self.assertTrue(automatic.cpu)
        self.assertIn("Update the driver", logged.output[0])
        named = SimpleNamespace(cpu=False, _user_torch_platform=None, rocm10=True)
        self.assertTrue(gpu_route.explicit_choice(named))
        with self.assertRaisesRegex(SystemExit, "Update the driver"):
            gpu_route.use_cpu(named, "Update the driver", explicit=True)
        self.assertFalse(named.cpu)


class InstalledPackagesTests(unittest.TestCase):
    def probe(self, gpu, cpu):
        """Pretend an installed ROCm PyTorch whose GPU and plain CPU checks end so."""

        def run(backend):
            result = cpu if backend == "cpu" else gpu
            if isinstance(result, Exception):
                raise result
            return result

        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.dict(os.environ, TORCH_PLATFORM=""))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(mock.patch.object(runtime_support, "_run_torch_probe", run))
        stack.enter_context(
            mock.patch.object(runtime_support, "_bundle_identity", return_value=None)
        )
        stack.enter_context(
            mock.patch.object(
                runtime_support.importlib.metadata, "version", return_value="2.15.0+rocm10.2.0"
            )
        )

    def test_a_cut_off_amd_install_is_completed(self):
        missing = RuntimeError("ModuleNotFoundError: No module named 'torchvision'")
        for cpu in (missing, None):
            with self.subTest(cpu=cpu):
                self.probe(missing, cpu)
                self.assertIsNone(runtime_support.inspect_installed_rocm("Windows"))
                self.assertIsNone(gpu_route.installed_gpu_problem("Windows"))

    def test_a_gpu_that_fails_with_good_packages_is_reported_not_reinstalled(self):
        self.probe(RuntimeError("Traceback\nRuntimeError: HIP error: x"), dict(cpu="cpu"))
        with self.assertRaisesRegex(runtime_support.GpuUnusable, "HIP error: x.*--repair"):
            runtime_support.inspect_installed_rocm("Windows")
        self.assertIn("HIP error: x", gpu_route.installed_gpu_problem("Windows"))
        self.assertIn("HIP error: x", gpu_route.installed_result(ROCM, "Windows"))
        self.assertIsNone(runtime_support.inspect_installed_rocm("Windows", repair=True))

    def test_packages_that_do_not_load_after_an_install_name_the_repair(self):
        self.probe(RuntimeError("DLL load failed"), RuntimeError("DLL load failed"))
        with self.assertRaisesRegex(SystemExit, "--repair.*Repair and restart"):
            gpu_route.installed_result(ROCM, "Windows")


class PackageInstallTests(unittest.TestCase):
    def test_a_folder_too_deep_for_windows_stops_before_the_download(self):
        rocm, other = [SimpleNamespace(name="rocm_sdk_core")], [SimpleNamespace(name="torch")]
        deep, usual = "C:\\" + "a" * 110, "C:\\" + "a" * 95
        with self.assertRaisesRegex(package_plan.InstallError, "shorter folder"):
            package_plan.require_path_room(rocm, deep, long_paths=False)
        package_plan.require_path_room(other, deep, long_paths=False)
        package_plan.require_path_room(rocm, usual, long_paths=False)
        package_plan.require_path_room(rocm, deep, long_paths=True)

    def test_a_failed_download_names_what_to_check(self):
        def fail(command, check):
            raise subprocess.CalledProcessError(1, command)

        with self.assertRaisesRegex(package_plan.InstallError, "internet.*HTTPS_PROXY.*disk"):
            package_plan.resolve_packages((), runner=fail)


@unittest.skipUnless(os.name == "nt", "Windows PowerShell")
class DisplayNameTests(unittest.TestCase):
    def test_a_name_in_the_pcs_language_does_not_break_the_driver_query(self):
        real = subprocess.run

        def run(command, **options):
            head = command[-1].split("$drivers")[0]
            name = "[string][char]0x0411 + [char]0x3042"
            query = (
                head + "@{build='26200'; drivers=@(@{DeviceName=" + name + "})} | ConvertTo-Json"
            )
            return real([*command[:-1], query], **options)

        with (
            mock.patch.dict(os.environ, PYTHONUTF8="1"),
            mock.patch.object(vendor.subprocess, "run", run),
        ):
            found = vendor.windows_driver_inventory()
        self.assertEqual(found["drivers"][0]["DeviceName"], "\u0411\u3042")


class LauncherTests(unittest.TestCase):
    def test_python_versions_without_packages_are_named_before_anything_installs(self):
        self.assertIsNone(startup_options.python_problem((3, 10)))
        self.assertIsNone(startup_options.python_problem((3, 14)))
        for version in ((3, 9), (3, 15)):
            self.assertIn("Python 3.10 to 3.14", startup_options.python_problem(version))

    def test_a_venv_without_pip_gets_it_or_says_how(self):
        def answers(*codes):
            results = [SimpleNamespace(returncode=code) for code in codes]
            return mock.patch.object(bootstrap_lock.subprocess, "run", side_effect=results)

        with contextlib.redirect_stdout(io.StringIO()):
            with answers(0) as run:
                bootstrap_lock.ensure_pip()
            self.assertEqual(run.call_count, 1)
            with answers(1, 0) as run:
                bootstrap_lock.ensure_pip()
            self.assertIn("ensurepip", run.call_args.args[0])
            with answers(1, 1), self.assertRaisesRegex(SystemExit, "python3-venv"):
                bootstrap_lock.ensure_pip()

    def test_a_first_start_without_internet_ends_with_a_sentence(self):
        def run(command, **options):
            if "download" in command:
                raise subprocess.CalledProcessError(1, command)
            return SimpleNamespace(returncode=0)

        with (
            mock.patch.object(bootstrap_lock.subprocess, "run", run),
            self.assertRaisesRegex(SystemExit, "internet connection.*HTTPS_PROXY"),
        ):
            bootstrap_lock.install_bootstrap(".", force=True)


class GitTransportTests(unittest.TestCase):
    def test_a_clone_arrives_and_a_dead_server_is_given_up(self):
        import pygit2

        with (
            tempfile.TemporaryDirectory() as folder,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            source, target = Path(folder) / "source", Path(folder) / "copy ü"
            repo = pygit2.init_repository(str(source))
            author = pygit2.Signature("t", "t@example.com")
            tree = repo.TreeBuilder().write()
            commit = repo.create_commit("HEAD", author, author, "c", tree, [])
            repo.free()
            git_transport.bounded_git_operation("clone", target, str(source))
            copy = pygit2.Repository(str(target))
            self.assertEqual(copy.head.target, commit)
            copy.free()
            with self.assertRaisesRegex(RuntimeError, "clone failed: ."):
                git_transport.bounded_git_operation("clone", Path(folder) / "b", folder + "/none")
            with socket.create_server(("127.0.0.1", 0)) as server:
                url = f"http://127.0.0.1:{server.getsockname()[1]}/x"
                with (
                    mock.patch.dict(os.environ, NO_PROXY="127.0.0.1"),
                    self.assertRaisesRegex(TimeoutError, "no progress"),
                ):
                    git_transport.bounded_git_operation("clone", Path(folder) / "c", url, timeout=3)

    def test_a_slow_transfer_that_goes_on_is_not_ended(self):
        # Six lines half a second apart: longer than the limit in all, never without progress.
        code = "import time\nfor n in range(6): print('progress', n, flush=True); time.sleep(0.5)\n"
        with tempfile.TemporaryDirectory() as folder:
            worker = Path(folder) / "worker.py"
            worker.write_text(code)
            with mock.patch.object(git_transport, "__file__", str(worker)):
                git_transport.bounded_git_operation("fetch", folder, "origin", timeout=2.5)

    def test_git_uses_the_proxy_pip_uses(self):
        url = "https://github.com/x/y"
        with mock.patch.dict(os.environ, {"HTTPS_PROXY": "http://proxy:3128", "NO_PROXY": "local"}):
            self.assertEqual(git_transport.proxy_for(url), "http://proxy:3128")
            self.assertIsNone(git_transport.proxy_for("https://local/x"))
            self.assertIsNone(git_transport.proxy_for(str(Path.cwd())))
        with mock.patch.dict(os.environ, {"HTTPS_PROXY": "proxy:3128", "NO_PROXY": ""}):
            self.assertEqual(git_transport.proxy_for(url), "http://proxy:3128")


class JitToolchainTests(unittest.TestCase):
    def test_without_a_terminal_the_start_goes_on_and_names_the_command(self):
        def run(command, check):
            commands.append(command)
            raise subprocess.CalledProcessError(1, command)

        commands, printed = [], io.StringIO()
        fakes = dict(
            sys=SimpleNamespace(
                platform="linux", version_info=sys.version_info, executable="python3", stdin=None
            ),
            shutil=SimpleNamespace(which=lambda name: name if name == "apt-get" else None),
            os=SimpleNamespace(environ={}, geteuid=lambda: 1000),
            subprocess=SimpleNamespace(run=run, CalledProcessError=subprocess.CalledProcessError),
        )
        with (
            mock.patch.multiple(linux_gpu_prerequisites, **fakes),
            mock.patch("importlib.util.find_spec", return_value=object()),
            contextlib.redirect_stdout(printed),
        ):
            linux_gpu_prerequisites.ensure_gpu_jit_toolchain(enabled=True)
        self.assertEqual(commands, [["sudo", "-n", "apt-get", "update"]])
        self.assertIn("sudo apt-get install gcc", printed.getvalue())


@unittest.skipUnless(os.name == "nt", "Windows PowerShell")
class PrerequisiteTests(unittest.TestCase):
    def test_a_program_that_writes_an_error_does_not_end_the_check(self):
        script = Path(gpu_route.__file__).with_name("install_prerequisites.ps1")
        text = script.read_text(encoding="utf-8")
        start = text.index("function Invoke-Quiet")
        function = text[start : text.index("function Test-Python")]
        # What Windows' own "python" does on a PC without Python.
        program = "$found = Invoke-Quiet $env:ComSpec @('/c', 'echo not found 1>&2 & exit 9009')"
        code = f"$ErrorActionPreference = 'Stop'\n{function}\n{program}\n'went on ' + $LASTEXITCODE"
        done = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", code],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=60,
        )
        self.assertIn("went on 9009", done.stdout)
        # Every program goes through it.
        self.assertEqual(text.replace(function, "").count("2>$null"), 0)


if __name__ == "__main__":
    unittest.main()
