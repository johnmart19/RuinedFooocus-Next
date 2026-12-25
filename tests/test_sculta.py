"""Sculta: the verified runtime install, the scripts and CLI calls each mesh tool
makes, the size limits checked before a run, and the API that saves results to the
Library. The Sculta program itself is stood in for; nothing is downloaded."""

import hashlib
import io
import json
import struct
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.backends.sculta import runner, runtime
from ruinedfooocus.features.image_processing import mesh_tools


def _glb(triangles, indexed=True, extra_bytes=0):
    """A GLB whose JSON chunk declares ``triangles`` triangles (no real buffers)."""
    if indexed:
        accessors = [{"count": triangles}, {"count": triangles * 3}]
        primitive = {"attributes": {"POSITION": 0}, "indices": 1}
    else:
        accessors = [{"count": triangles * 3}]
        primitive = {"attributes": {"POSITION": 0}}
    document = json.dumps(
        {
            "asset": {"version": "2.0"},
            "accessors": accessors,
            "meshes": [{"primitives": [primitive]}],
        }
    ).encode()
    document += b" " * (-len(document) % 4)
    body = struct.pack("<II", len(document), 0x4E4F534A) + document + b"\0" * extra_bytes
    return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body


def _zip(files):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as bundle:
        for name, content in files.items():
            bundle.writestr(name, content)
    return data.getvalue()


class _Response:
    def __init__(self, *, payload=None, text="", content=b""):
        self.payload, self.text, self.content = payload, text, content
        self.status_code, self.headers = 200, {"content-length": str(len(content))}
        stream = io.BytesIO(content)
        self.raw = SimpleNamespace(read1=lambda size, decode_content=True: stream.read1(size))

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload

    def iter_content(self, size):
        for start in range(0, len(self.content), size):
            yield self.content[start : start + size]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class RuntimeInstallTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name) / "sculta"
        online = patch(
            "ruinedfooocus.features.models.component_status.started_offline", return_value=False
        )
        online.start()
        self.addCleanup(online.stop)
        for item in (
            patch.object(runtime, "root", return_value=self.root),
            patch("platform.system", return_value="Windows"),
            patch("platform.machine", return_value="AMD64"),
        ):
            item.start()
            self.addCleanup(item.stop)
        runtime._set(phase="idle", message="", done=0, total=0, error=None)

    def release(self, archive, digest=None, listed=None, tag="v0.4.7"):
        name = "sculta-windows-x86_64.zip"
        good = hashlib.sha256(archive).hexdigest()
        release = {
            "tag_name": tag,
            "assets": [
                {
                    "name": name,
                    "size": len(archive),
                    "digest": f"sha256:{digest or good}",
                    "browser_download_url": "https://example.invalid/archive",
                },
                {
                    "name": "sculta-windows-x86_64.sha256",
                    "size": 100,
                    "digest": "sha256:00",
                    "browser_download_url": "https://example.invalid/checksums",
                },
            ],
        }
        checksums = f"{listed or good}  {name}\n0000  sculta-server-windows-x86_64.zip\n"

        def get(url, **kwargs):
            if url == runtime.RELEASE_API:
                return _Response(payload=release)
            if url.endswith("checksums"):
                return _Response(text=checksums)
            return _Response(content=archive)

        return patch("requests.get", side_effect=get)

    def test_assets_match_the_release_names_per_platform(self):
        self.assertEqual(runtime.asset_name("Windows", "AMD64"), "sculta-windows-x86_64.zip")
        self.assertEqual(runtime.asset_name("Windows", "ARM64"), "sculta-windows-x86_64.zip")
        self.assertEqual(runtime.asset_name("Linux", "x86_64"), "sculta-linux-x86_64-musl.tar.gz")
        self.assertEqual(runtime.asset_name("Linux", "aarch64"), "sculta-linux-aarch64-musl.tar.gz")
        self.assertEqual(runtime.asset_name("Darwin", "arm64"), "sculta-macos-aarch64.tar.gz")
        self.assertIsNone(runtime.asset_name("FreeBSD", "amd64"))

    def test_a_verified_archive_is_installed_and_recorded(self):
        archive = _zip({"sculta.exe": b"cli", "sculta-mcp.exe": b"mcp"})
        with self.release(archive):
            info = runtime.install()
        self.assertEqual(info["tag"], "v0.4.7")
        self.assertEqual(runtime.cli_path(), self.root / "v0.4.7" / "sculta.exe")
        self.assertEqual(runtime.cli_path().read_bytes(), b"cli")
        self.assertEqual(runtime.status()["phase"], "ready")
        self.assertEqual(list(self.root.glob(".staging-*")), [])

    def test_an_update_replaces_the_previous_release(self):
        with self.release(_zip({"sculta.exe": b"old"}), tag="v0.4.6"):
            runtime.install()
        with self.release(_zip({"sculta.exe": b"new"}), tag="v0.4.7"):
            runtime.install()
        self.assertEqual(runtime.cli_path().read_bytes(), b"new")
        self.assertFalse((self.root / "v0.4.6").exists())

    def test_a_download_that_does_not_match_its_digest_is_discarded(self):
        archive = _zip({"sculta.exe": b"cli"})
        wrong = "ab" * 32
        with self.release(archive, digest=wrong, listed=wrong):
            with self.assertRaises(ValueError):
                runtime.install()
        self.assertIsNone(runtime.installed())
        self.assertEqual(runtime.status()["phase"], "failed")
        self.assertIn("SHA-256", runtime.status()["error"])

    def test_the_two_published_checksums_must_agree(self):
        archive = _zip({"sculta.exe": b"cli"})
        with self.release(archive, listed="cd" * 32):
            with self.assertRaises(ValueError) as caught:
                runtime.install()
        self.assertIn("disagree", str(caught.exception))
        self.assertIsNone(runtime.installed())

    def test_an_archive_writing_outside_its_folder_is_refused(self):
        archive = _zip({"../escape.exe": b"x", "sculta.exe": b"cli"})
        with self.release(archive):
            with self.assertRaises(ValueError):
                runtime.install()
        self.assertFalse((self.root.parent / "escape.exe").exists())
        self.assertIsNone(runtime.installed())

    def test_an_odd_release_tag_is_not_used_as_a_folder(self):
        with self.release(_zip({"sculta.exe": b"cli"}), tag="../x"):
            with self.assertRaises(ValueError):
                runtime.install()
        self.assertIsNone(runtime.installed())

    def test_only_one_install_runs_at_a_time(self):
        self.assertTrue(runtime.claim())
        self.assertFalse(runtime.claim())
        runtime._set(phase="ready")
        self.assertTrue(runtime.claim())


class ScriptTests(unittest.TestCase):
    def test_decimate_keeps_the_chosen_share(self):
        self.assertEqual(
            runner.script("decimate", "source.glb", {"percent": 25}),
            'model = load("source.glb") | decimate(ratio=0.2500)\n',
        )
        # Out-of-range and unreadable values fall back inside the limits.
        self.assertIn("ratio=0.9900", runner.script("decimate", "s.glb", {"percent": 500}))
        self.assertIn("ratio=0.5000", runner.script("decimate", "s.glb", {"percent": "x"}))

    def test_unwrap_replaces_the_stale_texture(self):
        text = runner.script("unwrap", "source.obj", {"angle": 30, "margin": 0.02})
        self.assertIn('| mat("rf_unwrapped"', text)
        self.assertIn("| unwrap(angle=30, margin=0.02)", text)

    def test_export_declares_its_unit_and_scale(self):
        text = runner.script("export", "source.stl", {"unit": "in"}, scale=2.5)
        self.assertEqual(text, 'units("in")\nmodel = load("source.stl") | scale(2.5, 2.5, 2.5)\n')
        self.assertTrue(
            runner.script("export", "s.glb", {"unit": "parsec"}).startswith('units("mm")')
        )

    def test_result_suffixes(self):
        self.assertEqual(runner.output_suffix("decimate", {}), ".glb")
        self.assertEqual(runner.output_suffix("export", {"format": "3MF"}), ".3mf")
        self.assertEqual(runner.output_suffix("export", {"format": "fbx"}), ".step")
        self.assertEqual(runner.output_suffix("render", {}), ".png")
        self.assertIsNone(runner.output_suffix("inspect", {}))


class SourceLimitTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.dir = Path(self.folder.name)

    def write(self, name, data):
        path = self.dir / name
        path.write_bytes(data)
        return path

    def test_triangles_are_read_from_the_glb_header(self):
        self.assertEqual(runner.glb_triangles(self.write("a.glb", _glb(1234))), 1234)
        self.assertEqual(runner.glb_triangles(self.write("b.glb", _glb(50, False))), 50)
        self.assertIsNone(runner.glb_triangles(self.write("c.glb", b"not a glb")))

    def test_meshes_over_sculta_budgets_are_refused_before_a_run(self):
        runner.check_source(self.write("ok.glb", _glb(200_000)))
        with self.assertRaisesRegex(runner.ScultaError, "200,001"):
            runner.check_source(self.write("dense.glb", _glb(200_001)))
        big = self.dir / "big.stl"
        with big.open("wb") as f:
            f.truncate(runner.MAX_IMPORT_BYTES + 1)
        with self.assertRaisesRegex(runner.ScultaError, "32 MB"):
            runner.check_source(big)
        with self.assertRaisesRegex(runner.ScultaError, "GLB, OBJ and STL"):
            runner.check_source(self.write("splat.ply", b"ply"))
        with self.assertRaises(runner.ScultaError) as missing:
            runner.check_source(self.dir / "gone.glb")
        self.assertEqual(missing.exception.status, 404)


INSPECT = {
    "invariants": {
        "tris": 3968,
        "verts": 1986,
        "watertight": True,
        "boundary_edges": 0,
        "non_manifold_edges": 0,
        "components": 1,
        "size": [2.0, 2.0, 4.0],
        "volume": 4.17,
        "surface_area": 12.54,
    },
    "ok": True,
    "part": "source",
    "unit": "m",
}


class RunTests(unittest.TestCase):
    """runner.run with a stand-in for the Sculta program: what it is asked to do,
    and where its results go."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.dir = Path(self.folder.name)
        self.source = self.dir / "model.glb"
        self.source.write_bytes(_glb(100))
        self.calls = []
        cli = self.dir / "sculta.exe"
        cli.write_bytes(b"")
        for item in (
            patch.object(runtime, "cli_path", return_value=cli),
            patch.object(runner, "_execute", side_effect=self.fake_execute),
        ):
            item.start()
            self.addCleanup(item.stop)
        self.exit_code = 0
        self.output = "OK [1ms] parts=1\n- model: V=4 F=4 WT=ok\nWARN: part 'model' is open"

    def fake_execute(self, args, workdir, run_id, timeout, cancelled, locale):
        workdir = Path(workdir)
        script = workdir / "job.sculta"
        self.calls.append((args[1:], script.read_text() if script.exists() else None))
        self.assertTrue((workdir / ("source" + self.source.suffix)).is_file())
        if args[1] == "inspect":
            return 0, "\n" + json.dumps(INSPECT)
        if self.exit_code == 0:
            (workdir / args[args.index("--out") + 1]).write_bytes(b"mesh")
        return self.exit_code, self.output

    def target(self, suffix):
        return self.dir / "outputs" / f"result{suffix}"

    def test_decimate_writes_a_glb_where_the_caller_says(self):
        result = runner.run("decimate", self.source, {"percent": 30}, target_for=self.target)
        self.assertEqual(result.files, [self.dir / "outputs" / "result.glb"])
        self.assertEqual(result.files[0].read_bytes(), b"mesh")
        args, script = self.calls[0]
        self.assertEqual(
            args, ["eval", "--no-strict", "--fs-root", ".", "--out", "result.glb", "job.sculta"]
        )
        self.assertIn("decimate(ratio=0.3000)", script)
        # The result is read back as Inspect reports it, not Sculta's status line.
        self.assertEqual(self.calls[1][0], ["inspect", "--json", "result.glb"])
        self.assertTrue(result.text.startswith("Triangles: 3,968\n"))

    def test_inspect_reports_without_saving(self):
        result = runner.run("inspect", self.source, target_for=self.target)
        self.assertEqual(result.files, [])
        self.assertEqual(self.calls[0][0], ["inspect", "--json", "source.glb"])
        # Titled with the user's file, not the private copy Sculta read.
        self.assertTrue(result.text.startswith("model.glb\nTriangles: 3,968\n"))
        self.assertIn("Watertight solid: yes", result.text)
        self.assertIn("Size: 2 × 2 × 4 m", result.text)
        self.assertEqual(result.report, INSPECT)

    def test_export_scales_the_longest_side_in_the_chosen_unit(self):
        options = {"format": "3mf", "unit": "mm", "longest_side": 120}
        result = runner.run("export", self.source, options, target_for=self.target)
        self.assertEqual(result.files[0].suffix, ".3mf")
        (inspect_args, _), (export_args, script) = self.calls
        self.assertEqual(inspect_args, ["inspect", "--json", "--unit", "mm", "source.glb"])
        self.assertEqual(export_args[:3], ["eval", "--unit", "mm"])
        # The stand-in reports 4 units on the longest side: 120 / 4 = 30.
        self.assertIn("| scale(30, 30, 30)", script)
        self.assertEqual(result.text, "Saved as 3MF. Size: 60 × 60 × 120 mm")

    def test_export_without_a_size_keeps_the_generated_scale(self):
        result = runner.run(
            "export", self.source, {"format": "step", "longest_side": 0}, target_for=self.target
        )
        (_export_args, script), (inspect_args, _) = self.calls
        self.assertNotIn("scale(", script)
        self.assertEqual(inspect_args, ["inspect", "--json", "--unit", "mm", "source.glb"])
        self.assertEqual(result.text, "Saved as STEP. Size: 2 × 2 × 4 mm")

    def test_render_passes_view_and_size(self):
        result = runner.run(
            "render", self.source, {"view": "iso", "size": 5000}, target_for=self.target
        )
        self.assertEqual(result.files[0].suffix, ".png")
        self.assertEqual(self.calls[0][0][:5], ["render", "--view", "iso", "--size", "2048"])
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(result.text, "")

    def test_sculta_errors_reach_the_user(self):
        self.exit_code = 1
        self.output = "ERR: line 1: load(): GLB exceeds max face budget (200000)"
        with self.assertRaisesRegex(runner.ScultaError, "200,000 triangles"):
            runner.run("decimate", self.source, target_for=self.target)
        self.output = "ERR: line 1: unknown op 'bogus'"
        with self.assertRaisesRegex(runner.ScultaError, "unknown op 'bogus'"):
            runner.run("decimate", self.source, target_for=self.target)
        self.assertFalse((self.dir / "outputs").exists())

    def test_runs_need_sculta_and_take_turns(self):
        with patch.object(runtime, "cli_path", return_value=None):
            with self.assertRaises(runner.ScultaError) as missing:
                runner.run("inspect", self.source)
        self.assertEqual(missing.exception.status, 409)
        with self.assertRaisesRegex(runner.ScultaError, "Unknown Sculta action"):
            runner.run("sculpt", self.source)
        runner._SLOT.acquire()
        try:
            with self.assertRaisesRegex(runner.ScultaError, "busy"):
                runner.run("inspect", self.source)
        finally:
            runner._SLOT.release()


class FallbackResultTests(unittest.TestCase):
    def test_the_fallback_keeps_the_number_height_and_origin_asked_for(self):
        import numpy as np

        from ruinedfooocus.core import mesh_export
        from ruinedfooocus.features.generation import mesh_tools_pipeline as mt
        from tests.test_mesh_tools import _parts_glb

        asked = {}

        def fake_run(action, source, options, *, target_for, **_kwargs):
            asked.update(options)
            return runner.RunResult(files=[_parts_glb(target_for(".glb"), [1])])

        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "m.glb"
            source.write_bytes(_glb(60_000))
            values = {"target_triangles": 15_000, "bake": False, "height_m": 1.5}
            with (
                patch.object(runner, "run", side_effect=fake_run),
                patch("tempfile.gettempdir", return_value=folder),
            ):
                [result] = mt.pipeline()._sculta("decimate", source, values, {})
            points = mesh_export.read(result.path).primitives[0].positions
        self.assertEqual(asked, {"percent": 25})
        np.testing.assert_allclose(points.min(0), [-0.375, 0, 0], atol=1e-6)
        self.assertAlmostEqual(float(points[:, 1].max()), 1.5, places=5)


class ExecuteTests(unittest.TestCase):
    """The real process handling, with Python standing in for Sculta."""

    def test_a_run_can_be_stopped(self):
        sleeper = [sys.executable, "-c", "import time; time.sleep(30)"]

        def stop():
            deadline = time.monotonic() + 20
            while not runner.cancel("r1") and time.monotonic() < deadline:
                time.sleep(0.05)

        stopper = threading.Thread(target=stop, daemon=True)
        started = time.monotonic()
        stopper.start()
        code, _output = runner._execute(sleeper, ".", "r1", 60, lambda: False, None)
        self.assertNotEqual(code, 0)
        self.assertLess(time.monotonic() - started, 25)
        stopper.join(5)
        self.assertNotIn("r1", runner._RUNS)

    def test_a_cancelled_or_slow_run_stops(self):
        sleeper = [sys.executable, "-c", "import time; time.sleep(30)"]
        with self.assertRaises(runner.ScultaError) as stopped:
            runner._execute(sleeper, ".", "r2", 60, lambda: True, None)
        self.assertEqual(stopped.exception.status, 409)
        with self.assertRaises(runner.ScultaError) as slow:
            runner._execute(sleeper, ".", "r3", 0.3, lambda: False, None)
        self.assertEqual(slow.exception.status, 504)

    def test_output_is_collected(self):
        code, output = runner._execute(
            [sys.executable, "-c", "print('OK [1ms] parts=1')"], ".", "r4", 60, lambda: False, None
        )
        self.assertEqual(code, 0)
        self.assertIn("OK [1ms] parts=1", output)


class EditorRowTests(unittest.TestCase):
    def setUp(self):
        from ruinedfooocus.features.generation import mesh_face

        patcher = patch.object(mesh_face, "image_models", return_value=["anima.safetensors"])
        self.image_models = patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_face_tool_needs_an_image_model(self):
        self.image_models.return_value = []
        rows = [row["template"] for row in mesh_tools.editor_rows()]
        self.assertNotIn("mesh:face", rows)
        self.assertIn("mesh:paint", rows)

    def test_gpu_tools_need_no_install_and_sculta_tools_offer_it(self):
        with patch.object(runtime, "installed", return_value=None):
            rows = mesh_tools.editor_rows()
        self.assertEqual(
            [row["template"] for row in rows],
            [
                "mesh:decimate",
                "mesh:unwrap",
                "mesh:face",
                "mesh:paint",
                "mesh:rig",
                "mesh:render",
                "sculta:inspect",
                "sculta:export",
            ],
        )
        state = {row["template"]: (row["installed"], row["missing"]) for row in rows}
        formats = {row["template"]: row["source_extensions"] for row in rows}
        self.assertNotIn(".gltf", formats["mesh:decimate"])
        self.assertIn(".gltf", formats["mesh:unwrap"])
        self.assertEqual(formats["sculta:export"], list(runner.SOURCE_SUFFIXES))
        render = next(row for row in rows if row["template"] == "mesh:render")
        shading = next(opt for opt in render["options"] if opt["name"] == "shading")
        self.assertEqual(set(shading["choices"]), {"texture", "clay", "normal", "depth"})
        self.assertEqual(state["mesh:decimate"], (True, []))
        self.assertEqual(state["sculta:export"], (False, ["Sculta"]))
        export = next(row for row in rows if row["template"] == "sculta:export")
        names = {option["name"]: option for option in export["options"]}
        self.assertEqual(names["format"]["choices"], list(runner.EXPORT_FORMATS))
        self.assertEqual(names["format"]["targets"], [{"template": "mesh_tools", "key": "format"}])

    def test_without_a_sculta_build_only_the_gpu_tools_remain(self):
        with patch.object(runtime, "asset_name", return_value=None):
            rows = mesh_tools.editor_rows()
        self.assertEqual(
            [row["template"] for row in rows],
            [
                "mesh:decimate",
                "mesh:unwrap",
                "mesh:face",
                "mesh:paint",
                "mesh:rig",
                "mesh:render",
            ],
        )


class RouteTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient

        from ruinedfooocus.server.app import create_server_app

        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.dir = Path(self.folder.name)
        self.outputs = self.dir / "outputs"
        manager = SimpleNamespace(
            model_paths={"temp_outputs_path": str(self.outputs), "cache_path": str(self.dir)}
        )
        self.source = self.dir / "model.glb"
        self.source.write_bytes(_glb(10))
        self.added = []
        browser = SimpleNamespace(add_image=lambda *args, **kwargs: self.added.append(args))
        for item in (
            patch("ruinedfooocus.app.state.path_manager", manager, create=True),
            patch.dict("ruinedfooocus.app.state.shared_cache", {"browser": browser}),
            patch(
                "ruinedfooocus.server.routes.media._resolve_allowed_file",
                side_effect=Path,
            ),
        ):
            item.start()
            self.addCleanup(item.stop)
        self.token = "sculta-token"
        app = create_server_app(
            SimpleNamespace(
                auth=None,
                session_token=self.token,
                guest=False,
                api=False,
                api_key=None,
                listen=None,
                port=7860,
                frontend_dist=None,
                cpu=True,
                offline=True,
            )
        )
        self.client = TestClient(app)
        self.headers = {"X-RF-Token": self.token}

    def test_the_picture_of_a_step_file_stops_with_its_export(self):
        runs = []

        def fake_run(action, source, options, *, run_id="", target_for, locale=None):
            runs.append((action, run_id))
            if action == "render":
                raise runner.ScultaError("Stopped.", 409)
            target = Path(target_for(".step"))
            target.parent.mkdir(parents=True)
            target.write_bytes(b"step")
            return runner.RunResult(files=[target], text="OK")

        with (
            patch.object(runner, "run", side_effect=fake_run),
            patch.object(runtime, "installed", return_value={"tag": "v"}),
        ):
            response = self.client.post(
                "/api/v1/sculta/run",
                headers=self.headers,
                json={"action": "export", "source": str(self.source), "run_id": "mine"},
            )
        # The export itself is kept.
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(runs, [("export", "mine"), ("render", "mine")])
        self.assertTrue(Path(response.json()["images"][0]["path"]).is_file())

    def test_a_result_is_saved_with_its_settings_and_listed(self):
        def fake_run(action, source, options, *, run_id, target_for, locale):
            target = Path(target_for(".glb"))
            target.parent.mkdir(parents=True)
            target.write_bytes(b"glb")
            return runner.RunResult(files=[target], text="OK")

        with (
            patch.object(runner, "run", side_effect=fake_run),
            patch.object(runtime, "installed", return_value={"tag": "v0.4.7"}),
        ):
            response = self.client.post(
                "/api/v1/sculta/run",
                headers=self.headers,
                json={"action": "decimate", "source": str(self.source), "options": {"percent": 40}},
            )
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        saved = Path(body["images"][0]["path"])
        self.assertEqual(body["images"][0]["kind"], "3d")
        self.assertTrue(saved.is_relative_to(self.outputs))
        sidecar = json.loads(saved.with_name(saved.name + ".json").read_text(encoding="utf-8"))
        self.assertEqual(sidecar["sculta_action"], "decimate")
        self.assertEqual(sidecar["sculta_options"], {"percent": 40})
        self.assertEqual(sidecar["sculta_version"], "v0.4.7")
        self.assertEqual(len(self.added), 1)
        self.assertEqual(json.loads(self.added[0][2]["parameters"])["source"], str(self.source))

    def test_errors_keep_their_status(self):
        with patch.object(runtime, "cli_path", return_value=None):
            response = self.client.post(
                "/api/v1/sculta/run",
                headers=self.headers,
                json={"action": "inspect", "source": str(self.source)},
            )
        self.assertEqual(response.status_code, 409)
        self.assertIn("not installed", response.json()["detail"])

    def test_status_and_a_single_install(self):
        with patch.object(runtime, "installed", return_value=None):
            status = self.client.get("/api/v1/sculta", headers=self.headers).json()
        self.assertIsNone(status["runtime"])
        self.assertEqual(status["license"], "GPL-3.0-or-later")
        with (
            patch.object(runtime, "claim", side_effect=[True, False]),
            patch.object(runtime, "install"),
        ):
            first = self.client.post("/api/v1/sculta/runtime/install", headers=self.headers)
            second = self.client.post("/api/v1/sculta/runtime/install", headers=self.headers)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 409)


if __name__ == "__main__":
    unittest.main()
