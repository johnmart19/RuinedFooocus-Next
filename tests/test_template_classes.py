"""ComfyUI's class of each official template's model file."""

import io
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from ruinedfooocus.backends.comfy import template_classes as tc


def template(name, url, loader="UNETLoader"):
    return {"nodes": [{"type": loader, "properties": {"models": [{"name": name, "url": url}]}}]}


class TemplateClassTests(unittest.TestCase):
    def test_main_model_file_comes_from_the_loader_node_models_list(self):
        document = {
            "nodes": [
                {
                    "type": "VAELoader",
                    "properties": {"models": [{"name": "vae.safetensors", "url": "u"}]},
                }
            ],
            "definitions": {
                "subgraphs": [template("m.safetensors", "https://h/m.safetensors?x=1")]
            },
        }
        self.assertEqual(
            tc.model_file(document),
            {"name": "m.safetensors", "url": "https://h/m.safetensors", "loader": "UNETLoader"},
        )
        self.assertIsNone(tc.model_file(template("m.gguf", "u")))

    def test_generate_classifies_each_file_once_and_infers_gated_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base = dict(mediaType="image", openSource=True)
            index = [
                {
                    "templates": [
                        dict(base, name="a", models=["Klein"]),
                        dict(base, name="b"),
                        dict(base, name="gated", models=["Klein"]),
                        dict(base, name="lone", models=["Other"]),
                        dict(base, name="api", openSource=False),
                        dict(name="audio_t2a", mediaType="audio", openSource=True),
                        dict(name="video", mediaType="video", openSource=True),
                    ]
                }
            ]
            (root / "index.json").write_text(json.dumps(index), encoding="utf-8")
            files = (
                ("a", "u1"),
                ("b", "u1"),
                ("audio_t2a", "u1"),
                ("gated", "u2"),
                ("lone", "u4"),
                ("api", "u3"),
            )
            for name, url in files:
                (root / f"{name}.json").write_text(
                    json.dumps(template(f"{name}.safetensors", url)), encoding="utf-8"
                )
            fetched = []

            def fetch(url):
                fetched.append(url)
                if url in ("u2", "u4"):
                    raise PermissionError("gated")
                return {"header": url}

            rows = tc.generate(root, fetch=fetch, classify=lambda h: "Anima", log=lambda *_: None)
        # A gated file takes the class of templates with the same ComfyUI model labels.
        self.assertEqual(sorted(rows), ["a", "audio_t2a", "b", "gated"])
        self.assertEqual(rows["a"], {"class": "Anima", "file": "a.safetensors"})
        self.assertEqual(rows["gated"], {"class": "Anima", "file": "gated.safetensors"})
        self.assertEqual(fetched, ["u1", "u2", "u4"])

    def test_remote_header_reads_only_the_header_bytes(self):
        header = {"w": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]}}
        body = json.dumps(header).encode()
        requested = []

        class Session:
            def get(self, url, headers, timeout, stream):
                assert stream
                requested.append(headers["Range"])
                content = struct.pack("<Q", len(body)) if headers["Range"] == "bytes=0-7" else body
                response = MagicMock()
                response.__enter__.return_value = response
                response.status_code = 206
                response.headers = {"Content-Range": headers["Range"].replace("=", " ") + "/1024"}
                response.raw = io.BytesIO(content)
                return response

        with patch("huggingface_hub.utils.build_hf_headers", return_value={}):
            self.assertEqual(tc.remote_header("u", session=Session()), header)
        self.assertEqual(requested, ["bytes=0-7", f"bytes=8-{7 + len(body)}"])

    def test_a_template_update_rebuilds_the_map_once_in_the_background(self):
        started = []

        class Thread:
            def __init__(self, target, name, daemon):
                started.append(name)

            def start(self):
                pass

        tc._refresh["started"] = False
        try:
            with (
                patch.object(tc, "freshness", return_value="stale"),
                patch("importlib.util.find_spec", return_value=object()),
            ):
                self.assertFalse(tc.ensure_current(offline=True, start=Thread))
                self.assertTrue(tc.ensure_current(offline=False, start=Thread))
                self.assertFalse(tc.ensure_current(offline=False, start=Thread))
            with patch.object(tc, "freshness", return_value="current"):
                self.assertFalse(tc.ensure_current(offline=False, start=Thread))
        finally:
            tc._refresh["started"] = False
        self.assertEqual(started, ["template-classes"])

    def test_no_rebuild_where_comfyui_cannot_be_imported(self):
        # Tests and tools: classifying would fail on every template after fetching it.
        started = []
        tc._refresh["started"] = False
        try:
            with (
                patch.object(tc, "freshness", return_value="stale"),
                patch("importlib.util.find_spec", return_value=None),
            ):
                self.assertFalse(
                    tc.ensure_current(offline=False, start=lambda **kw: started.append(kw))
                )
        finally:
            tc._refresh["started"] = False
        self.assertEqual(started, [])

    def test_an_update_keeps_the_closest_earlier_map_until_the_rebuild(self):
        import tempfile

        def write(folder, name, templates, comfy, rows):
            path = Path(folder) / name
            path.write_text(
                json.dumps(
                    {"versions": {"templates": templates, "comfy": comfy}, "templates": rows}
                ),
                encoding="utf-8",
            )
            return path

        with tempfile.TemporaryDirectory() as folder:
            old = write(folder, "template-classes-1.json", "1", "aaa", {"t": {"class": "SDXL"}})
            bundled = Path(folder) / "missing.json"
            cases = (
                ({"templates": "1", "comfy": "aaa"}, "current"),
                ({"templates": "1", "comfy": "bbb"}, "comfy"),
                ({"templates": "2", "comfy": "bbb"}, "stale"),
            )
            for current, expected in cases:
                with (
                    self.subTest(current=current),
                    patch.object(tc, "versions", return_value=current),
                    patch.object(tc, "bundled_path", return_value=bundled),
                    patch.object(tc, "cache_path", return_value=Path(folder) / "new.json"),
                ):
                    tc.load.cache_clear()
                    self.assertEqual(tc.load(), {"t": {"class": "SDXL"}})
                    self.assertEqual(tc.freshness(), expected)
            old.unlink()
            with (
                patch.object(tc, "versions", return_value={"templates": "2", "comfy": "b"}),
                patch.object(tc, "bundled_path", return_value=bundled),
                patch.object(tc, "cache_path", return_value=Path(folder) / "new.json"),
            ):
                tc.load.cache_clear()
                self.assertEqual((tc.load(), tc.freshness()), ({}, "missing"))
        tc.load.cache_clear()

    def test_a_lost_connection_does_not_empty_the_map_for_good(self):
        import requests

        current = {"templates": "2", "comfy": "bbb"}
        row = {"class": "Anima", "file": "a.safetensors"}
        with tempfile.TemporaryDirectory() as folder:
            root, new = Path(folder) / "t", Path(folder) / "new.json"
            root.mkdir()
            names = ("a", "b", "gone")
            index = [{"templates": [dict(name=name, mediaType="image") for name in names]}]
            (root / "index.json").write_text(json.dumps(index), encoding="utf-8")
            for name in names:
                document = template(f"{name}.safetensors", name)
                (root / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")
            bundled = Path(folder) / "bundled.json"
            earlier = {"versions": {"templates": "1"}, "templates": {"a": row, "gone": row}}
            bundled.write_text(json.dumps(earlier), encoding="utf-8")
            online = [False]

            def fetch(url):
                if url == "a" and not online[0]:
                    raise requests.ConnectionError("no route")
                if url == "gone":
                    raise PermissionError("gated")
                return url

            with (
                patch.object(tc, "versions", return_value=current),
                patch.object(tc, "bundled_path", return_value=bundled),
                patch.object(tc, "cache_path", return_value=new),
                patch("ruinedfooocus.backends.comfy.workflow_templates.rf_templates_root"),
            ):
                from ruinedfooocus.backends.comfy import workflow_templates

                workflow_templates.rf_templates_root.return_value = None
                options = dict(fetch=fetch, classify=lambda _h: "SDXL", log=lambda *_: None)
                tc.load.cache_clear()
                tc.regenerate(root, **options)
                # The earlier answer stays for the file out of reach, and it is asked again.
                self.assertEqual(sorted(tc.load()), ["a", "b"])
                self.assertEqual(tc.load()["a"], row)
                self.assertEqual(tc.freshness(), "comfy")
                online[0] = True
                tc.regenerate(root, **options)
                self.assertEqual(tc.load()["a"]["class"], "SDXL")
                self.assertEqual(tc.freshness(), "current")
        tc.load.cache_clear()

    def test_a_busy_host_is_asked_again_and_a_closed_door_is_not(self):
        import requests

        for status, again in ((429, True), (503, True), (401, False), (404, False)):
            error = requests.HTTPError(response=SimpleNamespace(status_code=status))
            self.assertEqual(tc._out_of_reach(error), again, status)

    def test_a_model_file_not_downloaded_yet_is_named_by_its_template(self):
        rows = {
            "image_anima_base_v1": {"class": "Anima", "file": "anima-base-v1.0.safetensors"},
            "image_no_file": {"class": "Flux"},
        }
        with patch.object(tc, "load", return_value=rows):
            self.assertEqual(tc.class_for_file("Anima-Base-v1.0.safetensors"), "Anima")
            self.assertEqual(tc.class_for_file("sub/anima-base-v1.0.safetensors"), "Anima")
            self.assertIsNone(tc.class_for_file("unknown.safetensors"))

    def test_the_template_that_ships_a_file_prefers_an_official_one(self):
        rows = {
            "rf_anima": {"class": "Anima", "file": "anima.safetensors"},
            "image_anima_b": {"class": "Anima", "file": "anima.safetensors"},
            "image_anima_a": {"class": "Anima", "file": "Anima.safetensors"},
        }
        with patch.object(tc, "load", return_value=rows):
            self.assertEqual(tc.template_for_file("anima.safetensors"), "image_anima_a")
            self.assertIsNone(tc.template_for_file("other.safetensors"))

    def test_rfs_own_templates_come_from_this_rf_not_from_a_kept_map(self):
        with tempfile.TemporaryDirectory() as folder:
            bundled = Path(folder) / "bundled.json"
            rows = {"rf_new": {"class": "Song", "file": "new.safetensors"}, "official": {}}
            bundled.write_text(json.dumps({"templates": rows}), encoding="utf-8")
            kept = {"official": {"class": "Song", "file": "a"}, "rf_gone": {"class": "Old"}}
            with patch.object(tc, "bundled_path", return_value=bundled):
                self.assertEqual(
                    tc._with_own(kept),
                    {"official": kept["official"], "rf_new": rows["rf_new"]},
                )
            with patch.object(tc, "bundled_path", return_value=Path(folder) / "none.json"):
                self.assertEqual(tc._with_own(kept), kept)

    def test_bundled_map_covers_the_installed_template_data(self):
        document = json.loads(tc.bundled_path().read_text(encoding="utf-8"))
        self.assertGreater(len(document["templates"]), 100)
        self.assertEqual(document["templates"]["image_anima_base_v1"]["class"], "Anima")
        self.assertEqual(document["templates"]["image_sdxl_simple"]["class"], "SDXL")


if __name__ == "__main__":
    unittest.main()
