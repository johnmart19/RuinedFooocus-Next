"""Source/task decisions, trusted content and UI state are independent of GPUs."""

import hashlib
import ast
import json
import os
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ruinedfooocus.core.paths import resource_path
from ruinedfooocus.features.models import model_capabilities as capabilities
from ruinedfooocus.features.models.model_registry import load_registry, RegistryError
from ruinedfooocus.backends.llama.llama_installer import VERSION as CURRENT_NATIVE
from ruinedfooocus.packaging.gpu_installer import XLLAMACPP_LLAMA_TAG as CURRENT_WRAPPER


class ModelCapabilityTests(unittest.TestCase):
    def test_metadata_support_matches_the_current_source_audits(self):
        from ruinedfooocus.backends.llama.llama_installer import VERSION
        from ruinedfooocus.packaging.gpu_installer import XLLAMACPP_LLAMA_TAG

        audits = json.loads(
            resource_path("model_metadata", "native_source_audits.json").read_text("utf-8")
        )["audits"]
        self.assertEqual(set(audits), {VERSION, XLLAMACPP_LLAMA_TAG})
        for row in load_registry().entries(include_proposed=True):
            if not row.get("chat_weight"):
                continue
            for backend, field, build in (
                ("native_llama_cpp", "tested_source_build", VERSION),
                ("xllamacpp", "bundled_build", XLLAMACPP_LLAMA_TAG),
            ):
                support = row["runtime"][backend]
                reviewed = audits[build]["architectures"].get(row["architecture"], {})
                with self.subTest(artifact=row["id"], backend=backend):
                    self.assertEqual(support.get(field), build)
                    for task, key in (("text", "chat"), ("image", "image")):
                        if support.get(key) == "source_supported":
                            self.assertEqual(reviewed.get(task), "source_supported")

    def test_support_is_tied_to_the_exact_managed_build(self):
        from ruinedfooocus.backends.llama.llama_installer import VERSION

        row = dict(load_registry().artifact("existing:llm/LFM3-1.7B-Q4_K_M.gguf"))
        current = capabilities.RuntimeIdentity("llama.cpp", VERSION)
        self.assertEqual(capabilities.task_eligibility(row, current).status, "source_supported")
        self.assertIn("unverified", capabilities.task_eligibility(row, current).reason)
        other = capabilities.RuntimeIdentity("llama.cpp", "b1")
        self.assertEqual(capabilities.task_eligibility(row, other).status, "unknown")
        row["runtime"] = {
            "native_llama_cpp": {"tested_source_build": "b1", "chat": "source_supported"}
        }
        self.assertEqual(capabilities.task_eligibility(row, current).status, "unknown")

    def test_wrong_automatic_projector_is_rejected_before_replacing_working_model(self):
        from unittest.mock import Mock
        from ruinedfooocus.features.chat.llama_vision import projector_setting

        root = Path(__file__).resolve().parents[1]
        tree = ast.parse(
            (root / "ruinedfooocus/features/chat/llama_pipeline.py").read_text(encoding="utf-8")
        )
        cls = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "pipeline"
        )
        method_name = (
            "_initialize_model"
            if any(
                isinstance(node, ast.FunctionDef) and node.name == "_initialize_model"
                for node in cls.body
            )
            else "load_base_model"
        )
        method = next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == method_name
        )
        with tempfile.TemporaryDirectory() as folder:
            weight, projector = (Path(folder) / name for name in ("model.gguf", "mmproj.gguf"))
            weight.write_bytes(b"fixture")
            projector.write_bytes(b"wrong projector fixture")
            settings = SimpleNamespace(
                default_settings={"llama_localfile": str(weight), "llama_mmproj": " Auto "}
            )
            state = SimpleNamespace(path_manager=SimpleNamespace(DOWNLOADABLE_FILES={}))
            scope = {
                "Path": Path,
                "settings": settings,
                "DEFAULT_MODEL": str(weight),
                "resolve_model": Mock(return_value=weight),
                "projector_path": Mock(return_value=projector),
                "projector_setting": projector_setting,
            }
            exec(
                compile(ast.Module(body=[method], type_ignores=[]), "load_base_model", "exec"),
                scope,
            )
            owner, release = SimpleNamespace(unload=Mock()), Mock()
            annotation = load_registry().artifact("existing:vision/SmolVLM-256M-Instruct-Q8_0.gguf")
            with (
                patch.dict(
                    "sys.modules",
                    {
                        "ruinedfooocus.app.state": state,
                        "ruinedfooocus.features.image_processing.auxiliary_resources": SimpleNamespace(
                            release_except=release
                        ),
                    },
                ),
                patch.object(
                    capabilities,
                    "configured_runtime",
                    return_value=capabilities.RuntimeIdentity("llama.cpp", CURRENT_NATIVE),
                ),
                patch.object(capabilities, "local_architecture", return_value="llama"),
                patch.object(
                    capabilities, "verified_local_artifact", side_effect=[annotation, None]
                ),
            ):
                with self.assertRaisesRegex(ValueError, "automatic projector"):
                    scope[method_name](
                        owner,
                        vision=True,
                        **({"runtime_load": Mock()} if method_name == "_initialize_model" else {}),
                    )
            owner.unload.assert_not_called()
            release.assert_not_called()

    def test_worker_rejects_known_incompatibility_before_download_or_unloading(self):
        root = Path(__file__).resolve().parents[1]
        tree = ast.parse(
            (root / "ruinedfooocus/features/chat/llama_pipeline.py").read_text(encoding="utf-8")
        )
        cls = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "pipeline"
        )
        method_name = (
            "_initialize_model"
            if any(
                isinstance(node, ast.FunctionDef) and node.name == "_initialize_model"
                for node in cls.body
            )
            else "load_base_model"
        )
        method = next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == method_name
        )
        from unittest.mock import Mock

        selected = "LFM3-1.7B-Q4_K_M.gguf"
        settings = SimpleNamespace(
            default_settings={"llama_localfile": selected, "llm_runtime": "xllamacpp"}
        )
        state = SimpleNamespace(
            settings=settings,
            path_manager=SimpleNamespace(
                DOWNLOADABLE_FILES=json.loads(
                    resource_path("model_catalogue", "llm.json").read_text()
                )
            ),
        )
        resolve = Mock(side_effect=AssertionError("Must not download an unsupported model"))
        owner = SimpleNamespace(unload=Mock())
        scope = {
            "Path": Path,
            "settings": settings,
            "DEFAULT_MODEL": selected,
            "resolve_model": resolve,
        }
        exec(compile(ast.Module(body=[method], type_ignores=[]), "load_base_model", "exec"), scope)
        release = Mock()
        with (
            patch.dict(
                "sys.modules",
                {
                    "ruinedfooocus.app.state": state,
                    "ruinedfooocus.features.image_processing.auxiliary_resources": SimpleNamespace(
                        release_except=release
                    ),
                },
            ),
            patch.object(
                capabilities,
                "configured_runtime",
                return_value=capabilities.RuntimeIdentity("xllamacpp", CURRENT_WRAPPER),
            ),
            patch.object(
                capabilities,
                "task_eligibility",
                return_value=capabilities.Eligibility("unsupported", "LFM3 is unsupported here."),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "LFM3"):
                scope[method_name](
                    owner,
                    **({"runtime_load": Mock()} if method_name == "_initialize_model" else {}),
                )
        resolve.assert_not_called()
        owner.unload.assert_not_called()
        release.assert_not_called()

    def test_native_and_wrapper_support_are_source_and_task_specific(self):
        registry = load_registry()
        lfm = registry.artifact("existing:llm/LFM3-1.7B-Q4_K_M.gguf")
        native = capabilities.RuntimeIdentity("llama.cpp", CURRENT_NATIVE)
        wrapper = capabilities.RuntimeIdentity("xllamacpp", CURRENT_WRAPPER)
        self.assertEqual(capabilities.task_eligibility(lfm, native).status, "source_supported")
        self.assertEqual(capabilities.task_eligibility(lfm, wrapper).status, "source_supported")
        text_only = next(
            row
            for row in registry.entries(include_proposed=True)
            if row["chat_weight"] and not row["companions"]["image"]
        )
        self.assertTrue(capabilities.task_eligibility(text_only, wrapper, "text").allowed)
        self.assertFalse(capabilities.task_eligibility(text_only, wrapper, "image").allowed)
        with_projector = next(
            row
            for row in registry.entries(include_proposed=True)
            if row["chat_weight"] and row["companions"]["image"]
        )
        projector = registry.artifact(with_projector["companions"]["image"][0])
        self.assertFalse(capabilities.task_eligibility(projector, native).allowed)

    def test_unknown_custom_builds_are_not_falsely_certified_or_substituted(self):
        row = load_registry().artifact("existing:llm/LFM3-1.7B-Q4_K_M.gguf")
        custom = capabilities.RuntimeIdentity("llama.cpp", None, origin="custom")
        result = capabilities.task_eligibility(row, custom)
        self.assertTrue(result.allowed)
        self.assertEqual(result.status, "unknown")
        with patch.dict(os.environ, LLAMA_SERVER="C:/custom/server.exe"):
            self.assertIsNone(capabilities.configured_runtime("llama.cpp").build)

    def test_missing_registry_does_not_disable_custom_loads(self):
        with patch.object(
            capabilities, "load_registry", side_effect=RegistryError("missing sidecar")
        ):
            self.assertIsNone(capabilities.catalogue_artifact("custom.gguf", {}))
            self.assertEqual(
                capabilities.architecture_eligibility(
                    "llama", capabilities.RuntimeIdentity("llama.cpp", CURRENT_NATIVE)
                ).status,
                "unknown",
            )
            self.assertIn(
                "missing sidecar",
                capabilities.selection_eligibility(
                    "custom.gguf", {}, capabilities.RuntimeIdentity("llama.cpp", CURRENT_NATIVE)
                ).reason,
            )

    def test_actual_architecture_blocks_renamed_unsupported_weights(self):
        from gguf import GGUFWriter

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ordinary-model.gguf"
            writer = GGUFWriter(path, "lfm3")
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            architecture = capabilities.local_architecture(path)
            self.assertEqual(architecture, "lfm3")
            self.assertFalse(
                capabilities.architecture_eligibility(
                    "mmproj", capabilities.RuntimeIdentity("xllamacpp", CURRENT_WRAPPER)
                ).allowed
            )

    def test_matching_name_size_and_architecture_do_not_prove_weight_identity(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, RF_DATA_DIR=folder):
            path = Path(folder) / "local.gguf"
            path.write_bytes(b"published")
            row = {"artifact": {"bytes": 9, "sha256": hashlib.sha256(b"published").hexdigest()}}
            with patch.object(capabilities, "catalogue_artifact", return_value=row):
                self.assertIs(capabilities.verified_local_artifact(path, {}), row)
                path.write_bytes(b"different")
                self.assertIsNone(capabilities.verified_local_artifact(path, {}))

    def test_selection_keeps_missing_quant_and_ambiguous_paths(self):
        with patch.dict(
            "sys.modules",
            {"ruinedfooocus.app.state": SimpleNamespace(path_manager=None, settings=None)},
        ):
            module = runpy.run_path(
                str(
                    Path(__file__).resolve().parents[1]
                    / "ruinedfooocus/features/chat/llama_models.py"
                )
            )
        catalogue = {
            "Family": [
                ("Q4 · Local", "C:/one/model-Q4.gguf"),
                ("Q4 · Local", "D:/two/model-Q4.gguf"),
            ]
        }
        model, value = module["saved_selection"](catalogue, "D:/two/model-Q4.gguf")
        self.assertEqual((model, value), ("Family", "D:/two/model-Q4.gguf"))
        self.assertEqual(module["saved_selection"](catalogue, "model-Q4.gguf")[1], "model-Q4.gguf")
        choices, selected, available = module["selection_choices"]({}, model, value)
        self.assertEqual(selected, value)
        self.assertFalse(available)
        self.assertEqual(choices[0][1], value)
        self.assertEqual(module["selection_choices"](catalogue, model, value)[1], value)
        self.assertEqual(
            module["selection_choices"]({}, model, value, preserve=False), ([], None, False)
        )
        choices, selected, available = module["selection_choices"](
            catalogue, model, "model-Q4.gguf"
        )
        self.assertEqual(selected, "model-Q4.gguf")
        self.assertFalse(available)
        self.assertEqual([item[1] for item in choices[:2]], [item[1] for item in catalogue[model]])

    def test_inkling_2_mini_is_supported_by_the_current_runtime(self):
        row = load_registry().artifact("existing:llm/Inkling-2-Mini-Q4_K_M.gguf")
        runtime = capabilities.RuntimeIdentity("llama.cpp", CURRENT_NATIVE)
        for task in ("text", "image"):
            self.assertEqual(
                capabilities.task_eligibility(row, runtime, task).status, "source_supported"
            )


if __name__ == "__main__":
    unittest.main()
