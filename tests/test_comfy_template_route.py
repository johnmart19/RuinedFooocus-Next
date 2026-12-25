from contextlib import contextmanager

"""Create's template route: model mapping, role binding, checkpoints, components, LoRAs."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ruinedfooocus.backends.comfy import workflow_templates as wt
from ruinedfooocus.features.generation import comfy_templates as ct


@contextmanager
def stand_in_module(name, module):
    """Replace one sys.modules entry; patch.dict would also drop every module
    imported meanwhile, breaking later imports in the same process."""
    missing = object()
    previous = sys.modules.get(name, missing)
    sys.modules[name] = module
    try:
        yield module
    finally:
        if previous is missing:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


def flow():
    prompt = {
        "unet": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": "base.safetensors", "weight_dtype": "default"},
        },
        "clip": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": "te.safetensors", "type": "x"},
        },
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "vae.safetensors"}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": "cat"}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": "bad"}},
        "latent": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": 1024, "height": 1024, "batch_size": 1},
        },
        "sample": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["unet", 0],
                "positive": ["pos", 0],
                "negative": ["neg", 0],
                "latent_image": ["latent", 0],
                "seed": 1,
                "steps": 20,
                "cfg": 4,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1,
            },
        },
        "decode": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]},
        },
        "save": {
            "class_type": "SaveImage",
            "inputs": {"images": ["decode", 0], "filename_prefix": "x"},
        },
    }
    controls = [
        wt.Control("text", "pos", "text", "cat"),
        wt.Control("text_1", "neg", "text", "bad"),
        wt.Control("width", "latent", "width", 1024),
        wt.Control("height", "latent", "height", 1024),
        wt.Control("seed", "sample", "seed", 1),
        wt.Control("unet_name", "unet", "unet_name", "base.safetensors"),
    ]
    return wt.Workflow(prompt, controls, ["save"])


class Component:
    def __init__(self, category, embedded, path, active=True):
        self.category, self.embedded, self.path, self.active = category, embedded, path, active


class RouteTests(unittest.TestCase):
    def setUp(self):
        files = {
            "diffusion_models": {"base.safetensors": "/m/diffusion_models/base.safetensors"},
            "checkpoints": {"nova.safetensors": "/m/checkpoints/nova.safetensors"},
            "text_encoders": {
                "te.safetensors": "/m/te/te.safetensors",
                "mine.safetensors": "/m/te/mine.safetensors",
            },
            "vae": {"vae.safetensors": "/m/vae/vae.safetensors"},
            "loras": {"style.safetensors": "/m/loras/style.safetensors"},
            "unet_gguf": {"base-Q4_K_M.gguf": "/m/diffusion_models/base-Q4_K_M.gguf"},
            "clip_gguf": {"te-Q5.gguf": "/m/te/te-Q5.gguf"},
        }

        def relative(path, folder):
            return next(
                (name for name, full in files.get(folder, {}).items() if Path(full) == Path(path)),
                None,
            )

        for item in (
            patch.object(ct, "workflow", return_value=flow()),
            patch.object(ct, "_relative", side_effect=relative),
            patch.object(ct, "_valid_choice", return_value=True),
            patch.object(ct.workflow_runner, "validation_errors", return_value=[]),
        ):
            item.start()
            self.addCleanup(item.stop)
        self.enterContext(
            stand_in_module(
                "folder_paths",
                SimpleNamespace(get_filename_list=lambda folder: list(files.get(folder, {}))),
            )
        )

    def test_roles_trace_positive_and_negative_through_the_graph(self):
        roles = ct.roles(flow())
        self.assertEqual((roles["positive"].node, roles["negative"].node), ("pos", "neg"))
        self.assertEqual(roles["model"].widget, "unet_name")

    def test_rf_values_and_component_choices_are_bound(self):
        data = {
            "positive_prompt": "a fox",
            "negative_prompt": "blurry",
            "seed": 9,
            "width": 832,
            "height": 1216,
            "steps": 30,
            "cfg": 5,
        }
        prompt, outputs = ct.build(
            "t",
            "/m/diffusion_models/base.safetensors",
            data,
            components={"clip": (False, "/m/te/mine.safetensors")},
        )
        self.assertEqual(outputs, ["save"])
        self.assertEqual(prompt["pos"]["inputs"]["text"], "a fox")
        self.assertEqual(prompt["neg"]["inputs"]["text"], "blurry")
        self.assertEqual(prompt["latent"]["inputs"]["width"], 832)
        self.assertEqual(prompt["sample"]["inputs"]["seed"], 9)
        self.assertEqual(prompt["clip"]["inputs"]["clip_name"], "mine.safetensors")

    def test_an_automatic_component_does_not_replace_a_template_file_rf_can_fetch(self):
        # Flux 2 Klein 9B: RF's family table offered Flux 2 dev's Mistral encoder for
        # the template's missing Qwen3 8B, so the right file was never downloaded.
        automatic = ct.ComponentChoice(False, "/m/te/mine.safetensors", explicit=False)
        template_file = self.prompt_clip_name()
        with patch.object(ct, "_fetchable", return_value=True):
            prompt, _ = ct.build(
                "t",
                "/m/diffusion_models/base.safetensors",
                {"positive_prompt": "x"},
                components={"clip": automatic},
            )
        self.assertEqual(prompt["clip"]["inputs"]["clip_name"], template_file)
        with patch.object(ct, "_fetchable", return_value=False):  # offline: stand in
            prompt, _ = ct.build(
                "t",
                "/m/diffusion_models/base.safetensors",
                {"positive_prompt": "x"},
                components={"clip": automatic},
            )
        self.assertEqual(prompt["clip"]["inputs"]["clip_name"], "mine.safetensors")

    def prompt_clip_name(self):
        return flow().prompt["clip"]["inputs"]["clip_name"]

    def test_a_random_seed_is_a_valid_comfy_seed(self):
        for seed in (-1, "-1", None):
            prompt, _ = ct.build(
                "t", "/m/diffusion_models/base.safetensors", {"positive_prompt": "x", "seed": seed}
            )
            self.assertGreaterEqual(prompt["sample"]["inputs"]["seed"], 0)

    def test_samplercustom_noise_seed_takes_the_job_seed(self):
        """SDXL Turbo's official template seeds through SamplerCustom's own
        noise_seed; left unbound, every image used seed 0 and repeated prompts
        returned ComfyUI's cached picture."""
        custom = flow()
        sample = custom.prompt["sample"]
        sample["class_type"] = "SamplerCustom"
        sample["inputs"]["noise_seed"] = sample["inputs"].pop("seed")
        # As in that template, the seed is not a promoted input.
        custom.controls = [control for control in custom.controls if control.name != "seed"]
        seed = ct.roles(custom)["seed"]
        self.assertEqual((seed.node, seed.widget), ("sample", "noise_seed"))

    def test_gguf_files_use_comfyui_ggufs_loaders(self):
        prompt, _ = ct.build(
            "t",
            "/m/diffusion_models/base-Q4_K_M.gguf",
            {"positive_prompt": "x"},
            components={"clip": (False, "/m/te/te-Q5.gguf")},
        )
        self.assertEqual(
            prompt["unet"],
            {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "base-Q4_K_M.gguf"}},
        )
        self.assertEqual(prompt["clip"]["class_type"], "CLIPLoaderGGUF")
        self.assertEqual(prompt["clip"]["inputs"], {"clip_name": "te-Q5.gguf", "type": "x"})

    def test_a_promoted_prompt_input_is_the_positive_prompt(self):
        flow_ = wt.Workflow(
            {
                "switch": {"class_type": "ComfySwitchNode", "inputs": {"switch": False}},
                "encode": {
                    "class_type": "TextEncodeQwenImage21",
                    "inputs": {"prompt": ["switch", 0], "negative_prompt": ""},
                },
                "sample": {
                    "class_type": "KSampler",
                    "inputs": {"positive": ["encode", 0], "negative": ["encode", 1]},
                },
            },
            [wt.Control("prompt", "switch", "on_false", "")],
            ["sample"],
        )
        self.assertEqual(ct.roles(flow_)["positive"].widget, "on_false")

    def test_a_checkpoint_replaces_the_loader_and_supplies_embedded_parts(self):
        prompt, _ = ct.build(
            "t",
            "/m/checkpoints/nova.safetensors",
            {"positive_prompt": "x"},
            components={"clip": (True, ""), "vae": (False, "/m/vae/vae.safetensors")},
        )
        self.assertEqual(
            prompt["unet"],
            {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "nova.safetensors"}},
        )
        self.assertEqual(prompt["pos"]["inputs"]["clip"], ["unet", 1])
        self.assertNotIn("clip", prompt)
        self.assertEqual(prompt["decode"]["inputs"]["vae"], ["vae", 0])

    def test_a_lora_that_trained_the_text_encoder_patches_clip_too(self):
        prompt = {
            "ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "x"}},
            "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["ckpt", 1], "text": "a"}},
            "neg": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["ckpt", 1], "text": ""}},
            "sample": {"class_type": "KSampler", "inputs": {"model": ["ckpt", 0]}},
        }
        headers = {
            "te.safetensors": {
                "lora_te1_x.lora_down.weight": {},
                "lora_unet_y.lora_down.weight": {},
            },
            "unet.safetensors": {"lora_unet_y.lora_down.weight": {}},
        }
        folder = SimpleNamespace(
            get_filename_list=lambda _: list(headers),
            get_full_path=lambda _, name: f"/l/{name}",
        )
        with (
            stand_in_module("folder_paths", folder),
            patch(
                "ruinedfooocus.features.models.model_identity.cached_safetensors_header",
                side_effect=lambda path: headers[Path(path).name],
            ),
        ):
            ct.add_loras(
                prompt,
                "ckpt",
                [{"name": "te.safetensors", "weight": 0.8}, {"name": "unet.safetensors"}],
            )
        self.assertEqual(prompt["rf-lora-0"]["class_type"], "LoraLoader")
        self.assertEqual(prompt["rf-lora-0"]["inputs"]["clip"], ["ckpt", 1])
        self.assertEqual(prompt["rf-lora-0"]["inputs"]["strength_clip"], 0.8)
        self.assertEqual(prompt["rf-lora-1"]["class_type"], "LoraLoaderModelOnly")
        self.assertEqual(prompt["rf-lora-1"]["inputs"]["model"], ["rf-lora-0", 0])
        # Both encoders read the patched CLIP; the sampler the last LoRA's model.
        self.assertEqual(prompt["pos"]["inputs"]["clip"], ["rf-lora-0", 1])
        self.assertEqual(prompt["neg"]["inputs"]["clip"], ["rf-lora-0", 1])
        self.assertEqual(prompt["sample"]["inputs"]["model"], ["rf-lora-1", 0])

    def test_loras_are_inserted_after_the_model_loader(self):
        prompt, _ = ct.build(
            "t",
            "/m/diffusion_models/base.safetensors",
            {"positive_prompt": "x"},
            [{"name": "style.safetensors", "weight": 0.7}],
        )
        self.assertEqual(
            prompt["rf-lora-0"]["inputs"],
            {"model": ["unet", 0], "lora_name": "style.safetensors", "strength_model": 0.7},
        )
        self.assertEqual(prompt["sample"]["inputs"]["model"], ["rf-lora-0", 0])
        with self.assertRaisesRegex(ValueError, "not installed"):
            ct.build(
                "t",
                "/m/diffusion_models/base.safetensors",
                {"positive_prompt": "x"},
                [{"name": "missing", "weight": 1}],
            )

    def test_a_model_outside_the_loader_folders_is_refused(self):
        with self.assertRaisesRegex(ValueError, "not in ComfyUI"):
            ct.build("t", "/elsewhere/model.safetensors", {"positive_prompt": "x"})


class MappingTests(unittest.TestCase):
    def test_templates_are_chosen_by_comfyui_class_of_the_file(self):
        from ruinedfooocus.backends.comfy import template_classes

        index = {
            "anima_base": {"usage": 400},
            "anima_preview": {"usage": 10},
            "anima_edit": {"usage": 999},
            "sdxl_simple": {"usage": 7},
            "flux_t2i": {"usage": 5},
        }
        classes = {
            "anima_base": "Anima",
            "anima_preview": "Anima",
            "anima_edit": "Anima",
            "sdxl_simple": "SDXL",
            "flux_t2i": "Flux",
        }
        with tempfile.TemporaryDirectory() as folder:
            files = {}
            for name in ("tune.safetensors", "shipped.safetensors", "old.safetensors", "x.bin"):
                files[name] = Path(folder) / name
                files[name].write_bytes(b"x")
            native = {
                "tune.safetensors": "Anima",
                "shipped.safetensors": "Flux",
                "old.safetensors": "SD15",
                "x.bin": None,
            }
            with (
                patch.object(ct, "template_index", return_value=index),
                patch.object(ct, "_defaults", return_value={"shipped.safetensors": "flux_t2i"}),
                patch.object(ct, "text_to_image", side_effect=lambda t: t != "anima_edit"),
                patch.object(ct, "native_class", side_effect=lambda path: native[Path(path).name]),
                patch.object(ct, "_loader", side_effect=lambda t: "CheckpointLoaderSimple"),
                patch.object(
                    template_classes,
                    "templates_for",
                    side_effect=lambda cls: sorted(t for t, c in classes.items() if c == cls),
                ),
                patch.object(
                    ct,
                    "_relative",
                    side_effect=lambda path, folder: "x" if folder == "checkpoints" else None,
                ),
            ):
                ct.basic_template.cache_clear()
                try:
                    # Any fine-tune runs its ComfyUI class's most used text-to-image template.
                    self.assertEqual(ct.template_for(files["tune.safetensors"]), "anima_base")
                    # The template that ships the exact file wins.
                    self.assertEqual(ct.template_for(files["shipped.safetensors"]), "flux_t2i")
                    # A checkpoint whose class has no template runs the plain checkpoint graph.
                    self.assertEqual(ct.template_for(files["old.safetensors"]), "sdxl_simple")
                    self.assertIsNone(ct.template_for(files["x.bin"]))
                    self.assertIsNone(ct.template_for(None))
                finally:
                    ct.basic_template.cache_clear()

    def test_templates_that_load_an_input_image_are_not_text_to_image(self):
        index = {
            "plain": {"tags": ["Text to Image"]},
            "depth": {"tags": ["Text to Image"]},
            "edit": {"tags": ["Image Edit"]},
        }
        documents = {
            "plain": {"nodes": [{"type": "UNETLoader"}]},
            "depth": {
                "nodes": [],
                "definitions": {"subgraphs": [{"nodes": [{"type": "LoadImage"}]}]},
            },
            "edit": {"nodes": []},
        }
        with tempfile.TemporaryDirectory() as folder:
            for name, document in documents.items():
                (Path(folder) / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")
            ct.text_to_image.cache_clear()
            try:
                with (
                    patch.object(ct, "template_index", return_value=index),
                    patch.object(ct.wt, "templates_root", return_value=Path(folder)),
                ):
                    self.assertTrue(ct.text_to_image("plain"))
                    self.assertFalse(ct.text_to_image("depth"))
                    self.assertFalse(ct.text_to_image("edit"))
            finally:
                ct.text_to_image.cache_clear()

    def test_plain_requests_are_eligible(self):
        self.assertIsNone(ct.eligible({"positive_prompt": "x"}))
        self.assertIsNone(ct.eligible({"inpaint_toggle": True}))
        self.assertIsNone(ct.eligible({"hires_enabled": True}))


class MissingFileTests(unittest.TestCase):
    FILES = [
        dict(name="model.safetensors", folder="diffusion_models"),
        dict(name="encoder.safetensors", folder="clip"),
        dict(name="unused_lora.safetensors", folder="loras"),
    ]
    PROMPT = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "model.safetensors"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "encoder.safetensors"}},
    }

    def patched(self, installed):
        from ruinedfooocus.features.models import comfy_template_catalogue as catalogue

        return (
            patch.object(ct, "_candidate", return_value=("t", "/m/model.safetensors", {})),
            patch.object(ct, "compose", return_value=(self.PROMPT, [])),
            patch.object(catalogue, "required_files", return_value=[dict(f) for f in self.FILES]),
            patch.object(
                catalogue,
                "installed_file",
                side_effect=lambda item, manager: "x" if item["name"] in installed else None,
            ),
        )

    def test_only_files_the_bound_prompt_loads_and_lacks_are_fetched(self):
        a, b, c, d = self.patched({"model.safetensors"})
        with a, b, c, d:
            names = [item["name"] for item in ct.missing_downloads({}, {}, manager=object())]
        self.assertEqual(names, ["encoder.safetensors"])

    def test_a_tool_workflow_run_as_shipped_fetches_its_own_files(self):
        from ruinedfooocus.features.models import comfy_template_catalogue as catalogue

        data = {ct.WORKFLOW_KEY: "utility_tool", ct.AS_IS_KEY: True}
        with (
            patch.object(ct, "compose_as_is", return_value=(self.PROMPT, [])) as composed,
            patch.object(catalogue, "required_files", return_value=[dict(f) for f in self.FILES]),
            patch.object(catalogue, "installed_file", return_value=None),
        ):
            names = [item["name"] for item in ct.missing_downloads(data, {}, manager=object())]
        composed.assert_called_once_with("utility_tool", data, check=False)
        self.assertEqual(names, ["model.safetensors", "encoder.safetensors"])

    def test_native_requests_and_failures_fetch_nothing(self):
        with patch.object(ct, "_candidate", return_value="inpainting is on"):
            self.assertEqual(ct.missing_downloads({}, {}, manager=object()), [])
        with patch.object(ct, "_candidate", side_effect=RuntimeError("no plan")):
            self.assertEqual(ct.missing_downloads({}, {}, manager=object()), [])

    def test_missing_files_are_downloaded_before_generation(self):
        from concurrent.futures import Future

        from ruinedfooocus.features.models import comfy_template_catalogue as catalogue

        started = []

        def start(item, manager, progress=None):
            started.append(item["name"])
            done = Future()
            done.set_result(None)
            return Path(item["name"]), done

        def progress(received, total, speed):
            pass

        progress.current_file = {"name": None}  # The job's own Downloads-list name.
        a, b, c, d = self.patched(set())
        off = "ruinedfooocus.features.models.component_status.started_offline"
        with a, b, c, d, patch.object(catalogue, "start_download", side_effect=start):
            # --offline names the files instead of fetching them.
            with (
                patch(off, return_value=True),
                self.assertRaisesRegex(ValueError, "Offline mode.*model.safetensors"),
            ):
                ct.download_missing({}, check_cancelled=lambda: None, manager=object(), values={})
            self.assertEqual(started, [])
        with (
            a,
            b,
            c,
            d,
            patch(off, return_value=False),
            patch.object(catalogue, "start_download", side_effect=start),
        ):
            data = {"x": 1}
            self.assertIs(
                ct.download_missing(
                    data,
                    check_cancelled=lambda: None,
                    progress=progress,
                    manager=object(),
                    values={},
                ),
                data,
            )
        self.assertEqual(started, ["model.safetensors", "encoder.safetensors"])
        self.assertEqual(progress.current_file["name"], "encoder.safetensors")


class RunnerTests(unittest.TestCase):
    def validated_prompt(self, platform, amd):
        from ruinedfooocus.backends.comfy import workflow_runner as runner

        seen = []

        class Manager:
            def apply_replacements(self, prompt):
                prompt["1"]["class_type"] = "VOIDInpaintConditioning"

        def validation(prompt, outputs):
            seen.append(prompt["1"])
            return ["stop here"]

        server = runner._Server()
        server._node_replace_manager = Manager()
        management = SimpleNamespace(is_amd=lambda: amd)
        with (
            patch.object(runner.sys, "platform", platform),
            patch.object(runner, "_server", server),
            patch.object(runner, "ensure_builtin_nodes"),
            patch.object(runner, "validation_errors", side_effect=validation),
            stand_in_module(
                "comfy",
                SimpleNamespace(model_management=management, utils=SimpleNamespace()),
            ),
            stand_in_module("comfy.model_management", management),
            stand_in_module("comfy.utils", SimpleNamespace()),
            stand_in_module("folder_paths", SimpleNamespace()),
            self.assertRaisesRegex(runner.WorkflowError, "stop here"),
        ):
            runner.run({"1": {"class_type": "OldNode", "inputs": {"vae": ["v", 0]}}}, ["1"])
        return seen[0]

    def test_retired_node_ids_are_replaced_before_validation(self):
        for platform, amd in (("win32", False), ("linux", True), ("win32", True)):
            with self.subTest(platform=platform, amd=amd):
                node = self.validated_prompt(platform, amd)
                self.assertEqual(node["class_type"], "VOIDInpaintConditioning")
                expected = "1:void_vae" if platform == "win32" and amd else "v"
                self.assertEqual(node["inputs"]["vae"], [expected, 0])


class WorkflowChoiceTests(unittest.TestCase):
    def setUp(self):
        listing = [("image_x_t2i", "X text to image", 0), ("image_x_relight", "X relight", 1)]
        for item in (
            patch.object(ct, "model_workflows", return_value=listing),
            patch.object(
                ct, "image_loaders", side_effect=lambda t: ("9",) if "relight" in t else ()
            ),
        ):
            item.start()
            self.addCleanup(item.stop)

    def test_automatic_has_no_chosen_workflow(self):
        self.assertIsNone(ct.chosen_workflow({}, "m.safetensors"))

    def test_chosen_workflow_must_belong_to_the_model_and_have_its_images(self):
        from PIL import Image

        image = Image.new("RGB", (8, 8))
        self.assertEqual(
            ct.chosen_workflow(
                {ct.WORKFLOW_KEY: "image_x_relight", "input_image": image}, "m.safetensors"
            ),
            "image_x_relight",
        )
        with self.assertRaisesRegex(ValueError, "needs 1 input image"):
            ct.chosen_workflow({ct.WORKFLOW_KEY: "image_x_relight"}, "m.safetensors")
        with self.assertRaisesRegex(ValueError, "not a ComfyUI template"):
            ct.chosen_workflow({ct.WORKFLOW_KEY: "image_other"}, "m.safetensors")

    def test_chosen_workflow_stages_images_for_its_loaders(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as folder:
            data = {
                ct.WORKFLOW_KEY: "image_x_relight",
                "input_image": Image.new("RGB", (8, 8)),
                "reference_images": [Image.new("RGB", (8, 8))],
            }
            with stand_in_module(
                "folder_paths", SimpleNamespace(get_input_directory=lambda: folder)
            ):
                with ct.staged_sources(data) as staged:
                    names = staged[ct.EDIT_KEY]
                    self.assertEqual(len(names), 1)
                    self.assertTrue((Path(folder) / names[0]).is_file())
            self.assertFalse((Path(folder) / names[0]).exists())

    def test_ui_lists_automatic_then_titles(self):
        from ruinedfooocus.features.generation import template_options as ui

        choices = ui.workflow_choices("m.safetensors", "en")
        self.assertEqual(choices[0][1], "")
        self.assertEqual(choices[1], ("X text to image", "image_x_t2i"))
        self.assertIn("1 input image", choices[2][0])
        self.assertNotIn("1 input images", choices[2][0])


class GgufRegistrationTests(unittest.TestCase):
    def test_gguf_loaders_join_comfys_registry_without_replacing(self):
        from ruinedfooocus.backends.comfy import rf_nodes

        class Loader:
            TITLE = "Unet Loader (GGUF)"

        package = SimpleNamespace(
            NODE_CLASS_MAPPINGS={"UnetLoaderGGUF": Loader, "CLIPLoader": object}
        )
        registry = SimpleNamespace(
            NODE_CLASS_MAPPINGS={"CLIPLoader": "comfy's own"}, NODE_DISPLAY_NAME_MAPPINGS={}
        )
        with (
            stand_in_module("molbal_comfyui_gguf", SimpleNamespace(nodes=package)),
            stand_in_module("molbal_comfyui_gguf.nodes", package),
        ):
            self.assertEqual(rf_nodes.register_gguf(registry), ("UnetLoaderGGUF",))
        self.assertIs(registry.NODE_CLASS_MAPPINGS["UnetLoaderGGUF"], Loader)
        self.assertEqual(registry.NODE_CLASS_MAPPINGS["CLIPLoader"], "comfy's own")


class SamplingUsedTests(unittest.TestCase):
    def test_one_sampler_gives_its_values(self):
        prompt = {
            "3": {
                "class_type": "KSampler",
                "inputs": {"steps": 25, "cfg": 4.0, "sampler_name": "euler", "scheduler": "simple"},
            }
        }
        self.assertEqual(
            ct.sampling_used(prompt),
            dict(steps=25, custom_steps=25, cfg=4.0, sampler_name="euler", scheduler="simple"),
        )

    def test_values_from_primitive_nodes_are_read(self):
        prompt = {
            "3": {"class_type": "KSampler", "inputs": {"steps": ["7", 0], "cfg": 1.0}},
            "7": {"class_type": "PrimitiveInt", "inputs": {"value": 12}},
        }
        self.assertEqual(ct.sampling_used(prompt), dict(steps=12, custom_steps=12, cfg=1.0))

    def test_two_samplers_or_linked_values_are_left_out(self):
        two = {
            str(i): {"class_type": "KSampler", "inputs": {"steps": i, "cfg": ["9", 0]}}
            for i in (1, 2)
        }
        self.assertEqual(ct.sampling_used(two), {})

    def test_a_model_scheduler_node_gives_the_steps(self):
        prompt = {
            "5": {"class_type": "Ideogram4Scheduler", "inputs": {"steps": 12, "mu": 1.0}},
            "6": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        }
        self.assertEqual(
            ct.sampling_used(prompt), dict(steps=12, custom_steps=12, sampler_name="euler")
        )


class EditSizeTests(unittest.TestCase):
    def test_the_first_qwen_edit_draws_at_the_size_of_its_reference(self):
        for encoder, changed in (("TextEncodeQwenImageEdit", True), ("CLIPTextEncode", False)):
            with self.subTest(encoder=encoder):
                nodes = {
                    "1": {"class_type": "LoadImage", "inputs": {"image": "a.png"}},
                    "2": {"class_type": encoder, "inputs": {"image": ["1", 0]}},
                    "3": {"class_type": "VAEEncode", "inputs": {"pixels": ["1", 0]}},
                }
                ct._draw_at_the_reference_size(nodes)
                scaled = nodes[nodes["3"]["inputs"]["pixels"][0]]
                self.assertEqual(scaled["class_type"] == "ImageScaleToTotalPixels", changed)
                if changed:
                    self.assertEqual(scaled["inputs"]["image"], ["1", 0])
                    self.assertEqual(scaled["inputs"]["megapixels"], 1.0)


if __name__ == "__main__":
    unittest.main()
