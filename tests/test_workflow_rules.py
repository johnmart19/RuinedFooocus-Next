"""How RF fills a ComfyUI workflow: every place an input feeds, sizes at their source,
seeds in every stage, and the right model for a file."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ruinedfooocus.backends.comfy import template_classes, workflow_templates as wt
from ruinedfooocus.features.generation import comfy_templates as ct


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def flow(prompt, controls=(), outputs=("9",)):
    return SimpleNamespace(prompt=prompt, controls=list(controls), outputs=list(outputs))


def roles(prompt, controls=()):
    with patch.object(wt, "prune", side_effect=lambda graph, _outputs: graph):
        return ct.roles(flow(prompt, controls))


class SizeTests(unittest.TestCase):
    def test_a_first_stage_at_half_the_size_keeps_its_half(self):
        found = roles(
            {
                "1": node("PrimitiveInt", value=1280),
                "2": node("ComfyMathExpression", expression="a/2", a=["1", 0]),
                "3": node("EmptyLTXVLatentVideo", width=["2", 1], height=368, length=97),
            }
        )
        self.assertEqual(
            (found["width"].node, found["width"].widget, found["width"].default),
            ("1", "value", 1280),
        )

    def test_a_scheduler_that_shares_the_size_gets_it_too(self):
        prompt = {
            "1": node("ResolutionSelector"),
            "2": node("EmptyFlux2LatentImage", width=["1", 0], height=["1", 1]),
            "3": node("Ideogram4Scheduler", width=["1", 0], height=["1", 1]),
        }
        with patch.object(ct, "_selected_size", side_effect=lambda _p, link: (1184, 1760)[link[1]]):
            found = roles(prompt)
        self.assertEqual(found["width"].default, 1184)
        ct._apply_values(prompt, flow(prompt), found, {"_rf_width": 800, "_rf_height": 600}, {})
        for key in ("2", "3"):
            self.assertEqual(prompt[key]["inputs"], {"width": 800, "height": 600})

    def test_a_second_pass_follows_the_size_of_the_first(self):
        prompt = {
            "1": node("ResolutionSelector"),
            "2": node("MiniMaxH3ImageToVideo", width=["1", 0], height=["1", 1], length=48),
            "3": node("PrimitiveFloat", value=1.5),
            "4": node("ComfyMathExpression", expression="a*b", a=["1", 0], b=["3", 0]),
            "5": node("MiniMaxH3ImageToVideo", width=["4", 1], height=["4", 1], length=48),
        }
        with patch.object(ct, "_selected_size", side_effect=lambda _p, link: (864, 480)[link[1]]):
            width = roles(prompt)["width"]
        self.assertEqual((width.default, width.also), (864, (("4", "a"),)))

    def test_canvases_of_their_own_are_left_alone(self):
        canvas = {
            key: node("WanVaceToVideo", width=[source, 0], height=480, length=81)
            for key, source in (("3", "1"), ("4", "2"))
        }
        numbers = {key: node("PrimitiveInt", value=512) for key in ("1", "2")}
        self.assertNotIn("width", roles({**numbers, **canvas}))

    def test_a_video_measured_from_its_picture_offers_no_size(self):
        found = roles(
            {
                "1": node("LoadImage", image="a.png"),
                "2": node("GetImageSize", image=["1", 0]),
                "3": node("WanAnimate2ToVideo", width=["2", 0], height=["2", 1], length=81),
                "4": node("CreateVideo", images=["3", 0]),
            }
        )
        self.assertNotIn("width", found)


class PromptTests(unittest.TestCase):
    def test_every_place_an_input_feeds_takes_its_value(self):
        prompt = {"1": node("A", text="sample"), "2": node("B", prompt="sample")}
        control = wt.Control("prompt", "1", "text", "sample", also=(("2", "prompt"),))
        ct._apply_values(prompt, flow(prompt, [control]), {}, {"prompt": "a cat"}, {})
        self.assertEqual(
            (prompt["1"]["inputs"]["text"], prompt["2"]["inputs"]["prompt"]), ("a cat", "a cat")
        )

    def test_a_text_that_reaches_both_sides_is_the_prompt(self):
        found = roles(
            {
                "1": node("CLIPTextEncode", text="make it blue"),
                "2": node("DualCFGGuider", negative=["1", 0]),
                "3": node("InstructPixToPixConditioning", positive=["1", 0]),
            }
        )
        self.assertEqual(found["positive"].node, "1")
        self.assertNotIn("negative", found)

    def test_the_scene_is_the_prompt_and_the_trigger_word_stays(self):
        texts = {"1": "360 image, ", "2": "A warm living room, soft light"}
        prompt = {
            **{key: node("PrimitiveStringMultiline", value=text) for key, text in texts.items()},
            "3": node("StringConcatenate", string_a=["1", 0], string_b=["2", 0]),
            "4": node("CLIPTextEncode", text=["3", 0]),
            "5": node("KSampler", positive=["4", 0], seed=1),
        }
        controls = [wt.Control(key, key, "value", text) for key, text in texts.items()]
        self.assertEqual(roles(prompt, controls)["positive"].node, "2")

    def test_flux_encoders_take_the_prompt_once_per_text_model(self):
        found = roles(
            {
                "1": node("CLIPTextEncodeFlux", clip_l="a", t5xxl="a", guidance=3.5),
                "2": node("KSampler", positive=["1", 0], seed=1),
            }
        )
        self.assertEqual(
            (found["positive"].widget, found["positive"].also), ("t5xxl", (("1", "clip_l"),))
        )


class SeedTests(unittest.TestCase):
    def test_all_stages_start_from_the_seed_except_what_the_user_set(self):
        prompt = {
            "1": node("KSamplerAdvanced", noise_seed=5),
            "2": node("RandomNoise", noise_seed=6),
            "3": node("Ideogram46MagicPrompt", seed=7),
            "4": node("KSampler", seed=8),
        }
        ct._use_seed(prompt, 42, {"4.seed": 8})
        values = [next(iter(n["inputs"].values())) for n in prompt.values()]
        self.assertEqual(values, [42, 42, 7, 8])

    def test_a_random_seed_is_left_to_the_template(self):
        prompt = {"1": node("KSampler", seed=5)}
        ct._use_seed(prompt, ct._job_seed({"seed": -1}, {}, {}))
        self.assertEqual(prompt["1"]["inputs"]["seed"], 5)


class OptionTests(unittest.TestCase):
    def test_one_plain_name_for_the_same_switch(self):
        def label(text):
            return ct._control_label(wt.Control("x", "1", "value", label=text))

        self.assertEqual({label("Enable turbo mode"), label("turbo_mode?")}, {"Turbo mode"})
        self.assertEqual(label("Enable PE?"), "Improve my prompt first")
        self.assertEqual(label("Fram rate"), "Frame rate")
        for technical in ("Dtype", "Cache device", "Model attention backend", "Sigmas"):
            self.assertTrue(ct.TECHNICAL_LABELS.match(technical), technical)
        self.assertFalse(ct.TECHNICAL_LABELS.match("Duration"))

    def test_a_settings_group_says_what_its_node_does(self):
        graph = flow({})
        for kind, name in (
            ("ModelSamplingSD3", "Noise schedule"),
            ("CFGNorm", "Even out guidance"),
            ("MeshSmoothNormals", "Smooth shading"),
            ("RenderSplat", "Preview video"),
        ):
            self.assertEqual(ct._node_name(graph, "1", kind), name)
        graph.titles = {"1": "Film Grain"}  # The author's own title stays.
        self.assertEqual(ct._node_name(graph, "1", "CFGNorm"), "Film Grain")


class ModelTests(unittest.TestCase):
    def test_a_file_named_high_or_low_noise_replaces_that_model(self):
        graph = flow(
            {
                "1": node("UNETLoader", unet_name="wan2.2_t2v_high_noise_14B.safetensors"),
                "2": node("UNETLoader", unet_name="wan2.2_t2v_low_noise_14B.safetensors"),
            }
        )
        self.assertEqual(ct._noise_expert(graph, "remix_t2v_LOW.safetensors").node, "2")
        self.assertEqual(ct._noise_expert(graph, "remix_t2v_high.safetensors").node, "1")
        self.assertIsNone(ct._noise_expert(graph, "remix.safetensors"))

    def test_an_encoder_in_another_precision_is_the_same_encoder(self):
        self.assertEqual(
            ct._encoder_name("qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
            ct._encoder_name("video\\qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
        )
        for other in ("qwen_3_8b_fp8mixed", "qwen_2_4b_fp8", "qwen_3_4b_uncensored_fp8"):
            self.assertNotEqual(ct._encoder_name("qwen_3_4b.safetensors"), ct._encoder_name(other))
        # The offered INT8 file spells the same name another way.
        small = "qwen3-4b_int8_convrot_fp16emixed.safetensors"
        self.assertEqual(ct.same_encoder("qwen_3_4b.safetensors", [small]), [small])

    def test_a_file_in_several_workflows_goes_to_the_most_used(self):
        rows = {name: {"file": "h3.safetensors"} for name in ("image_h3", "video_h3")}
        usage = {"image_h3": {"usage": 5}, "video_h3": {"usage": 90}}
        with (
            patch.object(template_classes, "load", return_value=rows),
            patch.object(ct, "template_index", return_value=usage),
        ):
            self.assertEqual(template_classes.template_for_file("h3.safetensors"), "video_h3")

    def test_a_full_checkpoint_brings_both_flux_encoders(self):
        prompt = {
            "1": node("UNETLoader", unet_name="flux1-schnell.safetensors"),
            "2": node("DualCLIPLoader", clip_name1="clip_l", clip_name2="t5xxl"),
            "3": node("CLIPTextEncodeFlux", clip=["2", 0]),
        }
        ct._use_checkpoint(prompt, "1", "flux1-schnell-fp8.safetensors", {"clip": (True, None)})
        self.assertEqual(prompt["3"]["inputs"]["clip"], ["1", 1])

    def test_a_text_only_video_file_takes_no_picture_and_the_other_way_round(self):
        for name, ways in (("x_t2v_14B", (False, True)), ("x_i2v_14B", (True, False))):
            with (
                patch.object(ct, "template_for", return_value="shipped"),
                patch.object(ct, "native_class", return_value=None),
                patch.object(ct, "media_inputs", return_value=(None, 0, True)),
                patch.object(ct, "media_loader_specs", return_value={"videos": 0, "audios": 0}),
            ):
                found = [bool(ct.media_template_for(f"{name}.safetensors", way)) for way in ways]
            self.assertEqual(found, [True, False], name)

    def test_the_same_encoder_in_another_precision_counts_but_not_another_size(self):
        names = ["qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "qwen3vl_4b_bf16.safetensors"]
        wanted = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
        self.assertEqual(ct.same_encoder(wanted, names), names[:1])
        self.assertEqual(ct.same_encoder("qwen3vl_8b_fp8_scaled.safetensors", names), [])

    def test_a_helper_model_is_not_the_workflows_model(self):
        def loader(name):
            url = f"https://huggingface.co/x/{name}"
            return {
                "type": "UNETLoader",
                "properties": {"models": [{"name": name, "url": url}]},
            }

        sam, main = loader("sam3.1_multiplex.safetensors"), loader("wan2.1_vace_14B.safetensors")
        self.assertEqual(
            template_classes.model_file({"nodes": [sam, main]})["name"],
            "wan2.1_vace_14B.safetensors",
        )
        self.assertEqual(
            template_classes.model_file({"nodes": [sam]})["name"], "sam3.1_multiplex.safetensors"
        )

    def test_clips_cut_for_a_video_are_not_a_memory_batch(self):
        prompt = {
            "1": node("RebatchImages", images=["2", 0], batch_size=4096),
            "3": node("SDPoseKeypointExtractor", batch_size=16),
        }
        ct._limit_node_batches(prompt, {})
        self.assertEqual(
            [prompt[key]["inputs"]["batch_size"] for key in ("1", "3")], [4096, ct.NODE_BATCH_LIMIT]
        )


if __name__ == "__main__":
    unittest.main()
