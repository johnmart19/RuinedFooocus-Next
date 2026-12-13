"""Prepared native defaults reach real sigma/guider callers without diffusion weights."""

import ast
from contextlib import contextmanager
import hashlib
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
import scipy.stats
import torch
import torch.distributed.tensor

import ruinedfooocus.app  # noqa: F401  Tests patch ruinedfooocus.app.state.
from ruinedfooocus.core.cache_contract import file_identity
from ruinedfooocus.core.preparation import PreparationRequest
from ruinedfooocus.features.generation import native_sampling as native
from ruinedfooocus.features.models.model_identity import record_prepared_native_source
from ruinedfooocus.features.models.model_registry import load_registry
from ruinedfooocus.features.models.resource_defaults import load_family_recipe
import test_model_recommendations as recommendations
from test_qwen_image21_conditioning import native_class, native_function
from test_ordered_native_references import process_nodes, runtime as reference_runtime

ROOT = Path(__file__).resolve().parents[1]


def model(family, depth=None):
    config = NS(unet_config={"depth_single_blocks": depth})
    inner = type(family, (), {"model_config": config})()
    return NS(model=inner, get_model_object=lambda _: NS(sigmas=torch.linspace(0.001, 1, 1000)))


def runtime():
    modules = reference_runtime()
    scope = dict(
        torch=torch,
        math=math,
        io=NS(NodeOutput=lambda *values: values),
        _LOGSNR_MIN=-15.0,
        _LOGSNR_MAX=18.0,
    )
    for name in ("_logit_normal_schedule", "ideogram4_sigmas"):
        native_function("comfy_extras/nodes_ideogram4.py", name, scope)
    ideogram = native_class(
        "comfy_extras/nodes_ideogram4.py", "Ideogram4Scheduler", scope, methods=("execute",)
    )
    beta = native_function(
        "comfy/samplers.py", "beta_scheduler", dict(torch=torch, numpy=np, scipy=scipy)
    )
    scope["comfy"] = NS(samplers=NS(beta_scheduler=beta))
    beta_node = native_class(
        "comfy_extras/nodes_custom_sampler.py", "BetaSamplingScheduler", scope, methods=("execute",)
    )
    basic = NS(execute=Mock(return_value=(torch.tensor([1.0, 0.5, 0.0]),)))
    modules["comfy_extras.nodes_ideogram4"] = NS(Ideogram4Scheduler=ideogram)
    modules["comfy_extras.nodes_custom_sampler"] = NS(
        BetaSamplingScheduler=beta_node, BasicScheduler=basic
    )
    return modules


@contextmanager
def prepared_source(root, artifact_id):
    original = load_registry().artifact(artifact_id)
    path = root / "unrelated-name.safetensors"
    path.write_bytes(b"exact native source fixture")
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    row = dict(
        original, artifact=dict(original["artifact"], sha256=checksum, bytes=path.stat().st_size)
    )
    registry = NS(
        artifact=lambda identity: row if identity == row["id"] else None, entries=lambda **_: (row,)
    )
    request = PreparationRequest(
        row["artifact"]["pinned_url"], path, sha256=checksum, expected_size=path.stat().st_size
    )
    with patch("ruinedfooocus.features.models.model_registry.load_registry", return_value=registry):
        proof = record_prepared_native_source(path, request, file_identity(path), root / "cache")
        yield path, row, proof


class NativeSamplingTests(unittest.TestCase):
    def test_prepared_source_performance_to_production_sampler_keeps_native_contract(self):
        cases = (
            (
                "existing:diffusion_models/flux2_dev_fp8mixed.safetensors",
                "Flux2",
                None,
                20,
                1,
                "Flux2Scheduler",
            ),
            (
                "existing:diffusion_models/chroma_radiance_x0.safetensors",
                "ChromaRadiance",
                None,
                30,
                3.5,
                "BetaSamplingScheduler",
            ),
        )
        registry = load_registry()
        chroma = next(
            r["id"] for r in registry.entries() if r.get("native_family") == "ChromaRadiance"
        )
        for artifact_id, family, depth, steps, cfg, scheduler in cases:
            if family == "ChromaRadiance":
                artifact_id = chroma
            with self.subTest(family=family), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                with prepared_source(root, artifact_id) as (path, row, _):
                    performance = recommendations.RecommendationTests()._performance(
                        root / "cache/checkpoints"
                    )
                    performance.model_recommendations.offline = True
                    modules = runtime()
                    modules["comfy.samplers"] = NS(
                        KSampler=NS(SAMPLERS=["euler"], SCHEDULERS=["simple", "normal"])
                    )
                    with patch.dict("sys.modules", modules):
                        data = performance.apply(
                            dict(base_model_name=str(path), performance_selection="Model Defaults"),
                            family,
                        )
                        self.assertEqual(
                            (data["custom_steps"], data["cfg"], data["scheduler"]),
                            (steps, cfg, scheduler),
                        )
                        plan = data[native.KEY]
                        loaded = model(family, depth)
                        sigmas = native.sigmas(plan, loaded, steps, 1024, 1024, 1, scheduler)
                        self.assertGreater(len(sigmas), 2)
                        self.assertEqual(sigmas[-1].item(), 0)
                        statement = next(
                            n
                            for n in ast.walk(ast.Module(body=process_nodes(), type_ignores=[]))
                            if isinstance(n, ast.If)
                            and any(
                                isinstance(c, ast.Call)
                                and isinstance(c.func, ast.Name)
                                and c.func.id == "sample_native"
                                for c in ast.walk(n)
                            )
                        )
                        native_sample = Mock(return_value=torch.zeros(1, 16, 8, 8))

                        scope = dict(
                            native_plan=plan,
                            self=NS(),
                            gen_data=data,
                            path_manager=NS(),
                            worker=NS(check_interrupt=Mock()),
                            sampling_model=loaded,
                            noise="noise",
                            cfg=cfg,
                            sampler_name="euler",
                            fixed_sigmas=sigmas,
                            positive_cond="positive",
                            negative_conditioning="negative",
                            latent_image="latent",
                            noise_options=None,
                            noise_mask="mask",
                            callback_function="callback",
                            comfy=NS(utils=NS(PROGRESS_BAR_ENABLED=False)),
                            seed=42,
                        )
                        with patch.object(native, "sample", native_sample):
                            exec(
                                compile(
                                    ast.Module(body=[statement], type_ignores=[]),
                                    "production native sampler",
                                    "exec",
                                ),
                                scope,
                            )
                        self.assertIs(native_sample.call_args.kwargs["sigmas"], sigmas)
                        self.assertEqual(native_sample.call_args.kwargs["cfg"], cfg)
                        self.assertEqual(plan.identity_basis, "verified_publisher_artifact")

    def test_actual_native_schedules_match_canvas_parameters_and_partial_denoise(self):
        modules = runtime()
        recipes = (
            "native-flux2-dev",
            "native-chromaradiance-radiance-x0",
        )
        with patch.dict("sys.modules", modules):
            for identity in recipes:
                plan = native.plan_from_recipe(load_family_recipe(identity))
                owner = model(plan.family)
                actual = native.sigmas(plan, owner, 20, 1024, 768, 0.5, plan.scheduler)
                full = native.sigmas(plan, owner, 40, 1024, 768, 1, plan.scheduler)
                np.testing.assert_array_equal(actual.numpy(), full[-21:].numpy())
                self.assertEqual(actual[-1].item(), 0)
            beta = native.plan_from_recipe(load_family_recipe(recipes[1]))
            self.assertEqual(dict(beta.parameters), dict(alpha=0.4, beta=0.4))
            old = native.apply_options(
                beta, dict(native_schedule_alpha=0.6, native_schedule_beta=0.6)
            )
            self.assertFalse(
                torch.equal(
                    native.sigmas(beta, model(beta.family), 30, 1024, 1024, 1, beta.scheduler),
                    native.sigmas(old, model(old.family), 30, 1024, 1024, 1, old.scheduler),
                )
            )

    def test_native_model_patches_match_chroma_flow_and_flux_kv_reference_graphs(self):
        class SamplingBase:
            def __init__(self, config):
                self.config = config

            def set_parameters(self, **values):
                self.parameters = values

        scope = dict(
            comfy=NS(
                model_sampling=NS(
                    ModelSamplingDiscreteFlow=SamplingBase, CONST=type("Constant", (), {})
                )
            )
        )
        native_class(
            "comfy_extras/nodes_model_advanced.py", "ModelSamplingSD3", scope, methods=("patch",)
        )
        aura = native_class(
            "comfy_extras/nodes_model_advanced.py",
            "ModelSamplingAuraFlow",
            scope,
            methods=("patch_aura",),
            bases=("ModelSamplingSD3",),
        )
        source = model("ChromaRadiance")
        clone = model("ChromaRadiance")
        clone.add_object_patch = Mock()
        source.clone = Mock(return_value=clone)
        plan = native.plan_from_recipe(load_family_recipe("native-chromaradiance-radiance-x0"))
        with patch.dict(
            sys.modules, {"comfy_extras.nodes_model_advanced": NS(ModelSamplingAuraFlow=aura)}
        ):
            patched = native.patch_model(plan, source, guidance={"sampling_shift": None})
            self.assertIs(patched, clone)
            key, sampling = clone.add_object_patch.call_args.args
            self.assertEqual(key, "model_sampling")
            self.assertEqual(sampling.parameters, dict(shift=1.0, multiplier=1.0))
            self.assertIs(native.patch_model(plan, source, guidance={"sampling_shift": 3}), source)
            self.assertEqual(source.clone.call_count, 1)
        reference_runtime()
        scope = dict(torch=torch, io=NS(NodeOutput=lambda *values: values))
        native_class(
            "comfy_extras/nodes_flux.py",
            "KV_Attn_Input",
            scope,
            methods=("__init__", "__call__", "cleanup"),
        )
        kv = native_class("comfy_extras/nodes_flux.py", "FluxKVCache", scope, methods=("execute",))
        source = model("Flux2", 24)
        source.model.diffusion_model = NS(params=NS())
        clone = model("Flux2", 24)
        clone.set_model_attn1_patch = Mock()
        clone.set_model_post_input_patch = Mock()
        clone.add_object_patch = Mock()
        source.clone = Mock(return_value=clone)
        plan = native.plan_from_recipe(
            load_family_recipe("native-flux2klein9b-klein-distilled-9b-kv")
        )
        with patch.dict(sys.modules, {"comfy_extras.nodes_flux": NS(FluxKVCache=kv)}):
            self.assertIs(native.patch_model(plan, source), clone)
        clone.add_object_patch.assert_called_once_with(
            "diffusion_model.params.default_ref_method", "index_timestep_zero"
        )
        attn = clone.set_model_attn1_patch.call_args.args[0]
        q = k = v = torch.arange(12, dtype=torch.float32).reshape(1, 1, 3, 4)
        attn(q, k, v, dict(reference_image_num_tokens=[1], block_type="single", block_index=0))
        self.assertEqual(len(attn.cache), 1)
        attn.cleanup()
        self.assertEqual(attn.cache, {})

    def test_flux2_distilled_guidance_uses_native_conditioning_separate_from_sampler_cfg(self):
        modules = reference_runtime()
        setter = modules["node_helpers"].conditioning_set_values
        scope = dict(
            node_helpers=NS(conditioning_set_values=setter),
            io=NS(NodeOutput=lambda *values: values),
        )
        node = native_class(
            "comfy_extras/nodes_flux.py", "FluxGuidance", scope, methods=("execute",)
        )
        plan = native.plan_from_recipe(load_family_recipe("native-flux2-dev"))
        positive = [["tokens", {"native": True}]]
        with patch.dict(sys.modules, {"comfy_extras.nodes_flux": NS(FluxGuidance=node)}):
            conditioned = native.condition(plan, positive)
        self.assertEqual(conditioned[0][1]["guidance"], 4)
        self.assertNotIn("guidance", positive[0][1])
        self.assertEqual(plan.guider, "BasicGuider")


if __name__ == "__main__":
    unittest.main()
