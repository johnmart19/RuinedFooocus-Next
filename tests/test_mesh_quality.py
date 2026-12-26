"""3D quality sets the values that keep fine details; those set by hand win."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ruinedfooocus.app import resource_monitor
from ruinedfooocus.features.generation import comfy_templates as ct, mesh_picture

NODES = {
    "94": "Trellis2UpsampleStage",
    "241": "RemeshMesh",
    "186": "DecimateMesh",
    "196": "UnwrapMesh",
    "224": "BakeNormalMapFromMesh",
    "233": "BakeAmbientOcclusion",
}
OPTIONS = [
    dict(ct.MESH_QUALITY_OPTION),
    {"name": "Texture Resolution", "label": "Texture resolution", "node": "5", "widget": "value"},
    *(
        {"name": name, "label": name, "node_input": True}
        for name in (
            "94.target_resolution",
            "241.resolution",
            "241.smooth_iters",
            "186.target_face_count",
            "196.resolution",
            "196.padding",
            "224.resolution",
            "233.resolution",
        )
    ),
]


class MeshQualityTests(unittest.TestCase):
    def setUp(self):
        prompt = {key: {"class_type": kind, "inputs": {}} for key, kind in NODES.items()}
        for name, value in (
            ("workflow", SimpleNamespace(prompt=prompt)),
            ("options", OPTIONS),
        ):
            patcher = patch.object(ct, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def chosen(self, values, card_gb=24):
        sample = {"vram": {"total": card_gb * 1024**3}}
        with patch.object(resource_monitor, "sample", return_value=sample):
            return ct._with_mesh_quality("mesh", values)

    def test_best_sets_every_value(self):
        self.assertEqual(
            self.chosen({ct.MESH_QUALITY: "Best"}),
            {
                "94.target_resolution": 2048,
                "241.resolution": 2048,
                "241.smooth_iters": 5,
                "186.target_face_count": 3_000_000,
                "196.resolution": 4096,
                "196.padding": 3,
                "224.resolution": 4096,
                "233.resolution": 2048,
                "Texture Resolution": 8192,
            },
        )

    def test_the_level_shown_as_the_default_is_used(self):
        self.assertEqual(
            self.chosen({}), self.chosen({ct.MESH_QUALITY: ct.MESH_QUALITY_OPTION["default"]})
        )
        self.assertTrue(self.chosen({}))

    def test_rfs_own_switches_reach_no_node(self):
        self.assertNotIn("rf.mesh_prepare", self.chosen({"rf.mesh_prepare": False}))

    def test_a_smaller_card_keeps_the_usual_shape_size(self):
        self.assertNotIn("94.target_resolution", self.chosen({ct.MESH_QUALITY: "Best"}, 12))

    def test_the_surface_is_not_rebuilt_finer_than_the_shape(self):
        shape = ct.workflow("mesh").prompt["94"]["inputs"]
        shape["target_resolution"] = 1024
        self.assertEqual(self.chosen({})["241.resolution"], 1024)
        shape["target_resolution"] = 1536
        self.assertEqual(self.chosen({})["241.resolution"], 1536)
        # A smaller card leaves the finest shape out, and its grid with it.
        best = {ct.MESH_QUALITY: "Best"}
        self.assertEqual(self.chosen(best, card_gb=12)["241.resolution"], 1536)
        self.assertEqual(self.chosen(best)["241.resolution"], 2048)

    def test_values_set_by_hand_win_and_standard_changes_nothing(self):
        found = self.chosen({ct.MESH_QUALITY: "High", "241.smooth_iters": 0})
        self.assertEqual((found["241.smooth_iters"], found["241.resolution"]), (0, 1536))
        self.assertEqual(self.chosen({ct.MESH_QUALITY: "Standard"}), {})
        self.assertEqual(self.chosen({"241.resolution": 512})["241.resolution"], 512)
        standard = {ct.MESH_QUALITY: "Standard", "241.resolution": 512}
        self.assertEqual(self.chosen(standard), {"241.resolution": 512})

    def test_only_detailed_mesh_workflows_offer_it(self):
        flow = SimpleNamespace(prompt={"1": {"class_type": "RemeshMesh", "inputs": {}}})
        self.assertFalse(ct._makes_detailed_mesh(flow))
        self.assertTrue(ct._makes_detailed_mesh(ct.workflow("mesh")))

    def test_switched_model_flips_primitive_boolean_to_match_selected_loader(self):
        prompt = {
            "40": {"class_type": "UNETLoader", "inputs": {"unet_name": "trellis_2.safetensors"}},
            "319": {"class_type": "UNETLoader", "inputs": {"unet_name": "pixal3d.safetensors"}},
            "316": {"class_type": "PrimitiveBoolean", "inputs": {"value": False}},
            "318": {
                "class_type": "ComfySwitchNode",
                "inputs": {"on_false": ["319", 0], "on_true": ["40", 0], "switch": ["316", 0]},
            },
        }
        ct._select_switched_model(prompt, "40")
        self.assertTrue(prompt["316"]["inputs"]["value"])
        ct._select_switched_model(prompt, "319")
        self.assertFalse(prompt["316"]["inputs"]["value"])

    def test_a_workflow_without_a_picture_step_still_runs_and_best_stays_lossless(self):
        # Hunyuan3D: around() asks for the plain run with one value.
        for level, packed in (("Standard", 1), ("Best", 0)):
            job = ct.pipeline("mesh")
            data = {ct.OPTIONS_KEY: {"mesh": {ct.MESH_QUALITY: level}}}
            with (
                patch.object(ct, "template_kind", return_value="3d"),
                patch.object(mesh_picture, "around", lambda *given: given[3](None)),
                patch.object(job, "_make", return_value=["model"]) as make,
                patch.object(ct, "_compact_meshes") as compact,
            ):
                self.assertEqual(job.process(data), ["model"])
            make.assert_called_once()
            self.assertEqual(compact.call_count, packed)

    def test_a_turbo_switch_stays_as_the_user_set_it(self):
        prompt = {
            "1": {"class_type": "UNETLoader", "inputs": {}},
            "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0]}},
            "3": {"class_type": "PrimitiveBoolean", "inputs": {"value": True}},
            "4": {
                "class_type": "ComfySwitchNode",
                "inputs": {"on_false": ["1", 0], "on_true": ["2", 0], "switch": ["3", 0]},
            },
        }
        ct._select_switched_model(prompt, "1")
        self.assertTrue(prompt["3"]["inputs"]["value"])
        self.assertEqual(ct._model_switch_nodes(prompt), set())


if __name__ == "__main__":
    unittest.main()
