"""Unit tests for ComfyUI workflow template conversion."""

import unittest

from ruinedfooocus.backends.comfy import workflow_templates as wt
from ruinedfooocus.backends.comfy.workflow_templates import Converter, widget_names


class _NestedComboNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pose_data": ("MHR_POSE_DATA", {}),
                "format": (
                    "COMFY_DYNAMICCOMBO_V3",
                    {
                        "options": [
                            {
                                "key": "glb",
                                "inputs": {
                                    "required": {
                                        "mesh_style": (
                                            "COMFY_DYNAMICCOMBO_V3",
                                            {
                                                "options": [
                                                    {
                                                        "key": "scail",
                                                        "inputs": {
                                                            "required": {
                                                                "stick_radius_m": ("FLOAT", {}),
                                                            }
                                                        },
                                                    }
                                                ]
                                            },
                                        ),
                                        "bone_smooth_window": ("INT", {}),
                                    }
                                },
                            }
                        ]
                    },
                ),
                "fps": ("FLOAT", {}),
            }
        }


class _Save3DNode:
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_3d": ("FILE_3D_GLB", {}),
                "filename_prefix": ("STRING", {}),
                "viewport_state": ("LOAD_3D", {}),
                "width": ("INT", {}),
                "height": ("INT", {}),
            }
        }


class _MathNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"expression": ("STRING", {}), "values.b": ("INT", {})}}


class _SiblingWidgetNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"length": ("INT", {})}}


class WorkflowTemplateTests(unittest.TestCase):
    def test_unlinked_subgraph_scalar_fanout_populates_widgetless_consumer(self):
        doc = {
            "nodes": [
                {
                    "id": 10,
                    "type": "sg-1",
                    "inputs": [{"name": "length", "type": "INT", "link": None}],
                },
                {
                    "id": 2,
                    "type": "Save3DAdvanced",
                    "inputs": [{"name": "model_3d", "type": "FILE_3D_GLB", "link": 1}],
                    "widgets_values": ["3d/ComfyUI", "", 1024, 1024],
                },
            ],
            "links": [[1, 10, 0, 2, 0, "FILE_3D_GLB"]],
            "definitions": {
                "subgraphs": [
                    {
                        "id": "sg-1",
                        "inputs": [{"name": "length", "type": "INT", "linkIds": [101, 102]}],
                        "outputs": [{"name": "out", "type": "FILE_3D_GLB", "linkIds": [103]}],
                        "nodes": [
                            {
                                "id": 1,
                                "type": "SiblingWidget",
                                "inputs": [
                                    {
                                        "name": "length",
                                        "type": "INT",
                                        "widget": {"name": "length"},
                                        "link": 101,
                                    }
                                ],
                                "widgets_values": [81],
                            },
                            {
                                "id": 2,
                                "type": "ComfyMathExpression",
                                "inputs": [{"name": "values.b", "type": "INT", "link": 102}],
                                "widgets_values": ["b - 1"],
                            },
                            {
                                "id": 3,
                                "type": "BuildPoseFile",
                                "inputs": [{"name": "b", "type": "INT", "link": 104}],
                                "widgets_values": ["glb", "scail", 0.022, 0, 24],
                            },
                        ],
                        "links": [
                            [101, -10, 0, 1, 0, "INT"],
                            [102, -10, 0, 2, 0, "INT"],
                            [104, 2, 0, 3, 0, "INT"],
                            [103, 3, 0, -20, 0, "FILE_3D_GLB"],
                        ],
                    }
                ]
            },
        }
        flow = Converter(
            doc,
            {
                "SiblingWidget": _SiblingWidgetNode,
                "ComfyMathExpression": _MathNode,
                "BuildPoseFile": _NestedComboNode,
                "Save3DAdvanced": _Save3DNode,
            },
        ).convert()
        self.assertEqual(flow.prompt["10:2"]["inputs"]["values.b"], 81)

    def test_nested_v3_dynamic_combo_and_load3d_widgets(self):
        pose_values = ["glb", "scail", 0.022, 0, 24]
        self.assertEqual(
            widget_names(_NestedComboNode, pose_values),
            [
                "format",
                "format.mesh_style",
                "format.mesh_style.stick_radius_m",
                "format.bone_smooth_window",
                "fps",
            ],
        )

        doc = {
            "nodes": [
                {
                    "id": 1,
                    "type": "BuildPoseFile",
                    "widgets_values": pose_values,
                    "outputs": [{"name": "3d", "type": "FILE_3D_GLB", "links": [1]}],
                },
                {
                    "id": 2,
                    "type": "Save3DAdvanced",
                    "inputs": [{"name": "model_3d", "type": "FILE_3D_GLB", "link": 1}],
                    "widgets_values": ["3d/ComfyUI", "", 1024, 1024],
                },
            ],
            "links": [[1, 1, 0, 2, 0, "FILE_3D_GLB"]],
        }
        flow = Converter(
            doc, {"BuildPoseFile": _NestedComboNode, "Save3DAdvanced": _Save3DNode}
        ).convert()
        self.assertEqual(
            flow.prompt["1"]["inputs"],
            {
                "format": "glb",
                "format.mesh_style": "scail",
                "format.mesh_style.stick_radius_m": 0.022,
                "format.bone_smooth_window": 0,
                "fps": 24,
            },
        )
        self.assertEqual(
            flow.prompt["2"]["inputs"],
            {
                "model_3d": ["1", 0],
                "filename_prefix": "3d/ComfyUI",
                "viewport_state": "",
                "width": 1024,
                "height": 1024,
            },
        )


class KeptWorkflowTests(unittest.TestCase):
    """A workflow is converted once; what is installed is asked again."""

    def test_a_lora_installed_later_is_offered(self):
        from unittest.mock import patch

        from ruinedfooocus.features.generation import comfy_templates as ct

        files, asked = ["one.safetensors"], []

        class Loader:
            @classmethod
            def INPUT_TYPES(cls):
                asked.append(1)
                return {"required": {"lora_name": (list(files),)}}

        kind, options = wt.widget_schema(Loader, "lora_name")
        control = wt.Control("lora", "1", "lora_name", kind=kind, options=options)
        flow = wt.Workflow({"1": {"class_type": "Loader", "inputs": {}}}, [control], ["1"])
        with (
            patch.object(ct, "_converted", return_value=flow),
            patch.object(ct, "_node_class", return_value=Loader),
        ):
            ct.workflow("any")
            ct.workflow("any")
            self.assertEqual(len(asked), 1)  # Kept for a few seconds.
            files.append("two.safetensors")
            wt._INPUTS.clear()  # Those seconds are over.
            choices = ct.workflow("any").controls[0].options["choices"]
        self.assertEqual(choices, ["one.safetensors", "two.safetensors"])


if __name__ == "__main__":
    unittest.main()


class _StructuredWidgetNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {}),
                "crop_region": ("BOUNDING_BOX", {"default": {"x": 0}, "socketless": True}),
                "frame_rate": ("FLOAT,INT", {"default": 25.0, "widgetType": "FLOAT"}),
                "color_palette": ("COLORS", {"default": []}),
                "batch_size": ("INT", {"default": 1}),
            }
        }


class _VideoNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"fps": ("FLOAT", {})}}


class _SaveVideoNode:
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video": ("VIDEO", {}), "filename_prefix": ("STRING", {})}}


class ConverterGapTests(unittest.TestCase):
    def test_structured_and_multi_type_widgets_keep_their_saved_values(self):
        # A crop region, a colour palette and a FLOAT,INT frame rate are widgets:
        # skipping them shifted every later value (batch size got the frame rate).
        values = [{"x": 10, "width": 64}, 24, ["#112233"], 1]
        self.assertEqual(
            widget_names(_StructuredWidgetNode, values),
            ["crop_region", "frame_rate", "color_palette", "batch_size"],
        )

    def test_a_subgraph_output_whose_link_was_lost_uses_its_one_unconnected_output(self):
        # LTX-2 LoRA: the subgraph's VIDEO output names link 265, which does not
        # exist; its CreateVideo output is the only unconnected VIDEO output.
        doc = {
            "nodes": [
                {"id": 92, "type": "sg-video", "inputs": []},
                {
                    "id": 75,
                    "type": "SaveVideo",
                    "inputs": [{"name": "video", "type": "VIDEO", "link": 252}],
                    "widgets_values": ["video/LTX-2"],
                },
            ],
            "links": [[252, 92, 0, 75, 0, "VIDEO"]],
            "definitions": {
                "subgraphs": [
                    {
                        "id": "sg-video",
                        "inputs": [],
                        "outputs": [{"name": "VIDEO", "type": "VIDEO", "linkIds": [265]}],
                        "nodes": [
                            {
                                "id": 97,
                                "type": "CreateVideo",
                                "inputs": [],
                                "outputs": [{"name": "VIDEO", "type": "VIDEO", "links": []}],
                                "widgets_values": [24],
                            }
                        ],
                        "links": [],
                    }
                ]
            },
        }
        flow = Converter(doc, {"CreateVideo": _VideoNode, "SaveVideo": _SaveVideoNode}).convert()
        self.assertEqual(flow.prompt["75"]["inputs"]["video"], ["92:97", 0])


class _LoraStackNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {}),
                "loras": (
                    "COMFY_DYNAMICGROUP_V3",
                    {
                        "template": {
                            "required": {
                                "lora_name": ("COMBO", {"options": []}),
                                "strength": ("FLOAT", {"default": 1.0}),
                                "enabled": ("BOOLEAN", {"default": True}),
                            }
                        },
                        "min": 1,
                        "max": 20,
                    },
                ),
            }
        }


class _BoxesNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"editor_state": ("BOUNDING_BOXES", {"default": []})}}


class RowGroupAndListTests(unittest.TestCase):
    def test_load_lora_rows_are_saved_as_group_row_field(self):
        # MiniMax character swap: one row (count first), then file, strength, on.
        values = [1, "h3_swap.safetensors", 0.8, True]
        self.assertEqual(
            widget_names(_LoraStackNode, values),
            [None, "loras.0.lora_name", "loras.0.strength", "loras.0.enabled"],
        )

    def test_a_list_widget_value_is_wrapped_so_it_is_not_read_as_a_link(self):
        doc = {
            "nodes": [
                {
                    "id": 1,
                    "type": "Boxes",
                    "title": "Layout",
                    "inputs": [],
                    "widgets_values": [[{"x": 0, "y": 0}]],
                },
                {
                    "id": 2,
                    "type": "SaveImage",
                    "inputs": [{"name": "images", "type": "IMAGE", "link": 1}],
                    "widgets_values": ["ComfyUI"],
                },
            ],
            "links": [[1, 1, 0, 2, 0, "IMAGE"]],
        }

        class _Save:
            OUTPUT_NODE = True

            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {"images": ("IMAGE", {}), "filename_prefix": ("STRING", {})}}

        flow = Converter(doc, {"Boxes": _BoxesNode, "SaveImage": _Save}).convert()
        self.assertEqual(
            flow.prompt["1"]["inputs"]["editor_state"], {"__value__": [{"x": 0, "y": 0}]}
        )
        self.assertEqual(flow.titles["1"], "Layout")
