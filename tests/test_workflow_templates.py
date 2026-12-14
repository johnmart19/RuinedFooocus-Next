"""Unit tests for ComfyUI workflow template conversion."""

import unittest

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


class WorkflowTemplateTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
