"""A workflow file is read with the values ComfyUI's own page would run it with."""

import unittest

from ruinedfooocus.backends.comfy import workflow_templates as wt


def _node(inputs, *, output=False, optional=None):
    class Node:
        OUTPUT_NODE = output

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": inputs, "optional": optional or {}}

    return Node


CLASSES = {
    "Sampler": _node(
        {"steps": ("INT", {"default": 20}), "cfg": ("FLOAT", {"default": 7.0})},
    ),
    "SaveImage": _node({"images": ("IMAGE",)}, output=True),
    "CustomCombo": _node({"choice": ("COMBO", {"options": []})}),
    "Video": _node(
        {"images": ("IMAGE",)},
        optional={
            "depth": ("COMBO", {"options": ["auto", 8], "default": "auto"}),
            "chroma": ("COMBO", {"options": ["auto", "420"], "default": "auto"}),
            "codec": ("COMBO", {"options": ["none", "h264"], "default": "none"}),
        },
        output=True,
    ),
}


def _sampler(node_id, values, links):
    return {
        "id": node_id,
        "type": "Sampler",
        "mode": 0,
        "widgets_values": values,
        "inputs": [
            {"name": name, "link": link, "widget": {"name": name}} for name, link in links.items()
        ],
        "outputs": [{"type": "IMAGE", "links": [9]}],
    }


def _group(uuid, nodes, links, names=("steps", "cfg")):
    return {
        "id": uuid,
        "name": uuid,
        "nodes": nodes,
        "links": links,
        "inputs": [{"name": name, "linkIds": [n]} for n, name in enumerate(names, 1)],
        "outputs": [{"name": "IMAGE", "type": "IMAGE", "linkIds": [9]}],
    }


def _instance(node_id, uuid, link, inputs=None, **values):
    return {
        "id": node_id,
        "type": uuid,
        "mode": 0,
        "inputs": inputs or [],
        "outputs": [{"type": "IMAGE", "links": [link]}],
        **values,
    }


INNER = _group(
    "inner",
    [_sampler(1, [15, 1.0], {"steps": 1, "cfg": 2})],
    [[1, -10, 0, 1, 0, "INT"], [2, -10, 1, 1, 1, "FLOAT"], [9, 1, 0, -20, 0, "IMAGE"]],
)
SAVE = {
    "id": 3,
    "type": "SaveImage",
    "mode": 0,
    "inputs": [{"name": "images", "link": 20}],
    "widgets_values": [],
}


def _load(instance, *groups):
    document = {
        "nodes": [instance, SAVE],
        "links": [[20, instance["id"], 0, 3, 0, "IMAGE"]],
        "definitions": {"subgraphs": [INNER, *groups]},
    }
    return wt.Converter(document, CLASSES).convert()


class GroupValueTests(unittest.TestCase):
    def values(self, flow, key="2:1"):
        found = flow.prompt[key]["inputs"]
        return found["steps"], found["cfg"]

    def test_values_set_on_the_group_replace_those_left_inside(self):
        named = {"steps": 50, "cfg": 3.5}
        flow = _load(
            _instance(2, "inner", 20, widgets_values=[50, 3.5], widgets_values_named=named)
        )
        self.assertEqual(self.values(flow), (50, 3.5))
        self.assertEqual({c.name: c.default for c in flow.controls}, named)

    def test_unnamed_values_follow_the_order_of_the_groups_inputs(self):
        self.assertEqual(
            self.values(_load(_instance(2, "inner", 20, widgets_values=[30, 2.0]))), (30, 2.0)
        )
        # A count that does not match says nothing about which value is which.
        self.assertEqual(
            self.values(_load(_instance(2, "inner", 20, widgets_values=[30]))), (15, 1.0)
        )

    def test_older_files_keep_the_values_inside(self):
        self.assertEqual(self.values(_load(_instance(2, "inner", 20))), (15, 1.0))

    def test_the_outermost_group_wins(self):
        slots = [{"name": "steps", "link": 1}, {"name": "cfg", "link": None}]
        inside = _instance(5, "inner", 9, slots, widgets_values_named={"steps": 8, "cfg": 2.0})
        outer = _group(
            "outer", [inside], [[1, -10, 0, 5, 0, "INT"], [9, 5, 0, -20, 0, "IMAGE"]], ("steps",)
        )
        flow = _load(_instance(2, "outer", 20, widgets_values_named={"steps": 40}), outer)
        self.assertEqual(self.values(flow, "2:5:1"), (40, 2.0))


class NamedValueTests(unittest.TestCase):
    def test_a_value_keeps_its_input_when_comfyui_adds_one_between(self):
        video = {
            "id": 1,
            "type": "Video",
            "mode": 0,
            "inputs": [],
            "outputs": [{"type": "IMAGE", "links": [20]}],
            "widgets_values": ["auto", "h264"],
            "widgets_values_named": {"depth": "auto", "codec": "h264", "upload": "image"},
        }
        flow = wt.Converter(
            {"nodes": [video, SAVE], "links": [[20, 1, 0, 3, 0, "IMAGE"]]}, CLASSES
        ).convert()
        self.assertEqual(flow.prompt["1"]["inputs"], {"depth": "auto", "codec": "h264"})


class CompleteTests(unittest.TestCase):
    def test_missing_values_become_the_nodes_defaults(self):
        prompt = {
            "1": {"class_type": "Sampler", "inputs": {"steps": 4}},
            "2": {"class_type": "Video", "inputs": {"codec": "h264"}},
        }
        wt.complete(prompt, CLASSES)
        self.assertEqual(prompt["1"]["inputs"], {"steps": 4, "cfg": 7.0})
        self.assertEqual(prompt["2"]["inputs"], {"codec": "h264"})
        wt.complete(prompt, CLASSES, optional=True)
        self.assertEqual(
            prompt["2"]["inputs"], {"codec": "h264", "depth": "auto", "chroma": "auto"}
        )

    def test_a_custom_combo_tells_the_place_of_its_choice(self):
        combo = {
            "id": 1,
            "type": "CustomCombo",
            "mode": 0,
            "inputs": [],
            "outputs": [{"type": "INT", "links": [4]}],
            "widgets_values": ["screen", 1, "add", "screen", "soft", ""],
        }
        save = {**SAVE, "inputs": [{"name": "images", "link": 4}]}
        flow = wt.Converter(
            {"nodes": [combo, save], "links": [[4, 1, 0, 3, 0, "INT"]]}, CLASSES
        ).convert()
        inputs = wt.complete(flow.prompt, CLASSES)["1"]["inputs"]
        self.assertEqual((inputs["choice"], inputs["index"]), ("screen", 1))
        inputs["choice"] = "soft"  # As when the user picks another.
        self.assertEqual(wt.complete(flow.prompt, CLASSES)["1"]["inputs"]["index"], 2)


if __name__ == "__main__":
    unittest.main()
