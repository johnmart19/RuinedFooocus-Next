"""Ideogram's caption is written once for a prompt and a shape, not for every size or after
every other model."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ruinedfooocus.backends.comfy import captions
from ruinedfooocus.features.generation import comfy_templates as ct


def graph(width, height, lora="writer.safetensors", **more):
    return {
        "1": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen.safetensors"}},
        "2": {
            "class_type": "LoraLoader",
            "inputs": {"clip": ["1", 0], "lora_name": lora, "strength_clip": 1},
        },
        "5": {"class_type": "PrimitiveInt", "inputs": {"value": width}},
        "7": {
            "class_type": captions.NODE,
            "inputs": {"clip": ["2", 0], "seed": 42, "width": ["5", 0], "height": height},
        },
        "9": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height}},
        **more,
    }


class CaptionTests(unittest.TestCase):
    def setUp(self):
        self.calls = []

        class Node:
            @classmethod
            def execute(cls, clip, prompt, seed, width=None, height=None, images=None, top_k=20):
                self.calls.append((prompt, seed, width, height))
                return SimpleNamespace(args=(f"caption {len(self.calls)}",))

        self.node = Node
        for item in (
            patch.object(captions, "_written", type(captions._written)()),
            patch.dict(captions._writer, {"files": ""}),
        ):
            item.start()
            self.addCleanup(item.stop)
        self.assertTrue(captions.install({captions.NODE: Node}))
        self.assertTrue(captions.install({captions.NODE: Node}))  # Twice changes nothing.

    def write(self, prompt="a fox", seed=42, **values):
        values = {"width": 1024, "height": 1024, **values}
        return self.node.execute(clip=object(), prompt=prompt, seed=seed, **values).args[0]

    def test_a_caption_outlives_another_models_run(self):
        captions.writer(graph(1024, 1024))
        first = self.write()
        captions.writer({"1": {"class_type": "KSampler", "inputs": {"seed": 1}}})
        captions.writer(graph(2048, 2048))
        self.assertEqual(self.write(width=2048, height=2048), first)
        self.assertEqual(len(self.calls), 1)

    def test_whatever_changes_the_caption_writes_another(self):
        captions.writer(graph(1024, 1024))
        seen = {
            self.write(),
            self.write(prompt="a cat"),
            self.write(seed=43),  # After a broken answer.
            self.write(width=1920, height=1080),
            self.write(top_k=5),
        }
        captions.writer(graph(1024, 1024, lora="other.safetensors"))
        seen.add(self.write())
        self.assertEqual(len(seen), 6)

    def test_an_edit_looks_at_its_pictures_each_time(self):
        for _ in range(2):
            self.write(images={"image1": object()})
        self.assertEqual(len(self.calls), 2)
        self.write(images={"image1": None})
        self.write(images={})
        self.assertEqual(len(self.calls), 3)

    def test_old_captions_go(self):
        for number in range(captions.KEPT + 10):
            self.write(prompt=str(number))
        self.assertEqual(len(captions._written), captions.KEPT)

    def test_the_writer_gets_the_shape_and_the_picture_keeps_its_size(self):
        for width, height, smallest in ((2048, 2048, (16, 16)), (3840, 2160, (256, 144))):
            prompt = graph(width, height)
            ct.caption_by_shape(prompt)
            given = prompt["7"]["inputs"]
            self.assertEqual((given["width"], given["height"]), smallest)
            self.assertEqual(prompt["9"]["inputs"], {"width": width, "height": height})
        odd = graph(1023, 16000)  # Reduced it would pass the node's limit: as it was.
        ct.caption_by_shape(odd)
        self.assertEqual(odd["7"]["inputs"]["height"], 16000)


if __name__ == "__main__":
    unittest.main()
