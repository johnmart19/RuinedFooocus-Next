"""Refine faces: finding them, the region drawn again, and its place in the workflow."""

import unittest

import numpy as np

from ruinedfooocus.backends.comfy.rf_nodes import face_region
from ruinedfooocus.features.generation import comfy_templates as ct
from ruinedfooocus.features.image_processing.face_finder import boxes_from


class FinderTests(unittest.TestCase):
    def test_overlapping_and_weak_hits_are_dropped_and_the_largest_comes_first(self):
        rows = [[100, 100, 40, 40, 0.9], [102, 101, 40, 40, 0.8], [300, 300, 90, 90, 0.7]]
        rows.append([500, 500, 60, 60, 0.1])
        boxes = boxes_from(np.array([rows], np.float32).transpose(0, 2, 1), 0.5)
        self.assertEqual(boxes, [(510, 510, 690, 690), (160, 160, 240, 240)])


class RegionTests(unittest.TestCase):
    def test_the_region_is_square_and_stays_inside(self):
        for box in ((0, 0, 50, 60), (900, 700, 1020, 760), (0, 0, 1024, 768)):
            left, top, right, bottom = face_region(box, 1024, 768)
            self.assertEqual(right - left, bottom - top)
            self.assertTrue(left >= 0 and top >= 0 and right <= 1024 and bottom <= 768)


class WorkflowTests(unittest.TestCase):
    def test_faces_are_refined_between_the_decoder_and_the_saved_picture(self):
        prompt = {
            "1": {"class_type": "UNETLoader", "inputs": {}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": "a fox"}},
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["1", 0],
                    "positive": ["2", 0],
                    "negative": ["2", 0],
                    "steps": 30,
                    "cfg": 4,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                },
            },
            "4": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["1", 2]}},
            "5": {"class_type": "SaveImage", "inputs": {"images": ["4", 0]}},
        }
        ct._use_face_detail(prompt, {"seed": 8})
        self.assertEqual(prompt["5"]["inputs"]["images"], ["rf:faces", 0])
        faces = prompt["rf:faces"]["inputs"]
        self.assertEqual(faces["image"], ["4", 0])
        self.assertEqual((faces["cfg"], faces["seed"]), (4, 8))
        self.assertTrue(prompt["rf:face-prompt"]["inputs"]["text"].startswith("a fox"))
        self.assertEqual(prompt["2"]["inputs"]["text"], "a fox")


if __name__ == "__main__":
    unittest.main()
