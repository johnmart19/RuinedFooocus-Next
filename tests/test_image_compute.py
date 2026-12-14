"""Saved compute choices become ComfyUI launch flags."""

import argparse
import unittest
from unittest.mock import patch

from ruinedfooocus.backends.comfy import comfy_args, image_compute


def parsed():
    parser = argparse.ArgumentParser()
    comfy_args.add_comfy_arguments(parser)
    return parser.parse_args([])


class AttentionChoiceTests(unittest.TestCase):
    def test_an_attention_package_that_is_missing_keeps_auto(self):
        # ComfyUI exits at startup when the chosen attention package is missing.
        args = parsed()
        with patch.object(image_compute, "_installed", return_value=False):
            image_compute.apply_compute(args, {"image_attention": "Sage"})
        self.assertFalse(args.use_sage_attention)

    def test_installed_and_built_in_attention_choices_apply(self):
        args = parsed()
        with patch.object(image_compute, "_installed", return_value=True):
            image_compute.apply_compute(args, {"image_attention": "Flash"})
        self.assertTrue(args.use_flash_attention)
        args = parsed()
        image_compute.apply_compute(args, {"image_attention": "CK"})
        self.assertTrue(args.use_ck_attention)
