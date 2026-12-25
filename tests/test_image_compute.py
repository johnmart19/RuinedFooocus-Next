"""Saved compute choices become ComfyUI launch flags."""

import argparse
import unittest
from unittest.mock import patch

from ruinedfooocus.backends.comfy import comfy_args, image_compute
from ruinedfooocus.packaging import sage_attention


def parsed():
    parser = argparse.ArgumentParser()
    comfy_args.add_comfy_arguments(parser)
    return parser.parse_args([])


class AttentionChoiceTests(unittest.TestCase):
    @patch.object(sage_attention, "supported", return_value=True)
    @patch.object(sage_attention.subprocess, "run")
    def test_sage_installs_only_on_request(self, run, supported):
        args = parsed()
        with (
            patch.object(image_compute, "_installed", return_value=False),
            patch.object(sage_attention, "version", return_value="2.15.0+rocm10.2.0"),
            patch.object(sage_attention.sys, "platform", "win32"),
        ):
            image_compute.apply_compute(args, {"image_attention": "Sage"}, ["--use-ck-attention"])
            sage_attention.prepare_sage(args, install=True)
            run.assert_not_called()
            image_compute.apply_compute(args, {"image_attention": "Sage"})
            sage_attention.prepare_sage(args, install=False)
            run.assert_not_called()
            self.assertFalse(args.use_sage_attention)
            sage_attention.prepare_sage(args, install=True)
            command = run.call_args_list[0].args[0]
            self.assertIn("--no-deps", command)
            self.assertIn("sageattention==1.0.6", command)
            self.assertIn("triton-windows>=3.9,<3.10", command)
            self.assertTrue(args.use_sage_attention)

    def test_sage_cli_import_failure_falls_back_without_reinstalling(self):
        args = parsed()
        args.use_sage_attention = True
        with (
            patch.object(sage_attention, "supported", return_value=True),
            patch.object(image_compute, "_installed", return_value=True),
            patch.object(sage_attention.subprocess, "run", side_effect=OSError("failed")) as run,
        ):
            sage_attention.prepare_sage(args, install=True)
        run.assert_called_once()
        self.assertIn("from sageattention import sageattn", run.call_args.args[0])
        self.assertFalse(args.use_sage_attention)

    def test_the_fast_options_are_those_of_the_pinned_comfyui(self):
        import ast
        from pathlib import Path

        source = Path(__file__).resolve().parents[1] / "repositories/ComfyUI/comfy/cli_args.py"
        if not source.is_file():
            self.skipTest("ComfyUI is not installed")
        listed = next(
            node
            for node in ast.parse(source.read_text(encoding="utf-8")).body
            if isinstance(node, ast.ClassDef) and node.name == "PerformanceFeature"
        )
        values = {item.value.value for item in listed.body if isinstance(item, ast.Assign)}
        self.assertEqual({item.value for item in comfy_args.PerformanceFeature}, values)

    def test_installed_and_built_in_attention_choices_apply(self):
        args = parsed()
        with patch.object(image_compute, "_installed", return_value=True):
            image_compute.apply_compute(args, {"image_attention": "Flash"})
        self.assertTrue(args.use_flash_attention)
        args = parsed()
        image_compute.apply_compute(args, {"image_attention": "CK"})
        self.assertTrue(args.use_ck_attention)
