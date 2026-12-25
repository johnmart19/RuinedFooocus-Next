"""Settings > Hardware & Runtime > System report: facts, problems and what stays out."""

import json
import unittest
from unittest.mock import patch

from ruinedfooocus.packaging import hardware_report as report

GPU = {"name": "Radeon RX 7900 XTX", "pci_id": "1002:744c", "integrated": False}
BACKENDS = [{"id": "rocm", "supported": True}, {"id": "cpu", "supported": True}]


def payload(**changes):
    return {
        "os_label": "Linux",
        "gpus": {"state": "detected"},
        "adapters": [GPU],
        "runtimes": {"torch": "2.15.0+rocm", "kind": "rocm"},
        "image_backends": BACKENDS,
        "native_sources": {"checked_at": 1798168770.4, "last_result": "ok"},
        "torch_platform": "rocm",
        "components": {"llm": {"paths": {"Vulkan": "C:/Users/someone/llama"}}},
        **changes,
    }


class HardwareReportTests(unittest.TestCase):
    def build(self, automatic_cpu=False, comfyui="0.50.0", free=500 * report.GB, **changes):
        disk = type("Disk", (), {"free": free})
        with (
            patch.object(
                report, "_cards", return_value=[GPU] if changes.get("adapters", 1) else []
            ),
            patch.object(report, "_comfyui_version", return_value=comfyui),
            patch("shutil.disk_usage", return_value=disk),
        ):
            return report.build(payload(**changes), app_version="2", automatic_cpu=automatic_cpu)

    def texts(self, **changes):
        return [row["text"] for row in self.build(**changes)["problems"]]

    def test_a_healthy_pc_has_no_problems_and_no_folders(self):
        facts = self.build()
        self.assertEqual(facts["problems"], [])
        self.assertEqual(facts["update"], {"checked_at": 1798168770.4, "ok": True})
        self.assertTrue(facts["processor"])
        self.assertNotIn("someone", json.dumps(facts))

    def test_each_problem_says_what_to_do(self):
        cases = {
            "The installed PyTorch can't use": dict(runtimes={"torch": "2+cpu", "kind": "cpu"}),
            "Pictures run on the processor now": dict(automatic_cpu=True),
            "PyTorch is not installed": dict(runtimes={}),
            "ComfyUI is missing": dict(comfyui=None),
            "could not read the list": dict(gpus={"state": "unknown"}),
            "No graphics card": dict(adapters=[]),
            "was undone": dict(native_sources={"last_result": "rolled back: C:/x"}),
            "almost full": dict(free=report.GB),
        }
        for expected, changes in cases.items():
            with self.subTest(expected):
                found = self.build(**changes)["problems"]
                self.assertEqual(len(found), 1, found)
                self.assertIn(expected, found[0]["text"])
                self.assertTrue(found[0]["action"])

    def test_a_chosen_processor_is_no_problem(self):
        cpu = {"torch": "2+cpu", "kind": "cpu"}
        self.assertEqual(self.texts(cpu_everywhere=True, runtimes=cpu), [])

    def test_two_equal_cards_keep_their_own_facts(self):
        known = [
            dict(pci_id="1002:744c", name="Card", memory=24 * report.GB, driver="1"),
            dict(pci_id="1002:744c", name="Card", memory=20 * report.GB, driver="2"),
        ]
        with (
            patch.object(report, "_windows_cards", return_value=known),
            patch.object(report, "_linux_cards", return_value=known),
        ):
            rows = report._cards([GPU, GPU], None)
        self.assertEqual([row["driver"] for row in rows], ["1", "2"])


if __name__ == "__main__":
    unittest.main()
