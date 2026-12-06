"""Cleanup belongs to the actual job and never performs a discovery probe."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from ruinedfooocus.app import resource_lifecycle as life


class WorkerCleanupTests(unittest.TestCase):
    # The worker loop's eviction and probe checks run in test_native_step.py.

    def test_only_the_actual_owner_can_reset_its_native_interrupt(self):
        memory = SimpleNamespace(interrupt_current_processing=Mock(), soft_empty_cache=Mock())
        jobs = life.JobRegistry()
        a, b = jobs.create(), jobs.create()
        a.state["native_interrupt"] = True
        with patch.dict("sys.modules", {"comfy.model_management": memory}):
            with life.job_scope(b), self.assertRaises(life.OwnershipError):
                life.cleanup_interrupt(a)
            with life.job_scope(a):
                life.cleanup_interrupt(a)
                life.cleanup_interrupt(a)
        memory.interrupt_current_processing.assert_called_once_with(False)
        memory.soft_empty_cache.assert_not_called()
