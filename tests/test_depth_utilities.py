"""The Editor lists a still-image utility only when its components can be resolved."""

import unittest
from unittest.mock import patch

from ruinedfooocus.features.image_processing import depth_utilities, utility_defaults


class RunnableUtilityTests(unittest.TestCase):
    def test_a_utility_is_listed_only_when_every_component_has_a_default(self):
        fields = [field for field, *_ in depth_utilities._module("face-landmarks").COMPONENTS]
        with patch.object(utility_defaults, "default_components", return_value={}):
            self.assertFalse(depth_utilities.runnable(object(), "face-landmarks"))
        found = dict.fromkeys(fields, "installed.safetensors")
        with patch.object(utility_defaults, "default_components", return_value=found):
            self.assertTrue(depth_utilities.runnable(object(), "face-landmarks"))
