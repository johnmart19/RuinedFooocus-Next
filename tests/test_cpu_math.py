"""Matrix math through oneDNN gives what PyTorch's own functions give."""

import subprocess
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as functional

from ruinedfooocus.backends.comfy import cpu_math


class CpuMathTests(unittest.TestCase):
    def close(self, found, expected):
        self.assertEqual(found.shape, expected.shape)
        torch.testing.assert_close(found, expected, atol=2e-4, rtol=2e-4)

    def test_linear_layers_of_every_shape(self):
        with torch.no_grad():
            weight, bias = torch.randn(96, 64), torch.randn(96)
            for shape in ((40, 64), (2, 33, 64), (2, 3, 5, 64)):
                for added in (bias, None):
                    data = torch.randn(shape)
                    self.close(
                        cpu_math.linear(data, weight, added), functional.linear(data, weight, added)
                    )

    def test_batched_products(self):
        left, right = torch.randn(3, 20, 32), torch.randn(3, 32, 27)
        self.close(cpu_math.product(left, right), torch.bmm(left, right))
        # Transposed views, as attention passes them.
        turned = torch.randn(3, 27, 32).transpose(1, 2)
        self.close(cpu_math.product(left, turned), torch.bmm(left, turned))

    def test_attention_with_and_without_masks(self):
        query, key, value = (torch.randn(2, 4, n, 16) for n in (30, 25, 25))
        chosen = torch.rand(2, 1, 30, 25) > 0.3
        chosen[..., 0] = True  # A row that may look at nothing has no answer.
        for mask in (None, chosen, torch.randn(30, 25)):
            for scale in (None, 0.7):
                expected = functional.scaled_dot_product_attention(
                    query, key, value, attn_mask=mask, scale=scale
                )
                self.close(cpu_math.attention(query, key, value, mask, scale), expected)
                rows, cpu_math.SCORES_BYTES = cpu_math.SCORES_BYTES, 4 * 8 * 25 * 7
                try:  # Seven rows at a time.
                    self.close(cpu_math.attention(query, key, value, mask, scale), expected)
                finally:
                    cpu_math.SCORES_BYTES = rows

    def test_installed_functions_agree_and_leave_the_rest_alone(self):
        # In a process of its own: they replace PyTorch's functions.
        code = """
import torch, torch.nn.functional as F
from unittest.mock import patch
from ruinedfooocus.backends.comfy import cpu_math
torch.manual_seed(1)
a, b, i = torch.randn(4, 80, 64), torch.randn(4, 64, 90), torch.randn(4, 80, 90)
w, q = torch.randn(128, 64), torch.randn(1, 4, 80, 64)
nan = torch.full_like(i, float("nan"))
def run():
    with torch.no_grad():
        return [torch.bmm(a, b), torch.baddbmm(i, a, b, beta=0.5, alpha=2),
                torch.baddbmm(nan, a, b, beta=0), F.linear(a, w), F.linear(a[0, 0], w),
                F.scaled_dot_product_attention(q, q, q),
                F.scaled_dot_product_attention(q, q, q, is_causal=True),
                torch.bmm(a.double(), b.double()).float()]
before = run()
with patch.object(cpu_math, "needed", return_value=True):
    assert cpu_math.install() and cpu_math.install()
for old, new in zip(before, run(), strict=True):
    torch.testing.assert_close(new, old, atol=2e-4, rtol=2e-4)
x = a.clone().requires_grad_()
F.linear(x, w).sum().backward()
assert x.grad is not None
"""
        root = Path(cpu_math.__file__).resolve().parents[3]
        done = subprocess.run(
            [sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=120
        )
        self.assertEqual(done.returncode, 0, done.stderr[-1500:])


if __name__ == "__main__":
    unittest.main()
