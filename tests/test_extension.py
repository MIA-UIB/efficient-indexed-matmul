import unittest

import torch
from torch.testing._internal.common_utils import TestCase
from torch.testing._internal.optests import opcheck

import efficient_indexed_matmul


class TestIndexedMatmul(TestCase):
    def _make_I(self, b, m, o, n, device):
        return torch.randint(0, max(n, 1), (b, m, o), device=device, dtype=torch.int64)

    def sample_inputs_indexed_matmul1(self, device, *, requires_grad=False):
        def make(*size):
            return torch.randn(size, device=device, requires_grad=requires_grad)

        return [
            [make(2, 3, 4), make(2, 5, 4), self._make_I(2, 5, 6, 3, device)],
            [make(4, 8, 16), make(4, 10, 16), self._make_I(4, 10, 12, 8, device)],
        ]

    def sample_inputs_indexed_matmul2(self, device, *, requires_grad=False):
        def make(*size):
            return torch.randn(size, device=device, requires_grad=requires_grad)

        return [
            [
                make(2, 3, 4),
                make(2, 5, 6, 2),
                self._make_I(2, 5, 6, 3, device),
            ],
            [
                make(4, 8, 16),
                make(4, 10, 12, 3),
                self._make_I(4, 10, 12, 8, device),
            ],
        ]

    def _opcheck_indexed_matmul1(self, device):
        samples = self.sample_inputs_indexed_matmul1(device, requires_grad=True)
        for args in samples:
            opcheck(
                torch.ops.efficient_indexed_matmul.indexed_matmul1.default,
                args,
            )

    def test_opcheck_indexed_matmul1_cpu(self):
        self._opcheck_indexed_matmul1("cpu")

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    def test_opcheck_indexed_matmul1_cuda(self):
        self._opcheck_indexed_matmul1("cuda")

    def test_indexed_matmul1_forward_correctness(self):
        b, n, e, m, o = 2, 3, 4, 5, 6
        x = torch.randn(b, n, e)
        y = torch.randn(b, m, e)
        I = torch.randint(0, n, (b, m, o))

        expected = torch.zeros(b, m, o)
        for batch in range(b):
            for row in range(m):
                for col in range(o):
                    idx = I[batch, row, col]
                    s = 0.0
                    for i in range(e):
                        s += y[batch, row, i] * x[batch, idx, i]
                    expected[batch, row, col] = s

        actual = efficient_indexed_matmul.ops.indexed_matmul1(x, y, I)
        self.assertEqual(expected, actual)

    def test_gradcheck_indexed_matmul1(self):
        b, n, e, m, o = 2, 3, 4, 5, 6
        x = torch.randn(b, n, e, requires_grad=True, dtype=torch.float64)
        y = torch.randn(b, m, e, requires_grad=True, dtype=torch.float64)
        I = torch.randint(0, n, (b, m, o), dtype=torch.int64)
        self.assertTrue(
            torch.autograd.gradcheck(
                efficient_indexed_matmul.ops.indexed_matmul1,
                (x, y, I),
            )
        )

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    def test_gradcheck_indexed_matmul1_cuda(self):
        b, n, e, m, o = 2, 3, 4, 5, 6
        x = torch.randn(b, n, e, requires_grad=True, dtype=torch.float64, device="cuda")
        y = torch.randn(b, m, e, requires_grad=True, dtype=torch.float64, device="cuda")
        I = torch.randint(0, n, (b, m, o), dtype=torch.int64, device="cuda")
        self.assertTrue(
            torch.autograd.gradcheck(
                efficient_indexed_matmul.ops.indexed_matmul1,
                (x, y, I),
            )
        )

    def test_gradcheck_indexed_matmul2(self):
        b, n, e, m, o, k = 2, 3, 4, 5, 6, 2
        x = torch.randn(b, n, e, requires_grad=True, dtype=torch.float64)
        y = torch.randn(b, m, o, k, requires_grad=True, dtype=torch.float64)
        I = torch.randint(0, n, (b, m, o), dtype=torch.int64)
        self.assertTrue(
            torch.autograd.gradcheck(
                efficient_indexed_matmul.ops.indexed_matmul2,
                (x, y, I),
                nondet_tol=1e-5,
            )
        )

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    def test_gradcheck_indexed_matmul2_cuda(self):
        b, n, e, m, o, k = 2, 3, 4, 5, 6, 2
        x = torch.randn(b, n, e, requires_grad=True, dtype=torch.float64, device="cuda")
        y = torch.randn(b, m, o, k, requires_grad=True, dtype=torch.float64, device="cuda")
        I = torch.randint(0, n, (b, m, o), dtype=torch.int64, device="cuda")
        self.assertTrue(
            torch.autograd.gradcheck(
                efficient_indexed_matmul.ops.indexed_matmul2,
                (x, y, I),
                nondet_tol=1e-5,
            )
        )


if __name__ == "__main__":
    unittest.main()
