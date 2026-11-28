import math
import unittest

import torch

from sda.losses import difference_alignment_loss, total_loss


class LossTests(unittest.TestCase):
    def test_aligned_and_reversed_changes(self):
        v0 = t0 = torch.zeros(2, 2, dtype=torch.float64)
        v1 = t1 = torch.eye(2, dtype=torch.float64)
        L_dir, L_margin = difference_alignment_loss(v0, v1, t0, t1)
        self.assertEqual(L_dir.item(), 0)
        self.assertEqual(L_margin.item(), 0)
        L_dir, L_margin = difference_alignment_loss(v0, v1, t0, -t1)
        self.assertAlmostEqual(L_dir.item(), 2)
        self.assertAlmostEqual(L_margin.item(), 1.2)

    def test_single_group_and_zero_changes(self):
        v = torch.zeros(1, 3, dtype=torch.float64, requires_grad=True)
        L_dir, L_margin = difference_alignment_loss(v, v, v, v)
        self.assertEqual(L_margin.dtype, torch.float64)
        self.assertEqual(L_margin.item(), 0)
        self.assertTrue(torch.isfinite(L_dir))
        L_dir.backward()
        self.assertTrue(torch.isfinite(v.grad).all())

    def test_sigmoid_normalization_and_sda_weights(self):
        v = torch.zeros(2, 3)
        L, metrics = total_loss(v, v, v, v, torch.tensor(1.), torch.tensor(0.))
        self.assertAlmostEqual(metrics['L_pair'], math.log(2), places=6)
        self.assertAlmostEqual(metrics['L_dir'], 1)
        self.assertAlmostEqual(metrics['L_margin'], .2, places=6)
        self.assertAlmostEqual(L.item(), math.log(2) + 1.1, places=6)

    def test_gradients(self):
        torch.manual_seed(2)
        embeddings = [torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
                      for _ in range(4)]
        alpha = torch.tensor(1.2, dtype=torch.float64, requires_grad=True)
        beta = torch.tensor(-.5, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(
            lambda *values: total_loss(*values)[0], (*embeddings, alpha, beta)))


if __name__ == '__main__':
    unittest.main()
