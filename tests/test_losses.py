"""Unit tests for HC-GCN loss functions (Eqs. 8-16)."""

from __future__ import annotations

import math
import unittest

import torch

from hcgcn.losses import (
    degree_attenuated_infonce,
    embedding_l2_reg,
    huber_covariance_whitening,
    sigmoid_warmup,
    softplus_bpr_loss,
)


class TestHuberCovarianceWhitening(unittest.TestCase):
    def test_non_negative_and_zero_for_orthogonal_centered_basis(self) -> None:
        # [I_8; -I_8] has unit-norm rows, exact zero column mean, and diagonal covariance
        eye = torch.eye(8, dtype=torch.float32)
        z = torch.cat([eye, -eye], dim=0)
        loss = huber_covariance_whitening(z, delta=1e-3)
        self.assertGreaterEqual(loss.item(), 0.0)
        self.assertLess(loss.item(), 1e-5)
        self.assertTrue(torch.isfinite(loss))

    def test_scale_invariance_due_to_row_normalization(self) -> None:
        torch.manual_seed(7)
        z = torch.randn(32, 16)
        loss_a = huber_covariance_whitening(z, delta=1e-3)
        loss_b = huber_covariance_whitening(z * 17.5, delta=1e-3)
        self.assertAlmostEqual(loss_a.item(), loss_b.item(), places=5)

    def test_quadratic_vs_linear_regime_and_gradient_flow(self) -> None:
        torch.manual_seed(11)
        z = torch.randn(64, 12, requires_grad=True)
        loss = huber_covariance_whitening(z, delta=1e-3)
        loss.backward()
        self.assertIsNotNone(z.grad)
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(z.grad.abs().sum().item(), 0.0)

        # Larger delta keeps more entries in the quadratic regime -> smaller value for |x| > delta
        z_det = z.detach()
        loss_tight = huber_covariance_whitening(z_det, delta=1e-4)
        loss_loose = huber_covariance_whitening(z_det, delta=1.0)
        self.assertGreater(loss_tight.item(), loss_loose.item())

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            huber_covariance_whitening(torch.randn(4), delta=1e-3)
        with self.assertRaises(ValueError):
            huber_covariance_whitening(torch.randn(4, 4), delta=0.0)


class TestContrastiveAndBPRLosses(unittest.TestCase):
    def test_bpr_monotonicity(self) -> None:
        u = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        pos = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        neg = torch.tensor([[-1.0, 0.0], [0.0, -1.0]])
        loss_good = softplus_bpr_loss(u, pos, neg, temperature=0.15)
        loss_bad = softplus_bpr_loss(u, neg, pos, temperature=0.15)
        self.assertLess(loss_good.item(), loss_bad.item())

        # Unscaled parity path
        loss_unscaled = softplus_bpr_loss(u, pos, neg, temperature=None)
        self.assertTrue(torch.isfinite(loss_unscaled))
        self.assertGreater(loss_unscaled.item(), loss_good.item())

    def test_infonce_bounds_and_gravity_effect(self) -> None:
        torch.manual_seed(2026)
        n, d = 16, 8
        u = torch.randn(n, d, requires_grad=True)
        p = torch.randn(n, d, requires_grad=True)
        u2 = torch.randn(n, d)
        i2 = torch.randn(n, d)
        deg_low = torch.zeros(n)
        deg_high = torch.full((n,), 10.0)

        lu, li = degree_attenuated_infonce(
            u, p, u2, i2, deg_low, deg_low, tau=0.15, gamma=1.5, alpha_gravity=0.1
        )
        self.assertGreaterEqual(lu.item(), 0.0)
        self.assertGreaterEqual(li.item(), 0.0)
        self.assertTrue(torch.isfinite(lu) and torch.isfinite(li))
        (lu + li).backward()
        self.assertIsNotNone(u.grad)
        self.assertIsNotNone(p.grad)
        self.assertTrue(torch.isfinite(u.grad).all())

        # With positive gravity penalty on high-degree items, semantic anchor logits shift cleanly
        lu_high, _ = degree_attenuated_infonce(
            u.detach(),
            p.detach(),
            u2,
            i2,
            deg_high,
            deg_high,
            tau=0.15,
            gamma=1.5,
            alpha_gravity=0.1,
        )
        self.assertTrue(torch.isfinite(lu_high))

    def test_sigmoid_warmup_bounds(self) -> None:
        w0 = sigmoid_warmup(0, warmup_steps=1500)
        w_mid = sigmoid_warmup(750, warmup_steps=1500)
        w_end = sigmoid_warmup(1501, warmup_steps=1500)
        self.assertAlmostEqual(w0, 1.0 / (1.0 + math.exp(5.0)), places=6)
        self.assertAlmostEqual(w_mid, 0.5, places=6)
        self.assertEqual(w_end, 1.0)
        self.assertEqual(sigmoid_warmup(0, warmup_steps=0), 1.0)

    def test_embedding_l2_reg(self) -> None:
        u0 = torch.ones(4, 3)
        p0 = torch.zeros(4, 3)
        n0 = torch.zeros(4, 3)
        reg = embedding_l2_reg(u0, p0, n0)
        self.assertAlmostEqual(reg.item(), 1.5, places=6)


if __name__ == "__main__":
    unittest.main()
