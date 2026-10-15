"""NECSTのVIMCO損失と前方計算の単体テスト．"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "programs" / "ex001_binary_mnist_necst"))

from model import NECST  # noqa: E402
from train import build_vimco_loss, loss_func, metrics_func  # noqa: E402


def test_build_vimco_shapes() -> None:
    """VIMCO出力の形状が (K,B) / (B,) になることを確認する．"""
    k, b = 5, 8
    nll = torch.randn(k, b).abs() + 0.1
    local_l, w, L_hat = build_vimco_loss(nll)
    assert local_l.shape == (k, b)
    assert w.shape == (k, b)
    assert L_hat.shape == (b,)
    assert torch.allclose(w.sum(dim=0), torch.ones(b), atol=1e-5)


def test_necst_forward_shapes() -> None:
    """NECST前方計算のテンソル形状を確認する．"""
    model = NECST(n_bits=16, noise=0.1, vimco_samples=5)
    x = torch.rand(4, 784)
    out = model(x)
    assert out["recon_logits"].shape == (5, 4, 784)
    assert out["z"].shape == (5, 4, 16)
    assert out["log_q"].shape == (5, 4)


def test_loss_and_metrics_finite() -> None:
    """損失と指標が有限値になることを確認する．"""
    model = NECST(n_bits=16, noise=0.2, vimco_samples=5)
    x = torch.randint(0, 2, (4, 784)).float()
    out = model(x)
    out["model"] = model
    losses = loss_func(out, x)
    metrics = metrics_func(out, x)
    assert torch.isfinite(losses["theta_loss"])
    assert torch.isfinite(losses["phi_loss"])
    assert metrics["mean_bce"] >= 0.0
