"""ex001 RGB NECST（Figure 2）の単体テスト．"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "programs" / "ex001_rgb_webp_necst"))

from model import NECST  # noqa: E402
from train import build_vimco_loss, loss_func, metrics_func  # noqa: E402
from webp_baseline import binary_entropy, bsc_capacity, l2_sum_uint8  # noqa: E402


def test_cifar_forward_shapes() -> None:
    """CIFARエンコーダ／デコーダの形状を確認する．"""
    model = NECST(dataset="cifar10", n_bits=500, noise=0.1, vimco_samples=5)
    x = torch.rand(4, 3, 32, 32)
    out = model(x)
    assert out["recon"].shape == (5, 4, 3, 32, 32)
    assert out["z"].shape == (5, 4, 500)
    assert out["log_q"].shape == (5, 4)


def test_svhn_and_celeba_shapes() -> None:
    """SVHN / CelebA の入出力形状を確認する．"""
    svhn = NECST(dataset="svhn", n_bits=500, noise=0.0, vimco_samples=3)
    x32 = torch.rand(2, 3, 32, 32)
    out = svhn(x32)
    assert out["recon"].shape == (3, 2, 3, 32, 32)

    celeba = NECST(dataset="celeba", n_bits=1000, noise=0.2, vimco_samples=2)
    x64 = torch.rand(2, 3, 64, 64)
    out = celeba(x64)
    assert out["recon"].shape == (2, 2, 3, 64, 64)


def test_vimco_and_l2_loss() -> None:
    """VIMCO損失が有限値を返すことを確認する．"""
    model = NECST(dataset="cifar10", n_bits=64, noise=0.1, vimco_samples=5)
    x = torch.rand(8, 3, 32, 32)
    out = model(x)
    out["model"] = model
    losses = loss_func(out, x)
    assert torch.isfinite(losses["theta_loss"])
    assert torch.isfinite(losses["phi_loss"])
    metrics = metrics_func(out, x)
    assert metrics["mean_l2_sum"] >= 0.0

    nll = torch.rand(5, 8)
    local_l, w, L_hat = build_vimco_loss(nll)
    assert local_l.shape == (5, 8)
    assert torch.allclose(w.sum(dim=0), torch.ones(8), atol=1e-5)
    assert L_hat.shape == (8,)


def test_bsc_capacity_and_l2_uint8() -> None:
    """チャネル容量と uint8 L2 計算を確認する．"""
    assert abs(bsc_capacity(0.0) - 1.0) < 1e-9
    assert abs(bsc_capacity(0.5)) < 1e-9
    assert abs(binary_entropy(0.5) - 1.0) < 1e-9
    a = np.zeros((4, 4, 3), dtype=np.uint8)
    b = np.full((4, 4, 3), 255, dtype=np.uint8)
    assert abs(l2_sum_uint8(a, b) - 48.0) < 1e-5


def test_paper_figure2_and_mean_std_agg() -> None:
    """論文参照曲線と seed 間 mean±std 集計を確認する．"""
    import pandas as pd

    from paper_figure2 import PAPER_FIGURE2_ADDITIONAL_BITS, paper_curve
    from visualize_results import aggregate_webp_mean_std

    noises, bits = paper_curve("cifar10")
    assert noises == sorted(PAPER_FIGURE2_ADDITIONAL_BITS["cifar10"].keys())
    assert len(bits) == 5
    assert bits[-1] > bits[0]

    df = pd.DataFrame(
        [
            {"dataset": "cifar10", "noise": 0.1, "seed": 0, "additional_bits_vs_m": 100.0, "n_bits_m": 500},
            {"dataset": "cifar10", "noise": 0.1, "seed": 1, "additional_bits_vs_m": 200.0, "n_bits_m": 500},
            {"dataset": "cifar10", "noise": 0.1, "seed": 2, "additional_bits_vs_m": 300.0, "n_bits_m": 500},
        ]
    )
    agg = aggregate_webp_mean_std(df)
    assert abs(agg.loc[0, "additional_bits_vs_m_mean"] - 200.0) < 1e-9
    assert abs(agg.loc[0, "additional_bits_vs_m_std"] - np.std([100.0, 200.0, 300.0])) < 1e-9
    assert int(agg.loc[0, "additional_bits_vs_m_count"]) == 3
