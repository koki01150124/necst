"""Experiment C のカーネル L2 正則化の単体テスト．"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "programs" / "ex001_rgb_webp_necst"))
sys.path.insert(0, str(ROOT / ".ai" / "ai-dev-kit" / "src"))

from machine_learning_utils import set_seed  # noqa: E402
from model import FrozenBatchNorm2d, NECST  # noqa: E402
from train import loss_func  # noqa: E402


KERNEL_NAMES = ["conv1.weight", "conv2.weight", "conv3.weight", "fc.weight"]
EXCLUDED = [
    "conv1.bias",
    "bn1.weight",
    "bn1.bias",
    "conv2.bias",
    "bn2.weight",
    "bn2.bias",
    "conv3.bias",
    "bn3.weight",
    "bn3.bias",
]


def test_regularized_names() -> None:
    """正則化対象が畳み込みと全結合の weight だけである．"""
    model = NECST(
        dataset="cifar10", n_bits=32, noise=0.0, reg_param=0.001, l2_mode="kernel_half"
    )
    names = model.l2_parameter_names()
    print("regularized:", names)
    print("excluded:", [n for n, _ in model.encoder.named_parameters() if n not in names])
    assert names == KERNEL_NAMES
    for name in EXCLUDED:
        assert name not in names
    # 相対名は Decoder にも存在する．ペナルティは encoder.named_parameters だけを見る．
    assert all(name in dict(model.encoder.named_parameters()) for name in names)


def test_formula_on_artificial_weights() -> None:
    """0.001 * 1/2 * ||W||^2 がカーネルだけに掛かる．"""
    model = NECST(
        dataset="cifar10", n_bits=8, noise=0.0, reg_param=0.001, l2_mode="kernel_half"
    )
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.encoder.conv1.weight.fill_(1.0)
        model.encoder.conv1.bias.fill_(10.0)
        model.encoder.bn1.weight.fill_(10.0)
        model.encoder.bn1.bias.fill_(10.0)
        model.decoder.conv_out.weight.fill_(10.0)
    n_kernel = model.encoder.conv1.weight.numel()
    expected = 0.001 * 0.5 * float(n_kernel)
    assert torch.allclose(model.encoder_l2_penalty(), torch.tensor(expected))


def test_init_matches_baseline() -> None:
    """同じ seed の初期重みは Baseline と一致し，正規化は凍結ではない．"""
    set_seed(0)
    baseline = NECST(dataset="cifar10", n_bits=32, noise=0.0, bn_mode="batch", l2_mode="all")
    set_seed(0)
    experiment = NECST(
        dataset="cifar10", n_bits=32, noise=0.0, bn_mode="batch", l2_mode="kernel_half"
    )
    assert isinstance(experiment.encoder.bn1, nn.BatchNorm2d)
    assert not isinstance(experiment.encoder.bn1, FrozenBatchNorm2d)
    for (nb, pb), (ne, pe) in zip(baseline.named_parameters(), experiment.named_parameters()):
        assert nb == ne
        assert torch.equal(pb, pe)


def test_penalty_is_added_only_to_encoder_loss() -> None:
    """正則化項は phi_loss にだけ加算される．"""
    torch.manual_seed(0)
    model = NECST(
        dataset="cifar10", n_bits=16, noise=0.0, vimco_samples=5, reg_param=0.001, l2_mode="kernel_half"
    )
    x = torch.rand(2, 3, 32, 32)
    out = model(x, n_samples=5)
    out["model"] = model
    with_reg = loss_func(out, x)
    bare = {k: v for k, v in out.items() if k != "model"}
    without = loss_func(bare, x)
    penalty = model.encoder_l2_penalty()
    assert penalty.ndim == 0
    assert float(penalty) > 0.0
    assert torch.allclose(with_reg["theta_loss"], without["theta_loss"])
    assert torch.allclose(with_reg["phi_loss"], without["phi_loss"] + penalty)
