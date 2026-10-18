"""Experiment B+C の凍結正規化とカーネル L2 を同時に使う単体テスト．"""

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

B_BEST = (
    ROOT
    / "outputs"
    / "ex001_rgb_webp_necst"
    / "compare_eps0_seed0"
    / "bn_frozen"
    / "best_model.pth"
)
C_BEST = (
    ROOT
    / "outputs"
    / "ex001_rgb_webp_necst"
    / "compare_eps0_seed0"
    / "l2_kernel_half"
    / "best_model.pth"
)
KERNEL_NAMES = ["conv1.weight", "conv2.weight", "conv3.weight", "fc.weight"]


def _fresh() -> NECST:
    """B+C の設定で小さいモデルを作る．

    Returns:
        NECST: 凍結正規化かつ kernel_half のモデル．
    """
    return NECST(
        dataset="cifar10",
        n_bits=32,
        noise=0.0,
        vimco_samples=5,
        reg_param=0.001,
        bn_mode="frozen",
        l2_mode="kernel_half",
    )


def test_modes_are_combined() -> None:
    """凍結正規化とカーネル L2 が同じモデルに設定される．"""
    model = _fresh()
    assert model.bn_mode == "frozen"
    assert model.l2_mode == "kernel_half"
    assert isinstance(model.encoder.bn1, FrozenBatchNorm2d)
    assert isinstance(model.decoder.bn_out, FrozenBatchNorm2d)
    assert not isinstance(model.encoder.bn1, nn.BatchNorm2d)
    assert model.l2_parameter_names() == KERNEL_NAMES
    print("regularized:", model.l2_parameter_names())


def test_running_stats_stay_fixed() -> None:
    """学習モードの順伝播でも移動平均は 0，移動分散は 1 のままである．"""
    model = _fresh()
    model.train()
    x = torch.rand(4, 3, 32, 32)
    y_train = model(x, n_samples=1, deterministic=True)["recon"]
    model.eval()
    y_eval = model(x, n_samples=1, deterministic=True)["recon"]
    assert torch.equal(y_train, y_eval)
    for module in model.modules():
        if isinstance(module, FrozenBatchNorm2d):
            assert torch.equal(module.running_mean, torch.zeros_like(module.running_mean))
            assert torch.equal(module.running_var, torch.ones_like(module.running_var))
            assert module.eps == 1e-3


def test_l2_formula_ignores_bias_bn_and_decoder() -> None:
    """0.001 * 1/2 * ||W||^2 がエンコーダのカーネルだけに掛かる．"""
    model = _fresh()
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.encoder.conv1.weight.fill_(1.0)
        model.encoder.conv1.bias.fill_(10.0)
        model.encoder.bn1.weight.fill_(10.0)
        model.encoder.bn1.bias.fill_(10.0)
        model.decoder.conv_out.weight.fill_(10.0)
    expected = 0.001 * 0.5 * float(model.encoder.conv1.weight.numel())
    assert torch.allclose(model.encoder_l2_penalty(), torch.tensor(expected))


def test_penalty_is_added_only_to_encoder_loss() -> None:
    """正則化項は phi_loss にだけ加算される．"""
    torch.manual_seed(0)
    model = NECST(
        dataset="cifar10",
        n_bits=16,
        noise=0.0,
        vimco_samples=5,
        reg_param=0.001,
        bn_mode="frozen",
        l2_mode="kernel_half",
    )
    x = torch.rand(2, 3, 32, 32)
    out = model(x, n_samples=5)
    out["model"] = model
    with_reg = loss_func(out, x)
    bare = {k: v for k, v in out.items() if k != "model"}
    without = loss_func(bare, x)
    penalty = model.encoder_l2_penalty()
    assert float(penalty) > 0.0
    assert torch.allclose(with_reg["theta_loss"], without["theta_loss"])
    assert torch.allclose(with_reg["phi_loss"], without["phi_loss"] + penalty)


def test_init_matches_baseline_kernels() -> None:
    """同じ seed では畳み込みと全結合の初期値が Baseline と一致する．"""
    set_seed(0)
    baseline = NECST(
        dataset="cifar10", n_bits=32, noise=0.0, bn_mode="batch", l2_mode="all"
    )
    set_seed(0)
    experiment = _fresh()
    for name in ("conv1", "conv2", "conv3", "fc"):
        left = getattr(baseline.encoder, name)
        right = getattr(experiment.encoder, name)
        assert torch.equal(left.weight, right.weight)
        if left.bias is not None:
            assert torch.equal(left.bias, right.bias)
    for name in ("fc", "conv1", "conv2", "conv3", "conv_out"):
        assert torch.equal(
            getattr(baseline.decoder, name).weight,
            getattr(experiment.decoder, name).weight,
        )


def test_init_is_not_loaded_from_b_or_c() -> None:
    """新規初期化は Experiment B と C の学習済み重みと異なる．"""
    set_seed(0)
    model = NECST(
        dataset="cifar10",
        n_bits=500,
        noise=0.0,
        vimco_samples=5,
        reg_param=0.001,
        bn_mode="frozen",
        l2_mode="kernel_half",
    )
    fresh = model.encoder.conv1.weight.detach().cpu()
    for path in (B_BEST, C_BEST):
        state = torch.load(path, map_location="cpu", weights_only=True)
        assert not torch.equal(fresh, state["encoder.conv1.weight"])
