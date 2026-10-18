"""Experiment B の凍結 Batch Normalization の単体テスト．"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "programs" / "ex001_rgb_webp_necst"))
sys.path.insert(0, str(ROOT / ".ai" / "ai-dev-kit" / "src"))

from machine_learning_utils import set_seed  # noqa: E402
from model import CifarDecoder, CifarEncoder, FrozenBatchNorm2d, NECST  # noqa: E402


def _tf_frozen_bn(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """TensorFlow の training=False，mean=0，var=1 の式を計算する．

    Args:
        x (torch.Tensor): 形状 (N, C, H, W)．
        gamma (torch.Tensor): 形状 (C,)．
        beta (torch.Tensor): 形状 (C,)．
        eps (float): epsilon．

    Returns:
        torch.Tensor: 形状 (N, C, H, W)．
    """
    scale = gamma.view(1, -1, 1, 1) / torch.sqrt(torch.tensor(1.0 + eps))
    return scale * x + beta.view(1, -1, 1, 1)


def test_forward_matches_tensorflow_formula() -> None:
    """順伝播が固定平均0・分散1・epsilon 1e-3 の式と一致する．"""
    layer = FrozenBatchNorm2d(4, eps=1e-3)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([0.5, -1.0, 2.0, 0.25]))
        layer.bias.copy_(torch.tensor([0.1, -0.2, 0.3, -0.4]))
    x = torch.randn(8, 4, 5, 6)
    y = layer(x)
    expected = _tf_frozen_bn(x, layer.weight, layer.bias, eps=1e-3)
    assert torch.allclose(y, expected, atol=1e-6)


def test_gamma_beta_receive_gradients() -> None:
    """gamma と beta に勾配が届き，移動統計は更新されない．"""
    layer = FrozenBatchNorm2d(3, eps=1e-3)
    x = torch.randn(4, 3, 8, 8)
    y = layer(x)
    y.pow(2).mean().backward()
    assert layer.weight.grad is not None
    assert layer.bias.grad is not None
    assert torch.count_nonzero(layer.weight.grad) > 0
    assert torch.count_nonzero(layer.bias.grad) > 0
    opt = torch.optim.SGD(layer.parameters(), lr=0.1)
    opt.step()
    assert torch.equal(layer.running_mean, torch.zeros(3))
    assert torch.equal(layer.running_var, torch.ones(3))


def test_train_and_eval_are_identical() -> None:
    """model.train と model.eval で正規化結果が変わらない．"""
    layer = FrozenBatchNorm2d(2, eps=1e-3)
    x = torch.randn(6, 2, 4, 4)
    layer.train()
    y_train = layer(x)
    mean_before = layer.running_mean.clone()
    var_before = layer.running_var.clone()
    layer.eval()
    y_eval = layer(x)
    assert torch.equal(y_train, y_eval)
    assert torch.equal(layer.running_mean, mean_before)
    assert torch.equal(layer.running_var, var_before)


def test_cifar_non_bn_weights_match_baseline() -> None:
    """畳み込みと全結合の初期値が Baseline と一致する．"""
    set_seed(0)
    baseline = NECST(dataset="cifar10", n_bits=32, noise=0.0, vimco_samples=5, bn_mode="batch")
    set_seed(0)
    frozen = NECST(dataset="cifar10", n_bits=32, noise=0.0, vimco_samples=5, bn_mode="frozen")
    assert isinstance(baseline.encoder.bn1, nn.BatchNorm2d)
    assert isinstance(frozen.encoder.bn1, FrozenBatchNorm2d)
    assert isinstance(frozen.decoder.bn_out, FrozenBatchNorm2d)
    for name in ("conv1", "conv2", "conv3", "fc"):
        b = getattr(baseline.encoder, name)
        f = getattr(frozen.encoder, name)
        assert torch.equal(b.weight, f.weight)
        if b.bias is not None:
            assert torch.equal(b.bias, f.bias)
    for name in ("fc", "conv1", "conv2", "conv3", "conv_out"):
        b = getattr(baseline.decoder, name)
        f = getattr(frozen.decoder, name)
        assert torch.equal(b.weight, f.weight)


def test_encoder_decoder_ignore_train_flag() -> None:
    """Encoder と Decoder の凍結正規化は学習モードに依存しない．"""
    torch.manual_seed(1)
    enc = CifarEncoder(n_bits=16, bn_mode="frozen")
    dec = CifarDecoder(n_bits=16, bn_mode="frozen")
    x = torch.randn(2, 3, 32, 32)
    z = torch.randn(2, 16)
    enc.train()
    dec.train()
    logits_train = enc(x)
    recon_train = dec(z)
    enc.eval()
    dec.eval()
    assert torch.equal(logits_train, enc(x))
    assert torch.equal(recon_train, dec(z))
    assert torch.equal(enc.bn1.running_mean, torch.zeros_like(enc.bn1.running_mean))
    assert torch.equal(dec.bn_out.running_var, torch.ones_like(dec.bn_out.running_var))
