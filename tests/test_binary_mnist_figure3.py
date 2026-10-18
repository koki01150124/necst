"""Binary MNIST Figure 3 の学習前チェック．"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "programs" / "ex003_binary_mnist_figure3"))
sys.path.insert(0, str(ROOT / ".ai" / "ai-dev-kit" / "src"))

from data import EXPECTED_ROWS, IMAGE_DIM, dataset_fingerprint, load_splits  # noqa: E402
from ldpc import apply_bsc, decode_received, encode_messages, prepare_rate_half_code  # noqa: E402
from machine_learning_utils import set_seed  # noqa: E402
from model import LEAKY_SLOPE, BinaryJSCC  # noqa: E402
from train import build_vimco_loss, iteration, loss_func  # noqa: E402


def test_eps01_jobs_are_six_models_at_one_noise() -> None:
    """ε = 0.1 の本学習が 6 モデルだけで，Phase 1 を上書きしないことを確認する．"""
    from train import build_jobs

    jobs = build_jobs("eps01")
    assert len(jobs) == 6
    assert {job["hyperparams"]["noise"] for job in jobs} == {0.1}
    assert {job["seed"] for job in jobs} == {0, 1, 2}
    assert {job["hyperparams"]["method"] for job in jobs} == {"NECST", "VAE_LDPC"}
    assert all(job["epochs"] == 200 for job in jobs)
    assert all("phase1" not in job["target_dir"] for job in jobs)
    phase1 = build_jobs("phase1")
    assert len(phase1) == 2
    assert all(job["epochs"] == 2 for job in phase1)
    assert all("phase1" in job["target_dir"] for job in phase1)
    assert len(build_jobs("full")) == 36
    rest = build_jobs("rest")
    assert len(rest) == 30
    assert {job["hyperparams"]["noise"] for job in rest} == {0.0, 0.2, 0.3, 0.4, 0.5}
    assert {job["seed"] for job in rest} == {0, 1, 2}
    assert {job["hyperparams"]["method"] for job in rest} == {"NECST", "VAE_LDPC"}
    assert all(job["epochs"] == 200 for job in rest)
    assert all("eps0.1" not in job["target_dir"] for job in rest)
    assert all("phase1" not in job["target_dir"] for job in rest)
    eps01_dirs = {job["target_dir"] for job in jobs}
    assert eps01_dirs.isdisjoint({job["target_dir"] for job in rest})


def test_rng_checkpoint_restores_the_next_draw() -> None:
    """チェックポイントに入れた乱数を戻すと，次のサンプルが一致する．"""
    import os
    import tempfile

    from data import load_dataloader
    from train import _capture_rng, _eta_seconds, _restore_rng

    set_seed(0)
    train_loader, _ = load_dataloader(seed=0, batch_size=100)
    next(iter(train_loader))
    torch.randn(2)
    np.random.random()
    state = _capture_rng(train_loader)
    expected_torch = torch.randn(4)
    expected_numpy = np.random.random()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ckpt.pth")
        torch.save({"rng": state}, path)
        loaded = torch.load(path, map_location="cpu", weights_only=False)
    set_seed(1)
    _restore_rng(loaded["rng"], train_loader)
    assert torch.equal(torch.randn(4), expected_torch)
    assert np.random.random() == expected_numpy
    remain = _eta_seconds({"sec_per_epoch": 4.0, "eval_sec": 10.0}, 1, 30, 1, 200, 0.0)
    assert remain == 30 * (200 * 4.0 + 10.0)


def test_static_binarized_mnist_shape_and_values() -> None:
    """公式分割の枚数と画素値が 0/1 であることを確認する．"""
    splits = load_splits()
    for name, expected in EXPECTED_ROWS.items():
        assert splits[name].shape == (expected, IMAGE_DIM)
        assert set(np.unique(splits[name]).tolist()) == {0.0, 1.0}
    fingerprint = dataset_fingerprint()
    assert len(fingerprint["train"]) == 64


def test_not_thresholded_torchvision_mnist() -> None:
    """先頭画像が，通常 MNIST の 0.5 閾値と一致しないことを確認する．"""
    from torchvision.datasets import MNIST

    splits = load_splits()
    mnist = MNIST(root=str(ROOT / "datasets" / "torchvision_mnist"), train=True, download=True)
    raw = mnist.data[:1000].numpy().astype(np.float32) / 255.0
    thresholded = (raw.reshape(1000, -1) >= 0.5).astype(np.float32)
    disagree = np.mean(np.abs(thresholded - splits["train"][:1000]))
    assert disagree > 0.01


def test_encoder_decoder_match_official_mlp() -> None:
    """隠れ層の幅，バイアス，活性化，Batch Normalization の有無を確認する．"""
    model = BinaryJSCC(n_bits=100, noise=0.1, objective="necst")
    assert model.encoder.fc_hidden.out_features == 500
    assert model.encoder.fc_hidden.bias is not None
    assert model.encoder.fc_out.out_features == 100
    assert model.encoder.fc_out.bias is None
    assert model.decoder.fc1.in_features == 100
    assert model.decoder.fc1.bias is None
    assert model.decoder.fc2.out_features == 500
    assert model.decoder.fc_out.out_features == 784
    assert model.decoder.fc_out.bias is None
    assert LEAKY_SLOPE == 0.2
    names = [name for name, _ in model.named_modules()]
    assert not any("bn" in name.lower() or "batch" in name.lower() for name in names)
    vae = BinaryJSCC(n_bits=50, noise=0.1, objective="vae")
    assert vae.encoder.fc_out.out_features == 50
    assert vae.decoder.fc1.in_features == 50


def test_bsc_flip_rate() -> None:
    """ε = 0 では反転せず，ε = 1 では全反転し，ε = 0.2 は指定率に近い．"""
    words = np.zeros((200, 100), dtype=np.uint8)
    assert np.all(apply_bsc(words, 0.0, seed=0) == 0)
    assert np.all(apply_bsc(words, 1.0, seed=0) == 1)
    flipped = apply_bsc(np.zeros((400, 100), dtype=np.uint8), 0.2, seed=1)
    rate = float(flipped.mean())
    assert abs(rate - 0.2) < 0.02


def test_vimco_weights_and_gradients() -> None:
    """VIMCO の重み和と，エンコーダ・デコーダへの有限勾配を確認する．"""
    signal = torch.tensor([[0.2, 1.0], [0.2, 1.0], [0.2, 1.0], [0.2, 1.0], [5.0, 1.0]])
    _, weights, _ = build_vimco_loss(signal)
    assert torch.allclose(weights.sum(dim=0), torch.ones(2), atol=1e-5)
    assert weights[4, 0] > 0.9

    set_seed(0)
    model = BinaryJSCC(n_bits=100, noise=0.1, vimco_samples=5, objective="necst")
    images = torch.randint(0, 2, (8, 784), dtype=torch.float32)
    out = model(images)
    out["model"] = model
    losses = loss_func(out, images)
    assert torch.isfinite(losses["theta_loss"])
    assert torch.isfinite(losses["phi_loss"])
    decoder_grads = torch.autograd.grad(losses["theta_loss"], list(model.decoder.parameters()), retain_graph=True)
    encoder_grads = torch.autograd.grad(losses["phi_loss"], list(model.encoder.parameters()))
    assert any(torch.isfinite(grad).all() and grad.abs().sum() > 0 for grad in decoder_grads)
    assert any(torch.isfinite(grad).all() and grad.abs().sum() > 0 for grad in encoder_grads)
    assert out["z"].shape == (5, 8, 100)
    assert out["recon"].shape == (5, 8, 784)


def test_vae_objective_has_uniform_kl() -> None:
    """VAE のエンコーダ損失が一様事前分布の KL を含むことを確認する．"""
    set_seed(0)
    model = BinaryJSCC(n_bits=50, noise=0.1, vimco_samples=5, reg_param=0.0, objective="vae")
    images = torch.randint(0, 2, (4, 784), dtype=torch.float32)
    out = model(images)
    out["model"] = model
    with_kl = loss_func(out, images)["phi_loss"]
    model.objective = "necst"
    without_kl = loss_func(out, images)["phi_loss"]
    assert torch.isfinite(with_kl)
    assert float((with_kl - without_kl).detach()) > 0.0


def test_ldpc_roundtrip_and_length() -> None:
    """無雑音では 50 ビットが戻り，送信長は 100 である．"""
    code = prepare_rate_half_code(n_transmitted=100, n_source=50)
    messages = np.random.default_rng(0).integers(0, 2, size=(4, 50), dtype=np.uint8)
    work = ROOT / "outputs" / "ex003_binary_mnist_figure3" / "ldpc_unit"
    encoded = encode_messages(messages, code, work)
    assert encoded.shape == (4, 100)
    received = apply_bsc(encoded, 0.0, seed=0)
    recovered, stats = decode_received(received, code, eps=0.0, work_dir=work)
    assert recovered.shape == (4, 50)
    assert np.array_equal(recovered, messages)
    assert stats["n_invalid"] == 0.0

    noisy = apply_bsc(encoded, 0.1, seed=2)
    recovered_noisy, stats_noisy = decode_received(noisy, code, eps=0.1, work_dir=work / "noisy")
    assert recovered_noisy.shape == (4, 50)
    assert stats_noisy["n_blocks"] == 4.0
    assert 0.0 <= stats_noisy["n_invalid"] <= 4.0


def test_iteration_updates_adam() -> None:
    """1 バッチの Adam 更新で損失が有限のまま重みが変わる．"""
    set_seed(0)
    model = BinaryJSCC(n_bits=100, noise=0.1, objective="necst")
    before = model.decoder.fc_out.weight.detach().clone()
    optimizer = {
        "theta": torch.optim.Adam(model.decoder.parameters(), lr=0.001),
        "phi": torch.optim.Adam(model.encoder.parameters(), lr=0.001),
    }
    images = torch.randint(0, 2, (16, 784), dtype=torch.float32)
    metrics = iteration(model, images, images, optimizer=optimizer)
    assert np.isfinite(metrics["loss"])
    assert np.isfinite(metrics["hamming_rate"])
    assert not torch.equal(before, model.decoder.fc_out.weight.detach())
