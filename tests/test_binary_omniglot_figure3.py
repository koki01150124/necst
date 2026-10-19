"""Binary Omniglot Figure 3（左）の再現実装（ex005）の学習前チェック．"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
EX005_DIR = str(ROOT / "programs" / "ex005_binary_omniglot_figure3")
EX003_DIR = str(ROOT / "programs" / "ex003_binary_mnist_figure3")
SHARED_NAMES = ("data", "model", "train", "ldpc")
sys.path.insert(0, str(ROOT / ".ai" / "ai-dev-kit" / "src"))

from machine_learning_utils import set_seed  # noqa: E402


def _import_isolated(directory: str) -> dict[str, object]:
    """同名モジュールを取り違えないよう，読み込みの間だけ `sys.modules` を差し替える．

    Args:
        directory (str): 実験ディレクトリ．

    Returns:
        dict[str, object]: data，model，train，ldpc のモジュール．
    """
    saved = {name: sys.modules.pop(name) for name in SHARED_NAMES if name in sys.modules}
    saved_path = list(sys.path)
    sys.path.insert(0, directory)
    try:
        import data  # noqa: F401
        import ldpc  # noqa: F401
        import model  # noqa: F401
        import train  # noqa: F401

        modules = {name: sys.modules[name] for name in SHARED_NAMES}
    finally:
        sys.path[:] = saved_path
        for name in SHARED_NAMES:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
    return modules


EX005 = _import_isolated(EX005_DIR)
EX003 = _import_isolated(EX003_DIR)
data5, model5, train5, ldpc5 = (EX005[name] for name in ("data", "model", "train", "ldpc"))


def test_official_split_counts_and_values() -> None:
    """公式の 23,845 / 500 / 8,070 分割で，画素が 0/1 であり，検証が学習の先頭 500 枚と同一である．"""
    splits = data5.load_splits()
    for name, expected in data5.EXPECTED_ROWS.items():
        assert splits[name].shape == (expected, 784)
        assert set(np.unique(splits[name]).tolist()) == {0.0, 1.0}
    assert np.array_equal(splits["valid"], splits["train"][:500])
    assert data5.sha256_file(data5.RAW_PATH) == data5.CHARDATA_SHA256


def test_matches_official_h5_conversion() -> None:
    """公式 `convert_omniglot_h5.py` の出力と画素単位で一致する．"""
    if not data5.OFFICIAL_H5_PATH.is_file():
        pytest.skip("公式スクリプトの hdf5 がありません")
    official = data5.load_official_h5()
    splits = data5.load_splits()
    for name in data5.SPLITS:
        assert np.array_equal(official[name], splits[name].astype(np.float64))


def test_binarization_is_threshold_half_and_display_is_transpose() -> None:
    """`np.round` は 0.5 を境界とする二値化であり，表示は列優先の reshape と一致する．"""
    raw = data5.load_raw()
    values = raw["testdata"][:, :50]
    assert not np.any(values == 0.5)
    assert np.array_equal(np.round(values), (values > 0.5).astype(values.dtype))
    vector = np.round(raw["testdata"][:, 0])
    assert np.array_equal(data5.to_display(vector), vector.reshape(28, 28, order="F"))


def test_preview_indices_cover_several_alphabets() -> None:
    """再構成比較の画像は固定規則で選ばれ，複数のアルファベットを含む．"""
    splits = data5.load_splits()
    indices = data5.preview_indices(10)
    assert indices[0] == 0 and indices[-1] == 8069
    assert len(np.unique(splits["test_alphabet"][indices])) >= 8


def test_encoder_decoder_match_official_mlp() -> None:
    """NECST は 784-500-200 / 200-500-500-784，VAE は 100 bit で，バイアスと活性化は公式と同じ．"""
    model = model5.BinaryJSCC(n_bits=200, noise=0.1, objective="necst")
    assert model.encoder.fc_hidden.in_features == 784
    assert model.encoder.fc_hidden.out_features == 500
    assert model.encoder.fc_hidden.bias is not None
    assert model.encoder.fc_out.out_features == 200
    assert model.encoder.fc_out.bias is None
    assert model.decoder.fc1.in_features == 200
    assert model.decoder.fc1.out_features == 500
    assert model.decoder.fc2.out_features == 500
    assert model.decoder.fc_out.out_features == 784
    assert all(layer.bias is None for layer in (model.decoder.fc1, model.decoder.fc2, model.decoder.fc_out))
    assert model5.LEAKY_SLOPE == 0.2
    vae = model5.BinaryJSCC(n_bits=100, noise=0.1, objective="vae")
    assert vae.encoder.fc_out.out_features == 100
    assert vae.decoder.fc1.in_features == 100
    assert model5.BinaryJSCC.__module__ == "ex003_model"


def test_noisy_bit_probs_and_l2_penalty() -> None:
    """BSC 周辺化の確率 σ - 2σε + ε と，エンコーダ kernel だけの L2 = 0.001 × 1/2 × ΣW²．"""
    model = model5.BinaryJSCC(n_bits=200, noise=0.2, objective="necst")
    logits = torch.tensor([[0.0, 2.0, -3.0]])
    sig = torch.sigmoid(logits)
    assert torch.allclose(model.noisy_bit_probs(logits), sig - 2 * sig * 0.2 + 0.2)
    expected = 0.001 * 0.5 * (model.encoder.fc_hidden.weight.pow(2).sum() + model.encoder.fc_out.weight.pow(2).sum())
    assert torch.allclose(model.encoder_l2_penalty(), expected)


def test_loss_and_metrics_equal_ex003() -> None:
    """VIMCO の損失，評価指標，1 回の Adam 更新が ex003 の実装と一致する．"""
    train3 = EX003["train"]
    for objective, bits in (("necst", 200), ("vae", 100)):
        set_seed(0)
        model = model5.BinaryJSCC(n_bits=bits, noise=0.1, objective=objective)
        images = torch.randint(0, 2, (16, 784), dtype=torch.float32)
        set_seed(1)
        out = model(images)
        out["model"] = model
        loss5 = train5.loss_func(out, images)
        loss3 = train3.loss_func(out, images)
        for key in loss5:
            assert torch.equal(loss5[key], loss3[key])
        assert train5.metrics_func(out, images) == train3.metrics_func(out, images)

        params = {}
        for name, mod in (("ex005", train5), ("ex003", train3)):
            set_seed(0)
            net = model5.BinaryJSCC(n_bits=bits, noise=0.1, objective=objective)
            opt = {
                "theta": torch.optim.Adam(net.decoder.parameters(), lr=0.001),
                "phi": torch.optim.Adam(net.encoder.parameters(), lr=0.001),
            }
            set_seed(2)
            metrics = mod.iteration(net, images, images, optimizer=opt)
            assert np.isfinite(metrics["loss"])
            params[name] = [p.detach().clone() for p in net.parameters()]
        assert all(torch.equal(a, b) for a, b in zip(params["ex005"], params["ex003"]))


def test_vimco_weights_and_gradients() -> None:
    """VIMCO の重み和が 1 で，エンコーダとデコーダに有限の勾配が流れる．"""
    signal = torch.tensor([[0.2, 1.0], [0.2, 1.0], [0.2, 1.0], [0.2, 1.0], [5.0, 1.0]])
    _, weights, _ = train5.build_vimco_loss(signal)
    assert torch.allclose(weights.sum(dim=0), torch.ones(2), atol=1e-5)
    set_seed(0)
    model = model5.BinaryJSCC(n_bits=200, noise=0.1, vimco_samples=5, objective="necst")
    images = torch.randint(0, 2, (8, 784), dtype=torch.float32)
    out = model(images)
    out["model"] = model
    losses = train5.loss_func(out, images)
    dec = torch.autograd.grad(losses["theta_loss"], list(model.decoder.parameters()), retain_graph=True)
    enc = torch.autograd.grad(losses["phi_loss"], list(model.encoder.parameters()))
    assert all(torch.isfinite(g).all() for g in dec + enc)
    assert any(g.abs().sum() > 0 for g in enc)
    assert out["z"].shape == (5, 8, 200)
    assert out["recon"].shape == (5, 8, 784)


def test_bsc_flip_rate() -> None:
    """ε = 0 では反転せず，ε = 0.3 は指定率に近い．"""
    words = np.zeros((500, 200), dtype=np.uint8)
    assert np.all(ldpc5.apply_bsc(words, 0.0, seed=0) == 0)
    rate = float(ldpc5.apply_bsc(words, 0.3, seed=1).mean())
    assert abs(rate - 0.3) < 0.01


def test_ldpc_code_is_ex004_200_bit_code() -> None:
    """ex004 の 200 bit 符号（100 × 200，階数 100，列重み 3，4-cycle なし）を改変せずに使う．"""
    code = ldpc5.prepare_code()
    assert code["n_transmitted"] == 200 and code["n_source"] == 100
    parity = ldpc5.load_parity_check(Path(code["pchk"]))
    assert parity.shape == (100, 200)
    assert ldpc5.gf2_rank(parity) == 100
    assert set(parity.sum(axis=0).tolist()) == {3}
    assert ldpc5.count_4_cycles(parity) == 0
    assert ldpc5.code_fingerprint() == ldpc5.CODE_SHA256


def test_ldpc_roundtrip_keeps_failed_blocks(tmp_path: Path) -> None:
    """ε = 0 では情報が完全に戻り，ε > 0 では検査未成立のブロックも捨てずに全ブロックを返す．"""
    source = np.random.default_rng(0).integers(0, 2, size=(50, 100), dtype=np.uint8)
    recovered, info = train5._ldpc_roundtrip(source, 0.0, 0, tmp_path / "clean")
    assert np.array_equal(recovered, source)
    assert info["valid"].all() and info["flip_rate"] == 0.0
    recovered, info = train5._ldpc_roundtrip(source, 0.15, 3, tmp_path / "noisy")
    assert recovered.shape == source.shape
    assert info["valid"].shape == (50,)
    assert (info["iterations"] <= 50).all()
    assert not info["valid"].all()
    low, info_low = train5._ldpc_roundtrip(source, 0.02, 3, tmp_path / "low")
    assert info_low["valid"].mean() > 0.9
    assert np.mean(low != source) < 0.01


def test_jobs_cover_36_models_and_phase_dirs_are_separate() -> None:
    """全 36 モデルの番号，Phase 2 の 2 モデル，Phase 1 の保存先の分離を確認する．"""
    full = train5.build_jobs("full")
    assert len(full) == 36
    assert [job["model_no"] for job in full] == list(range(1, 37))
    assert all(job["epochs"] == 500 for job in full)
    assert len({job["target_dir"] for job in full}) == 36
    phase2 = train5.build_jobs("phase2")
    assert len(phase2) == 2
    assert {job["hyperparams"]["method"] for job in phase2} == {"NECST", "VAE_LDPC"}
    assert all(job["hyperparams"]["noise"] == 0.1 and job["seed"] == 0 for job in phase2)
    assert {job["target_dir"] for job in phase2} <= {job["target_dir"] for job in full}
    smoke = train5.build_jobs("smoke")
    assert all("phase1_smoke" in job["target_dir"] and job["epochs"] == 3 for job in smoke)
    assert {job["target_dir"] for job in smoke}.isdisjoint({job["target_dir"] for job in full})


def test_rng_checkpoint_restores_the_next_draw(tmp_path: Path) -> None:
    """チェックポイントに入れた乱数を戻すと，次のサンプルとシャッフルが一致する．"""
    set_seed(0)
    train_loader, _ = data5.load_dataloader(seed=0, batch_size=100)
    next(iter(train_loader))
    state = train5._capture_rng(train_loader)
    expected_batch = next(iter(train_loader))[0]
    expected_torch = torch.randn(4)
    path = tmp_path / "ckpt.pth"
    torch.save({"rng": state}, path)
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    set_seed(1)
    train5._restore_rng(loaded["rng"], train_loader)
    assert torch.equal(next(iter(train_loader))[0], expected_batch)
    assert torch.equal(torch.randn(4), expected_torch)
