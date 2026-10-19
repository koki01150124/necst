"""Random bits Figure 3（左）の再現実装（ex006）の学習前チェック．"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
EX006_DIR = str(ROOT / "programs" / "ex006_random_bits_figure3")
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


EX006 = _import_isolated(EX006_DIR)
EX003 = _import_isolated(EX003_DIR)
data6, model6, train6, ldpc6 = (EX006[name] for name in ("data", "model", "train", "ldpc"))


# ---------------------------------------------------------------------------
# データ
# ---------------------------------------------------------------------------


def test_split_counts_values_and_official_sequence() -> None:
    """5,000 / 1,000 / 1,000 で 100 bit，値は 0/1，公式と同じ `np.random.seed(1234)` 系列である．"""
    splits = data6.load_splits()
    for name, rows in data6.EXPECTED_ROWS.items():
        assert splits[name].shape == (rows, 100)
        assert splits[name].dtype == np.float32
        assert set(np.unique(splits[name]).tolist()) == {0.0, 1.0}
    state = np.random.get_state()
    np.random.seed(1234)
    train = np.reshape(np.random.randint(0, 2, 5000 * 100), (5000, -1))
    valid = np.reshape(np.random.randint(0, 2, 1000 * 100), (1000, -1))
    test = np.reshape(np.random.randint(0, 2, 1000 * 100), (1000, -1))
    np.random.set_state(state)
    assert np.array_equal(splits["train"], train)
    assert np.array_equal(splits["valid"], valid)
    assert np.array_equal(splits["test"], test)


def test_official_files_match_regeneration() -> None:
    """公式スクリプトの出力 .npy と，本実装の .npy がバイト単位で一致する．"""
    for name in data6.SPLITS:
        official = data6.OFFICIAL_DIR / f"random_bits_{name}.npy"
        ours = data6.DATA_DIR / f"random_bits_{name}.npy"
        assert data6.sha256_file(official) == data6.sha256_file(ours)


def test_training_seed_does_not_change_data() -> None:
    """学習 seed を変えてもローダーの中身は同じで，順序だけが変わる．"""
    contents = []
    for seed in (0, 1, 2):
        train_loader, valid_loader = data6.load_dataloader(seed=seed, batch_size=100)
        rows = torch.cat([inputs for inputs, _ in train_loader]).numpy()
        contents.append(rows[np.lexsort(rows.T[::-1])])
        first, target = next(iter(train_loader))
        assert first.shape == (100, 100)
        assert torch.equal(first, target)
        assert len(valid_loader.dataset) == 1000
    assert np.array_equal(contents[0], contents[1]) and np.array_equal(contents[0], contents[2])


# ---------------------------------------------------------------------------
# モデルと目的関数
# ---------------------------------------------------------------------------


def test_encoder_decoder_shapes_match_paper_and_official() -> None:
    """NECST は 100-500-50 / 50-500-500-100，VAE は 100-500-25 / 25-500-500-100 で，バイアスは公式と同じ．"""
    model = model6.RandomBitsJSCC(n_bits=50, noise=0.1, objective="necst")
    assert (model.encoder.fc_hidden.in_features, model.encoder.fc_hidden.out_features) == (100, 500)
    assert model.encoder.fc_hidden.bias is not None
    assert (model.encoder.fc_out.in_features, model.encoder.fc_out.out_features) == (500, 50)
    assert model.encoder.fc_out.bias is None
    assert (model.decoder.fc1.in_features, model.decoder.fc1.out_features) == (50, 500)
    assert (model.decoder.fc2.in_features, model.decoder.fc2.out_features) == (500, 500)
    assert (model.decoder.fc_out.in_features, model.decoder.fc_out.out_features) == (500, 100)
    assert all(layer.bias is None for layer in (model.decoder.fc1, model.decoder.fc2, model.decoder.fc_out))
    assert model6.LEAKY_SLOPE == 0.2
    vae = model6.RandomBitsJSCC(n_bits=25, noise=0.1, objective="vae")
    assert vae.encoder.fc_out.out_features == 25 and vae.decoder.fc1.in_features == 25
    assert isinstance(model, model6.BinaryJSCC)
    assert model6.BinaryJSCC.__module__ == "ex003_model"


def test_forward_shapes_and_input_must_be_vector() -> None:
    """入力は (B, 100) だけを受け付け，出力は Bernoulli ロジット (K, B, 100) である．"""
    set_seed(0)
    model = model6.RandomBitsJSCC(n_bits=50, noise=0.1, objective="necst")
    x = torch.randint(0, 2, (8, 100), dtype=torch.float32)
    out = model(x)
    assert out["enc_logits"].shape == (8, 50)
    assert out["z"].shape == (5, 8, 50)
    assert out["log_q"].shape == (5, 8)
    assert out["recon"].shape == (5, 8, 100)
    assert set(torch.unique(out["z"]).tolist()) <= {0.0, 1.0}
    try:
        model(x.reshape(8, 10, 10))
    except ValueError:
        pass
    else:
        raise AssertionError("(B, 10, 10) を受け付けてはいけない")


def test_noisy_bit_probs_l2_and_eps_half() -> None:
    """BSC 周辺化 σ - 2σε + ε，ε = 0.5 で常に 0.5，L2 はエンコーダ kernel だけ．"""
    model = model6.RandomBitsJSCC(n_bits=50, noise=0.2, objective="necst")
    logits = torch.tensor([[0.0, 2.0, -3.0]])
    sig = torch.sigmoid(logits)
    assert torch.allclose(model.noisy_bit_probs(logits), sig - 2 * sig * 0.2 + 0.2)
    half = model6.RandomBitsJSCC(n_bits=50, noise=0.5, objective="necst")
    assert torch.allclose(half.noisy_bit_probs(torch.randn(4, 50) * 10), torch.full((4, 50), 0.5))
    expected = 0.001 * 0.5 * (model.encoder.fc_hidden.weight.pow(2).sum() + model.encoder.fc_out.weight.pow(2).sum())
    assert torch.allclose(model.encoder_l2_penalty(), expected)


def test_loss_metrics_and_update_equal_ex003() -> None:
    """VIMCO の損失，評価指標，1 回の Adam 更新が ex003 の実装と一致する．"""
    train3 = EX003["train"]
    for objective, bits in (("necst", 50), ("vae", 25)):
        set_seed(0)
        model = model6.RandomBitsJSCC(n_bits=bits, noise=0.1, objective=objective)
        x = torch.randint(0, 2, (16, 100), dtype=torch.float32)
        set_seed(1)
        out = model(x)
        out["model"] = model
        loss6 = train6.loss_func(out, x)
        loss3 = train3.loss_func(out, x)
        for key in loss6:
            assert torch.equal(loss6[key], loss3[key])
        assert train6.metrics_func(out, x) == train3.metrics_func(out, x)
        params = {}
        for name, mod in (("ex006", train6), ("ex003", train3)):
            set_seed(0)
            net = model6.RandomBitsJSCC(n_bits=bits, noise=0.1, objective=objective)
            opt = {
                "theta": torch.optim.Adam(net.decoder.parameters(), lr=0.001),
                "phi": torch.optim.Adam(net.encoder.parameters(), lr=0.001),
            }
            set_seed(2)
            metrics = mod.iteration(net, x, x, optimizer=opt)
            assert np.isfinite(metrics["loss"])
            params[name] = [p.detach().clone() for p in net.parameters()]
        assert all(torch.equal(a, b) for a, b in zip(params["ex006"], params["ex003"]))


def test_vimco_weights_and_gradients() -> None:
    """VIMCO の重み和が 1 で，エンコーダとデコーダに有限の勾配が流れる．VAE は KL が加わる．"""
    signal = torch.tensor([[0.2, 1.0], [0.2, 1.0], [0.2, 1.0], [0.2, 1.0], [5.0, 1.0]])
    _, weights, _ = train6.build_vimco_loss(signal)
    assert torch.allclose(weights.sum(dim=0), torch.ones(2), atol=1e-5)
    for objective, bits in (("necst", 50), ("vae", 25)):
        set_seed(0)
        model = model6.RandomBitsJSCC(n_bits=bits, noise=0.1, objective=objective)
        x = torch.randint(0, 2, (8, 100), dtype=torch.float32)
        out = model(x)
        out["model"] = model
        losses = train6.loss_func(out, x)
        dec = torch.autograd.grad(losses["theta_loss"], list(model.decoder.parameters()), retain_graph=True)
        enc = torch.autograd.grad(losses["phi_loss"], list(model.encoder.parameters()))
        assert all(torch.isfinite(g).all() for g in dec + enc)
        assert any(g.abs().sum() > 0 for g in enc)
    probs = torch.full((3, 25), 0.5)
    assert float(train6.bernoulli_kl_uniform(probs)) < 1e-6


def test_hamming_rate_definition() -> None:
    """ハミング率は logits ≥ 0 を 1 とした硬判定と入力の不一致の割合で，BCE とは別の値である．"""
    target = torch.zeros(2, 100)
    logits = torch.full((2, 100), -1.0)
    logits[0, :10] = 0.0
    logits[1, :30] = 2.0
    metrics = train6.metrics_func({"recon": logits}, target)
    assert np.isclose(metrics["hamming_rate"], (10 + 30) / 200, rtol=0, atol=1e-7)
    assert metrics["mean_bce"] != metrics["hamming_rate"]


def test_bsc_flip_rate() -> None:
    """ε = 0 では反転せず，ε = 0.3 と 0.5 は指定率に近い．"""
    words = np.zeros((1000, 50), dtype=np.uint8)
    assert np.all(ldpc6.apply_bsc(words, 0.0, seed=0) == 0)
    for eps in (0.3, 0.5):
        assert abs(float(ldpc6.apply_bsc(words, eps, seed=1).mean()) - eps) < 0.01


# ---------------------------------------------------------------------------
# LDPC
# ---------------------------------------------------------------------------


def test_ldpc_parity_shape_rank_and_structure() -> None:
    """1, 2. H は 25 × 50 で GF(2) 上の階数 25，列重み 3，4-cycle なし．"""
    code = ldpc6.prepare_code()
    assert code["n_transmitted"] == 50 and code["n_source"] == 25
    parity = ldpc6.load_parity_check(Path(code["pchk"]))
    assert parity.shape == (25, 50)
    assert ldpc6.gf2_rank(parity) == 25
    assert set(parity.sum(axis=0).tolist()) == {3}
    assert ldpc6.count_4_cycles(parity) == 0


def test_ldpc_generator_and_codewords(tmp_path: Path) -> None:
    """3, 4. H Gᵀ = 0，G の階数 25，任意の情報ビットの符号語で H c = 0．"""
    code = ldpc6.prepare_code()
    parity = ldpc6.load_parity_check(Path(code["pchk"])).astype(np.int64)
    gen = ldpc6.generator_matrix(code, tmp_path).astype(np.int64)
    assert gen.shape == (25, 50)
    assert ldpc6.gf2_rank(gen) == 25
    assert not ((parity @ gen.T) % 2).any()
    messages = np.random.default_rng(0).integers(0, 2, size=(200, 25), dtype=np.uint8)
    codewords = ldpc6.encode_messages(messages, code, tmp_path)
    assert not ((parity @ codewords.T.astype(np.int64)) % 2).any()
    assert np.array_equal((messages.astype(np.int64) @ gen) % 2, codewords)


def test_ldpc_eps0_exact_recovery(tmp_path: Path) -> None:
    """5, 7. ε = 0 では 25 bit の情報列が完全に戻る．"""
    source = np.random.default_rng(1).integers(0, 2, size=(100, 25), dtype=np.uint8)
    recovered, info = ldpc6.ldpc_roundtrip(source, 0.0, 0, tmp_path)
    assert recovered.shape == (100, 25)
    assert np.array_equal(recovered, source)
    assert info["valid"].all() and info["flip_rate"] == 0.0


def test_ldpc_llr_sign() -> None:
    """6. 受信 1 の尤度比は 1 より大きく（送信 1 寄り），受信 0 は 1 より小さい．"""
    for eps in (0.05, 0.1, 0.3, 0.45):
        assert ldpc6.bsc_likelihood_ratio(1, eps) > 1.0
        assert ldpc6.bsc_likelihood_ratio(0, eps) < 1.0
        assert ldpc6.hard_bit_from_likelihood_ratio(ldpc6.bsc_likelihood_ratio(1, eps)) == 1
        assert ldpc6.hard_bit_from_likelihood_ratio(ldpc6.bsc_likelihood_ratio(0, eps)) == 0
        assert np.isclose(np.log(ldpc6.bsc_likelihood_ratio(1, eps)), -np.log(ldpc6.bsc_likelihood_ratio(0, eps)))


def test_ldpc_keeps_bits_of_failed_blocks(tmp_path: Path) -> None:
    """7, 8. 検査未成立のブロックも捨てず，復号語の情報ビット位置の値をそのまま返す．早期停止もする．"""
    code = ldpc6.prepare_code()
    gen = ldpc6.generator_matrix(code, tmp_path / "gen")
    positions = []
    for row in range(25):
        unit = np.zeros(25, dtype=np.uint8)
        unit[row] = 1
        positions.append(int(np.flatnonzero((gen.T == unit).all(axis=1))[0]))
    source = np.random.default_rng(2).integers(0, 2, size=(300, 25), dtype=np.uint8)
    recovered, info = ldpc6.ldpc_roundtrip(source, 0.1, 3, tmp_path / "noisy")
    assert recovered.shape == source.shape
    assert info["valid"].shape == (300,)
    assert not info["valid"].all()
    assert np.array_equal(recovered, info["decoded"][:, positions])
    assert (info["iterations"] <= 50).all()
    assert info["iterations"][info["valid"].astype(bool)].mean() < 50
    _, low = ldpc6.ldpc_roundtrip(source, 0.01, 3, tmp_path / "low")
    assert low["valid"].mean() > 0.95


# ---------------------------------------------------------------------------
# 学習の管理
# ---------------------------------------------------------------------------


def test_jobs_cover_36_models_and_phase_dirs_are_separate() -> None:
    """全 36 モデルの番号，Phase 2 の 2 モデル，Phase 1 の保存先の分離を確認する．"""
    full = train6.build_jobs("full")
    assert len(full) == 36
    assert [job["model_no"] for job in full] == list(range(1, 37))
    assert all(job["epochs"] == 200 and job["batch_size"] == 100 for job in full)
    assert len({job["target_dir"] for job in full}) == 36
    phase2 = train6.build_jobs("phase2")
    assert len(phase2) == 2
    assert {job["hyperparams"]["method"] for job in phase2} == {"NECST", "VAE_LDPC"}
    assert all(job["hyperparams"]["noise"] == 0.1 and job["seed"] == 0 for job in phase2)
    assert {job["target_dir"] for job in phase2} <= {job["target_dir"] for job in full}
    smoke = train6.build_jobs("smoke")
    assert all("phase1_smoke" in job["target_dir"] and job["epochs"] == 3 for job in smoke)
    assert {job["target_dir"] for job in smoke}.isdisjoint({job["target_dir"] for job in full})


def test_eval_seeds_are_separate_from_training_seeds() -> None:
    """評価乱数の seed は学習 seed と重ならない．"""
    assert set(train6.EVAL_SEEDS).isdisjoint(set(train6.SEEDS))
    assert set(train6.EVAL_SEEDS).isdisjoint({data6.DATA_SEED})


def test_rng_checkpoint_restores_the_next_draw(tmp_path: Path) -> None:
    """チェックポイントに入れた乱数を戻すと，次のサンプルとシャッフルが一致する．"""
    set_seed(0)
    train_loader, _ = data6.load_dataloader(seed=0, batch_size=100)
    next(iter(train_loader))
    state = train6._capture_rng(train_loader)
    expected_batch = next(iter(train_loader))[0]
    expected_torch = torch.randn(4)
    path = tmp_path / "ckpt.pth"
    torch.save({"rng": state}, path)
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    set_seed(1)
    train6._restore_rng(loaded["rng"], train_loader)
    assert torch.equal(next(iter(train_loader))[0], expected_batch)
    assert torch.equal(torch.randn(4), expected_torch)
