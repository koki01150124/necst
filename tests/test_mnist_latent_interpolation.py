"""MNIST の潜在空間の補間（ex008）のチェック．"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
EX008_DIR = str(ROOT / "programs" / "ex008_mnist_latent_interpolation")
SHARED_NAMES = ("data", "model", "interpolate")


def _import_isolated(directory: str) -> dict[str, object]:
    """同名モジュールを取り違えないよう，読み込みの間だけ `sys.modules` を差し替える．

    Args:
        directory (str): 実験ディレクトリ．

    Returns:
        dict[str, object]: data，model，interpolate のモジュール．
    """
    saved = {name: sys.modules.pop(name) for name in SHARED_NAMES if name in sys.modules}
    saved_path = list(sys.path)
    sys.path.insert(0, directory)
    try:
        modules = {name: importlib.import_module(name) for name in SHARED_NAMES}
    finally:
        sys.path[:] = saved_path
        for name in SHARED_NAMES:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
    return modules


EX008 = _import_isolated(EX008_DIR)
data8, model8, interp8 = EX008["data"], EX008["model"], EX008["interpolate"]


@pytest.fixture(scope="module")
def model() -> torch.nn.Module:
    """ex003 の NECST（ε = 0.1，seed 0）を読む．

    Returns:
        torch.nn.Module: 評価モードのモデル．
    """
    return model8.load_model()


@pytest.fixture(scope="module")
def images() -> np.ndarray:
    """二値テスト画像を読む．

    Returns:
        np.ndarray: (10000, 784)．
    """
    return data8.load_binarized_test()


def test_model_loads_with_expected_shapes(model: torch.nn.Module, images: np.ndarray) -> None:
    """エンコーダは 784 → 500 → 100，デコーダは 100 → 500 → 500 → 784 で，入出力の形が合う．"""
    assert tuple(model.encoder.fc_hidden.weight.shape) == (500, 784)
    assert tuple(model.encoder.fc_out.weight.shape) == (100, 500)
    assert tuple(model.decoder.fc1.weight.shape) == (500, 100)
    assert tuple(model.decoder.fc_out.weight.shape) == (784, 500)
    bits, probs = model8.encode_bits(model, torch.from_numpy(images[:5]))
    assert bits.shape == (5, 100) and probs.shape == (5, 100)
    decoded = model8.decode_probs(model, bits)
    assert decoded.shape == (5, 784)
    assert torch.all((decoded >= 0) & (decoded <= 1))


def test_latent_is_binary_100_bits(model: torch.nn.Module, images: np.ndarray) -> None:
    """潜在表現は 100 bit の 0/1 で，エンコーダ確率の 0.5 閾値と一致する．"""
    bits, probs = model8.encode_bits(model, torch.from_numpy(images[:50]))
    assert bits.dtype == torch.uint8
    assert set(torch.unique(bits).tolist()) <= {0, 1}
    assert torch.equal(bits, (probs >= 0.5).to(torch.uint8))
    with pytest.raises(ValueError):
        model8.decode_probs(model, torch.full((1, 100), 2, dtype=torch.uint8))
    with pytest.raises(ValueError):
        model8.decode_probs(model, torch.zeros((1, 99), dtype=torch.uint8))


def test_labels_match_mnist_test_set() -> None:
    """二値テスト画像のラベル対応で，クラス別枚数が MNIST テスト集合と一致し，並びはラベル順である．"""
    check = data8.label_check()
    assert check["class_counts_equal"]
    assert check["labels_nondecreasing_in_amat_order"]
    assert check["duplicates_share_label"]
    assert check["outside_pixels_max"] == 0
    assert check["n_unique_matches"] >= 9990


def test_pair_selection_is_first_test_image_of_each_class() -> None:
    """開始と終了は，各クラスでテスト集合の最初の画像であり，MNIST の元の順でも最初の画像である．"""
    _, mnist_labels = data8.load_mnist_test()
    for start, end in ((6, 3), (8, 4)):
        pair = data8.select_pair(start, end)
        assert pair["start_label"] == start and pair["end_label"] == end
        assert pair["start_mnist_index"] == int(np.flatnonzero(mnist_labels == start)[0])
        assert pair["end_mnist_index"] == int(np.flatnonzero(mnist_labels == end)[0])


@pytest.mark.parametrize("order_seed", [0, 1, 2])
def test_path_is_shortest_hamming_path(order_seed: int) -> None:
    """隣接ステップの Hamming 距離は 1，端点は開始と終了に一致し，各ビットは 1 回だけ反転する．"""
    rng = np.random.default_rng(123)
    start = rng.integers(0, 2, 100, dtype=np.uint8)
    end = rng.integers(0, 2, 100, dtype=np.uint8)
    order = interp8.flip_order(start, end, order_seed)
    path = interp8.interpolation_path(start, end, order)
    distance = int(np.sum(start != end))
    assert path.shape == (distance + 1, 100)
    assert np.array_equal(path[0], start) and np.array_equal(path[-1], end)
    assert np.all(np.sum(path[1:] != path[:-1], axis=1) == 1)
    assert sorted(order.tolist()) == np.flatnonzero(start != end).tolist()
    assert np.all(np.diff(np.sum(path != end, axis=1)) == -1)


def test_order_is_reproducible_and_seed_dependent() -> None:
    """同じ順序 seed なら同じ順序，異なる seed なら異なる順序になる．"""
    start = np.zeros(100, dtype=np.uint8)
    end = np.ones(100, dtype=np.uint8)
    assert np.array_equal(interp8.flip_order(start, end, 0), interp8.flip_order(start, end, 0))
    assert not np.array_equal(interp8.flip_order(start, end, 0), interp8.flip_order(start, end, 1))


@pytest.mark.parametrize("pair", ["6to3", "8to4"])
def test_saved_results_are_consistent(pair: str, model: torch.nn.Module) -> None:
    """保存した補間結果は，端点が入力画像の潜在表現と一致し，再計算した復号結果と一致する．"""
    target = ROOT / "outputs" / "ex008_mnist_latent_interpolation" / pair / "eps0.1_seed0" / "order0"
    with np.load(target / "interpolation.npz") as handle:
        arrays = {key: handle[key] for key in handle.files}
    bits, _ = model8.encode_bits(model, torch.from_numpy(np.stack([arrays["start_image"], arrays["end_image"]])))
    assert np.array_equal(arrays["bits_path"][0], bits[0].numpy())
    assert np.array_equal(arrays["bits_path"][-1], bits[1].numpy())
    assert np.all(np.sum(arrays["bits_path"][1:] != arrays["bits_path"][:-1], axis=1) == 1)
    recomputed = model8.decode_probs(model, torch.from_numpy(arrays["bits_path"])).numpy()
    assert np.allclose(recomputed, arrays["decoded_probs"], atol=1e-6)
