"""Static Binarized MNIST のテスト集合にラベルを対応させ，補間の開始画像と終了画像を選ぶ．

画像は ex003 と同じ Larochelle の `binarized_mnist_test.amat`（10,000 枚，ラベルなし）を，
ex003 の `data.py` を読み取り専用で使って読む．
ラベルは，torchvision の MNIST テスト集合（`datasets/torchvision_mnist/MNIST/raw/`）の各画像を
画素の Bernoulli 確率とみなしたときの対数尤度が最大の元画像を対応させて付ける．
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
EX003_DIR = ROOT / "programs" / "ex003_binary_mnist_figure3"
RAW_DIR = ROOT / "datasets" / "torchvision_mnist" / "MNIST" / "raw"
CACHE_DIR = ROOT / "datasets" / "ex008_mnist_latent_interpolation"
LABEL_CACHE = CACHE_DIR / "test_labels.npz"
N_TEST = 10000
PROB_CLIP = 1e-4


def _load_module(name: str, path: Path) -> ModuleType:
    """ファイルパスから，ex008 の同名モジュールと衝突しない名前でモジュールを読む．

    Args:
        name (str): `sys.modules` に登録する名前．
        path (Path): Python ファイル．

    Returns:
        ModuleType: 読み込んだモジュール．
    """
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"読めません: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ex003_data = _load_module("ex003_data", EX003_DIR / "data.py")


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 を返す．

    Args:
        path (Path): 対象ファイル．

    Returns:
        str: 16 進文字列．
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_binarized_test() -> np.ndarray:
    """Static Binarized MNIST のテスト集合を読む．

    Returns:
        np.ndarray: 形状 (10000, 784) の float32 の 0/1．行の並びは amat ファイルのまま．
    """
    return ex003_data.load_splits()["test"]


def load_mnist_test() -> tuple[np.ndarray, np.ndarray]:
    """torchvision の MNIST テスト集合（idx 形式）を読む．

    Returns:
        tuple[np.ndarray, np.ndarray]: 画素 (10000, 784) の float32（0〜1）とラベル (10000,) の int64．
    """
    images = np.fromfile(RAW_DIR / "t10k-images-idx3-ubyte", dtype=np.uint8, offset=16).reshape(-1, 784)
    labels = np.fromfile(RAW_DIR / "t10k-labels-idx1-ubyte", dtype=np.uint8, offset=8)
    return images.astype(np.float32) / 255.0, labels.astype(np.int64)


def match_to_mnist(binarized: np.ndarray, gray: np.ndarray) -> dict[str, np.ndarray]:
    """各二値画像に，Bernoulli 対数尤度が最大の MNIST の元画像を対応させる．

    元画像の輝度 $p$ を画素が 1 になる確率とし，$\\sum_j x_j \\log p_j + (1 - x_j) \\log (1 - p_j)$ を比べる．
    $p$ は [1e-4, 1 - 1e-4] に切り詰める．

    Args:
        binarized (np.ndarray): 形状 (N, 784) の 0/1．
        gray (np.ndarray): 形状 (M, 784) の 0〜1．

    Returns:
        dict[str, np.ndarray]: index (N,) 対応する元画像の番号，margin (N,) 1 位と 2 位の対数尤度差，
            outside (N,) 元画像の輝度が 0 の位置に 1 がある画素数．
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.from_numpy(binarized).to(device)
    p = torch.from_numpy(gray).to(device).clamp(PROB_CLIP, 1.0 - PROB_CLIP)
    loglik = x @ torch.log(p).T + (1.0 - x) @ torch.log(1.0 - p).T
    top = loglik.topk(2, dim=1)
    index = top.indices[:, 0]
    zero = (torch.from_numpy(gray).to(device) == 0).float()
    outside = (x * zero[index]).sum(dim=1)
    return {
        "index": index.cpu().numpy().astype(np.int64),
        "margin": (top.values[:, 0] - top.values[:, 1]).cpu().numpy(),
        "outside": outside.cpu().numpy().astype(np.int64),
    }


def build_test_labels(cache: Path = LABEL_CACHE) -> dict[str, np.ndarray]:
    """二値テスト画像のラベルを求め，検証値とともにキャッシュする．

    Returns:
        dict[str, np.ndarray]: labels (10000,)，mnist_index (10000,)，margin (10000,)，outside (10000,)．
    """
    if cache.is_file():
        with np.load(cache) as handle:
            return {key: handle[key] for key in handle.files}
    binarized = load_binarized_test()
    gray, mnist_labels = load_mnist_test()
    matched = match_to_mnist(binarized, gray)
    result = {
        "labels": mnist_labels[matched["index"]],
        "mnist_index": matched["index"],
        "margin": matched["margin"],
        "outside": matched["outside"],
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **result)
    return result


def label_check(result: dict[str, np.ndarray] | None = None) -> dict[str, object]:
    """ラベル対応の妥当性を数値でまとめる．

    Args:
        result (dict[str, np.ndarray] | None): `build_test_labels` の戻り値．None なら読み込む．

    Returns:
        dict[str, object]: 一意な対応の数，重複の内訳，クラス別枚数の一致，並び順，尤度差の分位点．
    """
    result = result or build_test_labels()
    _, mnist_labels = load_mnist_test()
    labels = result["labels"]
    values, counts = np.unique(result["mnist_index"], return_counts=True)
    duplicated = values[counts > 1]
    dup_rows = [
        {"mnist_index": int(value), "binarized_index": np.flatnonzero(result["mnist_index"] == value).tolist(), "labels": sorted({int(labels[i]) for i in np.flatnonzero(result["mnist_index"] == value)})}
        for value in duplicated
    ]
    return {
        "n_images": int(labels.size),
        "n_unique_matches": int(values.size),
        "duplicated_matches": dup_rows,
        "duplicates_share_label": all(len(row["labels"]) == 1 for row in dup_rows),
        "class_counts_binarized": np.bincount(labels, minlength=10).tolist(),
        "class_counts_mnist_test": np.bincount(mnist_labels, minlength=10).tolist(),
        "class_counts_equal": bool(np.array_equal(np.bincount(labels, minlength=10), np.bincount(mnist_labels, minlength=10))),
        "labels_nondecreasing_in_amat_order": bool(np.all(np.diff(labels) >= 0)),
        "outside_pixels_max": int(result["outside"].max()),
        "margin_min": float(result["margin"].min()),
        "margin_quantiles_1_50_99": [float(np.quantile(result["margin"], q)) for q in (0.01, 0.5, 0.99)],
        "identity_order_fraction": float(np.mean(result["mnist_index"] == np.arange(labels.size))),
    }


def select_pair(start_digit: int, end_digit: int, result: dict[str, np.ndarray] | None = None) -> dict[str, int]:
    """開始と終了の数字について，テスト集合の中で最初に現れる画像を選ぶ．

    モデルの出力を見ずに決まる規則である．amat の並びはラベル順であり，各クラスの先頭画像は
    MNIST テスト集合でもそのクラスの最初の画像に対応する．

    Args:
        start_digit (int): 開始の数字．
        end_digit (int): 終了の数字．
        result (dict[str, np.ndarray] | None): `build_test_labels` の戻り値．

    Returns:
        dict[str, int]: start_index，end_index（amat の行番号），start_mnist_index，end_mnist_index．
    """
    result = result or build_test_labels()
    start = int(np.flatnonzero(result["labels"] == start_digit)[0])
    end = int(np.flatnonzero(result["labels"] == end_digit)[0])
    return {
        "start_index": start,
        "end_index": end,
        "start_mnist_index": int(result["mnist_index"][start]),
        "end_mnist_index": int(result["mnist_index"][end]),
        "start_label": int(result["labels"][start]),
        "end_label": int(result["labels"][end]),
        "start_margin": float(result["margin"][start]),
        "end_margin": float(result["margin"][end]),
    }
