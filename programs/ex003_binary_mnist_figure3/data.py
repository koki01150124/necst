"""Larochelle の Static Binarized MNIST を読み込む．

通常の MNIST を閾値で二値化したデータは使わない．
公式実装 `data_setup/download.py` と同じ
`binarized_mnist_{train,valid,test}.amat` を用いる．
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".ai" / "ai-dev-kit" / "src"))
from machine_learning_utils import set_seed  # noqa: E402

DATA_ROOT = ROOT / "datasets" / "ex003_binary_mnist_figure3" / "static"
AMAT_URL = (
    "http://www.cs.toronto.edu/~larocheh/public/datasets/binarized_mnist/"
    "binarized_mnist_{split}.amat"
)
SPLITS = ("train", "valid", "test")
EXPECTED_ROWS = {"train": 50000, "valid": 10000, "test": 10000}
IMAGE_DIM = 784


def _sha256(path: Path) -> str:
    """ファイルの SHA-256 を返す．

    Args:
        path (Path): 対象ファイル．

    Returns:
        str: 16進文字列．
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_split(split: str, data_root: Path = DATA_ROOT) -> Path:
    """1分割の amat が無ければ公式 URL から取得する．

    Args:
        split (str): `train`，`valid`，`test` のいずれか．
        data_root (Path): 保存先ディレクトリ．

    Returns:
        Path: amat ファイルのパス．
    """
    if split not in EXPECTED_ROWS:
        raise ValueError(f"未知の分割: {split}")
    data_root.mkdir(parents=True, exist_ok=True)
    path = data_root / f"binarized_mnist_{split}.amat"
    if path.is_file() and path.stat().st_size > 0:
        return path
    url = AMAT_URL.format(split=split)
    urllib.request.urlretrieve(url, path)
    return path


def load_amat(path: Path) -> np.ndarray:
    """0/1 の amat を (N, 784) の float32 配列として読む．

    Args:
        path (Path): 空白区切りの 0/1 テキスト．

    Returns:
        np.ndarray: 形状 (N, 784)，値は 0.0 または 1.0．
    """
    raw = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    digits = raw[(raw == ord("0")) | (raw == ord("1"))]
    if digits.size % IMAGE_DIM != 0:
        raise ValueError(f"画素数が 784 の倍数ではありません: {path} ({digits.size})")
    images = (digits - ord("0")).astype(np.float32).reshape(-1, IMAGE_DIM)
    return images


def load_splits(data_root: Path = DATA_ROOT) -> dict[str, np.ndarray]:
    """3分割を読み，枚数と画素値が公式分割と一致するか確認する．

    Args:
        data_root (Path): amat のディレクトリ．

    Returns:
        dict[str, np.ndarray]: キーは train / valid / test．値は形状 (N, 784)．
    """
    splits: dict[str, np.ndarray] = {}
    for split in SPLITS:
        path = download_split(split, data_root)
        images = load_amat(path)
        expected = EXPECTED_ROWS[split]
        if images.shape != (expected, IMAGE_DIM):
            raise ValueError(f"{split} の形状が {images.shape} です．期待は {(expected, IMAGE_DIM)}")
        unique = set(np.unique(images).tolist())
        if unique != {0.0, 1.0}:
            raise ValueError(f"{split} の画素値が {{0, 1}} ではありません: {unique}")
        splits[split] = images
    return splits


def dataset_fingerprint(data_root: Path = DATA_ROOT) -> dict[str, str]:
    """各 amat の SHA-256 を返す．

    Args:
        data_root (Path): amat のディレクトリ．

    Returns:
        dict[str, str]: 分割名からハッシュ文字列への辞書．
    """
    return {split: _sha256(download_split(split, data_root)) for split in SPLITS}


def _loader(
    images: np.ndarray,
    batch_size: int,
    seed: int,
    shuffle: bool,
) -> DataLoader:
    """画像を教師信号と同一にして DataLoader を作る．

    Args:
        images (np.ndarray): 形状 (N, 784)．
        batch_size (int): ミニバッチサイズ．
        seed (int): シャッフル用シード．
        shuffle (bool): 学習分割なら True．

    Returns:
        DataLoader: 各要素は (入力, 教師) で，どちらも形状 (B, 784)．
    """
    tensor = torch.from_numpy(np.ascontiguousarray(images))
    dataset = TensorDataset(tensor, tensor.clone())
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=0,
        drop_last=False,
    )


def load_dataloader(
    seed: int = 0,
    batch_size: int = 100,
) -> tuple[DataLoader, DataLoader]:
    """学習用と検証用の DataLoader を返す．

    公式の 50,000 / 10,000 分割をそのまま使う．
    9:1 の再分割は行わない．

    Args:
        seed (int): シャッフルと `set_seed` に使うシード．既定は 0．
        batch_size (int): ミニバッチサイズ．既定は 100．

    Returns:
        tuple[DataLoader, DataLoader]: 学習ローダーと検証ローダー．
    """
    set_seed(seed)
    splits = load_splits()
    train_loader = _loader(splits["train"], batch_size, seed, shuffle=True)
    valid_loader = _loader(splits["valid"], batch_size, seed, shuffle=False)
    return train_loader, valid_loader


def load_test_dataloader(
    seed: int = 0,
    batch_size: int = 100,
) -> DataLoader:
    """テスト 10,000 枚の DataLoader を返す．

    Args:
        seed (int): `set_seed` に使うシード．シャッフルはしない．
        batch_size (int): ミニバッチサイズ．既定は 100．

    Returns:
        DataLoader: テストローダー．各要素は (入力, 教師)，形状 (B, 784)．
    """
    set_seed(seed)
    splits = load_splits()
    return _loader(splits["test"], batch_size, seed, shuffle=False)
