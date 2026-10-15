"""Binary MNIST向けNECST用データセット定義．"""

from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".ai" / "ai-dev-kit" / "src"))
from machine_learning_utils import set_seed  # noqa: E402

DATASET_DIR = ROOT / "datasets" / "ex001_binary_mnist_necst" / "binarized"
BINARY_MNIST_URLS = {
    "train": "http://www.cs.toronto.edu/~larocheh/public/datasets/binarized_mnist/binarized_mnist_train.amat",
    "valid": "http://www.cs.toronto.edu/~larocheh/public/datasets/binarized_mnist/binarized_mnist_valid.amat",
    "test": "http://www.cs.toronto.edu/~larocheh/public/datasets/binarized_mnist/binarized_mnist_test.amat",
}


def download_binary_mnist(target_dir: Path | None = None) -> Path:
    """Larochelleの静的二値化MNISTをダウンロードする．

    Args:
        target_dir (Path | None): 保存先ディレクトリ．Noneの場合は既定パスを用いる．

    Returns:
        Path: データが保存されたディレクトリパス．
    """
    target_dir = Path(target_dir) if target_dir is not None else DATASET_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    for split, url in BINARY_MNIST_URLS.items():
        dest = target_dir / f"binarized_mnist_{split}.amat"
        if dest.exists():
            continue
        print(f"Downloading BinaryMNIST {split} ...")
        urllib.request.urlretrieve(url, dest)
    return target_dir


def _load_amat(path: Path) -> np.ndarray:
    """amat形式の二値化MNISTを読み込む．

    Args:
        path (Path): amatファイルパス．

    Returns:
        np.ndarray: 形状 (N, 784) の float32 配列（値は0/1）．
    """
    data = np.loadtxt(path, dtype=np.float32)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data


def prepare_binary_mnist_arrays(target_dir: Path | None = None) -> dict[str, np.ndarray]:
    """Binary MNISTのtrain/valid/test配列を準備する．

    Args:
        target_dir (Path | None): データディレクトリ．

    Returns:
        dict[str, np.ndarray]: キーが 'train'/'valid'/'test'，値が (N, 784) の配列．
    """
    target_dir = download_binary_mnist(target_dir)
    arrays = {}
    for split in ("train", "valid", "test"):
        path = target_dir / f"binarized_mnist_{split}.amat"
        arrays[split] = _load_amat(path)
    return arrays


def load_dataloader(
    seed: int = 0,
    batch_size: int = 100,
    use_official_split: bool = True,
) -> tuple[DataLoader, DataLoader]:
    """学習用・検証用DataLoaderを生成する．

    Args:
        seed (int): 乱数シード．既定は0．
        batch_size (int): ミニバッチサイズ．既定は100．
        use_official_split (bool): Trueなら公式のtrain/valid分割を用いる．
            Falseならtrain+validを9:1で再分割する．

    Returns:
        tuple[DataLoader, DataLoader]: (train_dataloader, test_dataloader)．
            test側には公式validセット（または再分割の検証セット）を用いる．
    """
    set_seed(seed)
    arrays = prepare_binary_mnist_arrays()

    if use_official_split:
        x_train = arrays["train"]
        x_valid = arrays["valid"]
    else:
        x_all = np.concatenate([arrays["train"], arrays["valid"]], axis=0)
        x_train, x_valid = train_test_split(
            x_all, test_size=0.1, random_state=seed, shuffle=True
        )

    train_x = torch.from_numpy(x_train)
    valid_x = torch.from_numpy(x_valid)

    # オートエンコーダのため入力と教師信号は同一画像
    train_ds = TensorDataset(train_x, train_x)
    valid_ds = TensorDataset(valid_x, valid_x)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_dataloader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        generator=generator,
        num_workers=0,
    )
    test_dataloader = DataLoader(
        valid_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )
    return train_dataloader, test_dataloader


def load_test_dataloader(batch_size: int = 100) -> DataLoader:
    """公式テストセットのDataLoaderを返す．

    Args:
        batch_size (int): ミニバッチサイズ．

    Returns:
        DataLoader: テスト用データローダー．
    """
    arrays = prepare_binary_mnist_arrays()
    x_test = torch.from_numpy(arrays["test"])
    ds = TensorDataset(x_test, x_test)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)


if __name__ == "__main__":
    download_binary_mnist()
    train_loader, valid_loader = load_dataloader(seed=0, batch_size=100)
    n_train = sum(len(b[0]) for b in tqdm(train_loader, leave=False))
    n_valid = sum(len(b[0]) for b in valid_loader)
    print(f"train={n_train}, valid={n_valid}, dim={next(iter(train_loader))[0].shape[-1]}")
