"""Burda et al. の Omniglot（`chardata.mat`）を公式 NECST と同じ手順で静的二値化して読み込む．

公式 `data_setup/convert_omniglot_h5.py` の分割をそのまま再現する．

- Train: `data` の先頭 23,845 枚
- Validation: `data` の先頭 500 枚（Train の先頭 500 枚と同一）
- Test: `testdata` の 8,070 枚
- 二値化: `np.round`（0.5 を境界とする静的二値化）
- 画素の並び: `data.T[i]` をそのまま 784 次元とする（公式の `reshape(1, 1, 28, 28)` と同じ C 順序）

`data` の末尾 500 枚（index 23,845 から 24,344）はどの分割にも入らない．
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

DATA_ROOT = ROOT / "datasets" / "ex005_binary_omniglot_figure3"
RAW_PATH = DATA_ROOT / "raw" / "chardata.mat"
CACHE_PATH = DATA_ROOT / "binarized" / "omniglot_official_split.npz"
OFFICIAL_H5_PATH = DATA_ROOT / "official_h5" / "omniglot.hdf5"
CHARDATA_URL = "https://github.com/yburda/iwae/raw/master/datasets/OMNIGLOT/chardata.mat"
CHARDATA_SHA256 = "871ca0a671148720a9a83a70dd4db336e303db0d8ecf9a7b7cdbe2b99b1c34eb"

# 公式 convert_omniglot_h5.py の定数
NUM_EXAMPLES = 32415
TRAIN_STOP = 23845
VALID_STOP = 24345
SPLITS = ("train", "valid", "test")
EXPECTED_ROWS = {"train": 23845, "valid": 500, "test": 8070}
IMAGE_DIM = 784
IMAGE_SIDE = 28


def sha256_file(path: Path) -> str:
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


def sha256_array(array: np.ndarray) -> str:
    """配列を uint8 の C 連続バイト列にしたときの SHA-256 を返す．

    Args:
        array (np.ndarray): 形状 (N, 784) の 0/1 配列．

    Returns:
        str: 16進文字列．
    """
    data = np.ascontiguousarray(np.asarray(array, dtype=np.uint8))
    return hashlib.sha256(data.tobytes()).hexdigest()


def download_chardata(path: Path = RAW_PATH) -> Path:
    """`chardata.mat` が無ければ IWAE の公開リポジトリから取得し，SHA-256 を照合する．

    Args:
        path (Path): 保存先．

    Returns:
        Path: `chardata.mat` のパス．
    """
    if not (path.is_file() and path.stat().st_size > 0):
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(CHARDATA_URL, path)
    digest = sha256_file(path)
    if digest != CHARDATA_SHA256:
        raise ValueError(f"chardata.mat の SHA-256 が一致しません: {digest}")
    return path


def load_raw(path: Path = RAW_PATH) -> dict[str, np.ndarray]:
    """`chardata.mat` を読み込む．

    Args:
        path (Path): `chardata.mat`．

    Returns:
        dict[str, np.ndarray]: data (784, 24345)，testdata (784, 8070)，
            target (50, 24345)，targetchar (1, 24345)，testtarget，testtargetchar．
    """
    from scipy.io import loadmat

    mat = loadmat(str(download_chardata(path)))
    return {key: value for key, value in mat.items() if not key.startswith("__")}


def build_official_splits(raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """公式 `convert_omniglot_h5.py` と同じ分割，二値化，画素順序で配列を作る．

    Args:
        raw (dict[str, np.ndarray]): `load_raw` の戻り値．

    Returns:
        dict[str, np.ndarray]: 画像 train / valid / test（形状 (N, 784)，uint8 の 0/1）と，
            アルファベット番号 `{split}_alphabet`（形状 (N,)，0 始まり）と
            文字番号 `{split}_char`（形状 (N,)，1 始まり）．
    """
    data_t = raw["data"].T
    test_t = raw["testdata"].T
    if data_t.shape[0] + test_t.shape[0] != NUM_EXAMPLES:
        raise ValueError(f"画像数が {NUM_EXAMPLES} ではありません: {data_t.shape} / {test_t.shape}")
    alphabet = raw["target"].argmax(axis=0)
    alphabet_test = raw["testtarget"].argmax(axis=0)
    char = raw["targetchar"].reshape(-1)
    char_test = raw["testtargetchar"].reshape(-1)
    n_valid = VALID_STOP - TRAIN_STOP
    return {
        "train": np.round(data_t[:TRAIN_STOP]).astype(np.uint8),
        "valid": np.round(data_t[:n_valid]).astype(np.uint8),
        "test": np.round(test_t).astype(np.uint8),
        "train_alphabet": alphabet[:TRAIN_STOP].astype(np.int64),
        "valid_alphabet": alphabet[:n_valid].astype(np.int64),
        "test_alphabet": alphabet_test.astype(np.int64),
        "train_char": char[:TRAIN_STOP].astype(np.int64),
        "valid_char": char[:n_valid].astype(np.int64),
        "test_char": char_test.astype(np.int64),
    }


def _validate(splits: dict[str, np.ndarray]) -> None:
    """枚数と画素値を確認する．

    Args:
        splits (dict[str, np.ndarray]): `build_official_splits` の戻り値．

    Returns:
        None
    """
    for split, expected in EXPECTED_ROWS.items():
        images = splits[split]
        if images.shape != (expected, IMAGE_DIM):
            raise ValueError(f"{split} の形状が {images.shape} です．期待は {(expected, IMAGE_DIM)}")
        unique = set(np.unique(images).tolist())
        if unique != {0, 1}:
            raise ValueError(f"{split} の画素値が {{0, 1}} ではありません: {unique}")


def load_splits(cache_path: Path = CACHE_PATH) -> dict[str, np.ndarray]:
    """二値化済みの 3 分割を返す．キャッシュが無ければ `chardata.mat` から作る．

    Args:
        cache_path (Path): npz キャッシュ．

    Returns:
        dict[str, np.ndarray]: 画像は形状 (N, 784) の float32（0.0 または 1.0），
            ラベルは形状 (N,) の int64．
    """
    if cache_path.is_file():
        with np.load(cache_path) as handle:
            splits = {key: handle[key] for key in handle.files}
    else:
        splits = build_official_splits(load_raw())
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **splits)
    _validate(splits)
    out: dict[str, np.ndarray] = {}
    for key, value in splits.items():
        out[key] = value.astype(np.float32) if key in SPLITS else value.astype(np.int64)
    return out


def load_official_h5(path: Path = OFFICIAL_H5_PATH) -> dict[str, np.ndarray]:
    """公式スクリプトで作った `omniglot.hdf5` を (N, 784) の配列として読む．

    Args:
        path (Path): `convert_omniglot_h5.py` の出力．

    Returns:
        dict[str, np.ndarray]: train / valid / test，形状 (N, 784)，float64．
    """
    import h5py

    with h5py.File(path, "r") as handle:
        return {split: handle[split][:].reshape(-1, IMAGE_DIM) for split in SPLITS}


def to_display(images: np.ndarray) -> np.ndarray:
    """784 次元の画像を表示用の 28×28 にする．

    `chardata.mat` は MATLAB の列優先で保存されているため，公式の C 順序の reshape は
    文字を転置した画像になる．全結合モデルにとっては画素の固定置換にすぎないので，
    学習と評価は公式の並びのまま行い，表示のときだけ転置する．

    Args:
        images (np.ndarray): 形状 (N, 784) または (784,)．

    Returns:
        np.ndarray: 形状 (N, 28, 28) または (28, 28)．
    """
    arr = np.asarray(images)
    if arr.ndim == 1:
        return arr.reshape(IMAGE_SIDE, IMAGE_SIDE).T
    return arr.reshape(-1, IMAGE_SIDE, IMAGE_SIDE).transpose(0, 2, 1)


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
    tensor = torch.from_numpy(np.ascontiguousarray(images, dtype=np.float32))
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

    公式の 23,845 / 500 分割をそのまま使う．9:1 の再分割は行わない．
    検証の 500 枚は学習の先頭 500 枚と同一である．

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
    """テスト 8,070 枚の DataLoader を返す．

    Args:
        seed (int): `set_seed` に使うシード．シャッフルはしない．
        batch_size (int): ミニバッチサイズ．既定は 100．

    Returns:
        DataLoader: テストローダー．各要素は (入力, 教師)，形状 (B, 784)．
    """
    set_seed(seed)
    splits = load_splits()
    return _loader(splits["test"], batch_size, seed, shuffle=False)


def preview_indices(n_images: int = 10) -> np.ndarray:
    """再構成画像の比較に使うテスト画像の index を，結果を見る前に決まる規則で返す．

    テスト集合はアルファベット順に並んでいるため，等間隔の index を取ると
    複数のアルファベットが含まれる．

    Args:
        n_images (int): 枚数．既定は 10．

    Returns:
        np.ndarray: 形状 (n_images,) の int64．
    """
    n_test = EXPECTED_ROWS["test"]
    return np.linspace(0, n_test - 1, n_images).round().astype(np.int64)
