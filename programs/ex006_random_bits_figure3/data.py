"""Random bits（長さ 100 のビット列）のデータ生成と DataLoader．

公式 `data_setup/gen_random_bits.py` と同じ手順でデータを作る．

- `np.random.seed(1234)` の後に `np.random.randint(0, 2, n * 100)` を Train → Validation → Test の順に呼ぶ
- Train 5,000，Validation 1,000，Test 1,000，ラベルなし
- 公式 `convert_to_records.py` は float32 に変換して TFRecord に書くため，学習には float32 を使う

データ生成の seed 1234 はモデル学習の seed（0，1，2）と無関係であり，全モデルで同じデータを使う．
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".ai" / "ai-dev-kit" / "src"))
from machine_learning_utils import set_seed  # noqa: E402

DATASET_ROOT = ROOT / "datasets" / "ex006_random_bits_figure3"
DATA_DIR = DATASET_ROOT / "random"
OFFICIAL_DIR = DATASET_ROOT / "official"
OFFICIAL_SCRIPT = ROOT / "third_party" / "necst_official" / "data_setup" / "gen_random_bits.py"

DATA_SEED = 1234
INPUT_DIM = 100
SPLITS = ("train", "valid", "test")
EXPECTED_ROWS = {"train": 5000, "valid": 1000, "test": 1000}


def sha256_array(array: np.ndarray) -> str:
    """配列の dtype，形状，バイト列から SHA-256 を計算する．

    Args:
        array (np.ndarray): 任意の配列．

    Returns:
        str: 16 進文字列．
    """
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode())
    digest.update(str(contiguous.shape).encode())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 を返す．

    Args:
        path (Path): 対象ファイル．

    Returns:
        str: 16 進文字列．
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def generate_random_bits(n_bits: int = INPUT_DIM, seed: int = DATA_SEED) -> dict[str, np.ndarray]:
    """公式 `gen_random_bits.py` と同じ順序と乱数でビット列を作る．

    グローバルな NumPy 乱数を汚さないよう，同じ旧式生成器 `RandomState(seed)` を使う．
    `np.random.seed(seed)` 後の `np.random.randint` と同じ系列になる．

    Args:
        n_bits (int): 1 サンプルのビット数．既定は 100．
        seed (int): データ生成の seed．既定は公式と同じ 1234．

    Returns:
        dict[str, np.ndarray]: train (5000, n_bits)，valid (1000, n_bits)，test (1000, n_bits)．
            dtype は公式と同じ既定整数（Linux では int64）．
    """
    state = np.random.RandomState(seed)
    splits = {}
    for name in SPLITS:
        rows = EXPECTED_ROWS[name]
        splits[name] = np.reshape(state.randint(0, 2, rows * n_bits), (rows, -1))
    return splits


def to_record_dtype(bits: np.ndarray) -> np.ndarray:
    """公式 `convert_random_bits` と `_preprocess_binary_mnist` を通した値を返す．

    公式は float32 へ変換して `tostring()` で書き，`decode_raw(..., tf.float32)` で読む．
    同じバイト列の往復を NumPy で再現する．

    Args:
        bits (np.ndarray): 形状 (N, 100) の 0/1 整数．

    Returns:
        np.ndarray: 形状 (N, 100) の float32．
    """
    records = [row.astype(np.float32, copy=False).tobytes() for row in bits]
    decoded = [np.frombuffer(raw, dtype=np.float32) for raw in records]
    return np.stack(decoded, axis=0).reshape(len(records), -1)


def save_splits(splits: dict[str, np.ndarray], out_dir: Path = DATA_DIR) -> dict[str, Path]:
    """公式と同じファイル名で .npy を保存する．既にあるファイルは上書きしない．

    Args:
        splits (dict[str, np.ndarray]): `generate_random_bits` の戻り値．
        out_dir (Path): 保存先．

    Returns:
        dict[str, Path]: 分割名から .npy のパスへの辞書．
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name in SPLITS:
        path = out_dir / f"random_bits_{name}.npy"
        if not path.is_file():
            np.save(path, splits[name])
        paths[name] = path
    return paths


def _validate(splits: dict[str, np.ndarray]) -> None:
    """件数，ビット数，値の範囲を確かめる．

    Args:
        splits (dict[str, np.ndarray]): 分割名から (N, 100) 配列への辞書．

    Returns:
        None
    """
    for name in SPLITS:
        array = splits[name]
        if array.shape != (EXPECTED_ROWS[name], INPUT_DIM):
            raise RuntimeError(f"{name} の形状が {array.shape} です")
        if not np.isin(array, (0, 1)).all():
            raise RuntimeError(f"{name} に 0/1 以外の値があります")


def load_splits(data_dir: Path = DATA_DIR) -> dict[str, np.ndarray]:
    """保存済みの .npy を読み，float32 にして返す．無ければ生成して保存する．

    読んだ値が seed 1234 の再生成と一致しない場合は例外にする．

    Args:
        data_dir (Path): .npy の置き場．

    Returns:
        dict[str, np.ndarray]: train (5000, 100)，valid (1000, 100)，test (1000, 100) の float32．
    """
    expected = generate_random_bits()
    paths = save_splits(expected, data_dir)
    splits = {}
    for name in SPLITS:
        stored = np.load(paths[name])
        if not np.array_equal(stored, expected[name]):
            raise RuntimeError(f"{paths[name]} が seed {DATA_SEED} の再生成と一致しません")
        splits[name] = to_record_dtype(stored)
    _validate(splits)
    return splits


def _loader(array: np.ndarray, batch_size: int, seed: int, shuffle: bool) -> DataLoader:
    """入力と教師が同じビット列の DataLoader を作る．

    Args:
        array (np.ndarray): 形状 (N, 100) の float32．
        batch_size (int): ミニバッチサイズ．
        seed (int): シャッフル用 Generator の seed．
        shuffle (bool): シャッフルするか．

    Returns:
        DataLoader: 各要素は形状 (B, 100) の (inputs, teacher_signals)．
    """
    tensor = torch.from_numpy(np.ascontiguousarray(array))
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        TensorDataset(tensor, tensor),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        drop_last=False,
    )


def load_dataloader(seed: int = 0, batch_size: int = 100) -> tuple[DataLoader, DataLoader]:
    """学習用と検証用の DataLoader を返す．

    公式の 5,000 / 1,000 分割をそのまま使い，9:1 の再分割は行わない．
    `seed` はシャッフル順だけに効き，データの中身は変わらない．

    Args:
        seed (int): `set_seed` とシャッフルに使う学習 seed．
        batch_size (int): ミニバッチサイズ．

    Returns:
        tuple[DataLoader, DataLoader]: 学習ローダーと検証ローダー．
    """
    set_seed(seed)
    splits = load_splits()
    return _loader(splits["train"], batch_size, seed, True), _loader(splits["valid"], batch_size, seed, False)


def load_test_dataloader(batch_size: int = 100, seed: int = 0) -> DataLoader:
    """テスト用の DataLoader を返す．シャッフルしない．

    Args:
        batch_size (int): ミニバッチサイズ．
        seed (int): Generator の seed（シャッフルしないため順序には影響しない）．

    Returns:
        DataLoader: 1,000 サンプルを先頭から順に返すローダー．
    """
    return _loader(load_splits()["test"], batch_size, seed, False)


def preview_indices(n_samples: int = 8) -> np.ndarray:
    """ビット列の比較図に使うテストサンプルの番号を返す．

    手法の成績を見ずに決めるため，テスト集合の先頭から順に選ぶ．

    Args:
        n_samples (int): 個数．

    Returns:
        np.ndarray: 形状 (n_samples,) の int64．
    """
    return np.arange(int(n_samples), dtype=np.int64)
