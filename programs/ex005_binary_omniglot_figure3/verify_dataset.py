"""Binary Omniglot の分割，重複，向き，二値化，公式実装との一致，SHA-256 を検証する．

結果は `outputs/ex005_binary_omniglot_figure3/dataset/` に保存する．
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import (  # noqa: E402
    CACHE_PATH,
    EXPECTED_ROWS,
    IMAGE_SIDE,
    OFFICIAL_H5_PATH,
    RAW_PATH,
    SPLITS,
    TRAIN_STOP,
    VALID_STOP,
    build_official_splits,
    load_official_h5,
    load_raw,
    load_splits,
    sha256_array,
    sha256_file,
    to_display,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "ex005_binary_omniglot_figure3" / "dataset"


def _row_keys(images: np.ndarray) -> list[bytes]:
    """各画像のバイト列を返す．

    Args:
        images (np.ndarray): 形状 (N, 784) の 0/1．

    Returns:
        list[bytes]: 長さ N．
    """
    packed = np.packbits(np.asarray(images, dtype=np.uint8), axis=1)
    return [row.tobytes() for row in packed]


def duplicate_stats(splits: dict[str, np.ndarray]) -> dict[str, int]:
    """分割内と分割間で同一の二値画像の数を数える．

    Args:
        splits (dict[str, np.ndarray]): train / valid / test を含む．

    Returns:
        dict[str, int]: 分割内の重複行数，分割間で共有される画像数など．
    """
    keys = {split: _row_keys(splits[split]) for split in SPLITS}
    stats: dict[str, int] = {}
    for split in SPLITS:
        n_rows = len(keys[split])
        stats[f"{split}_rows"] = n_rows
        stats[f"{split}_unique"] = len(set(keys[split]))
        stats[f"{split}_within_duplicate_rows"] = n_rows - len(set(keys[split]))
    pairs = (("train", "valid"), ("train", "test"), ("valid", "test"))
    for left, right in pairs:
        right_set = set(keys[right])
        stats[f"{left}_rows_found_in_{right}"] = int(sum(key in right_set for key in keys[left]))
        left_set = set(keys[left])
        stats[f"{right}_rows_found_in_{left}"] = int(sum(key in left_set for key in keys[right]))
    valid_equals_train_head = bool(np.array_equal(splits["valid"], splits["train"][: len(splits["valid"])]))
    stats["valid_equals_train_first_500"] = int(valid_equals_train_head)
    return stats


def binarization_stats(raw: dict[str, np.ndarray]) -> dict[str, float]:
    """原画像の画素値の分布と，0.5 ちょうどの画素の有無を調べる．

    Args:
        raw (dict[str, np.ndarray]): `load_raw` の戻り値．

    Returns:
        dict[str, float]: 値域，0.5 ちょうどの割合，中間値の割合，二値化後の 1 の割合．
    """
    out: dict[str, float] = {}
    for key in ("data", "testdata"):
        values = raw[key]
        out[f"{key}_min"] = float(values.min())
        out[f"{key}_max"] = float(values.max())
        out[f"{key}_frac_exact_half"] = float(np.mean(values == 0.5))
        out[f"{key}_frac_strictly_between_0_1"] = float(np.mean((values > 0.0) & (values < 1.0)))
        out[f"{key}_frac_between_0.4_0.6"] = float(np.mean((values > 0.4) & (values < 0.6)))
        out[f"{key}_round_equals_threshold_gt_0.5"] = int(
            np.array_equal(np.round(values), (values > 0.5).astype(values.dtype))
        )
        out[f"{key}_binarized_one_rate"] = float(np.mean(np.round(values)))
    return out


def compare_with_official(splits: dict[str, np.ndarray]) -> dict[str, object]:
    """公式スクリプトの `omniglot.hdf5` と配列を比べる．

    Args:
        splits (dict[str, np.ndarray]): 本実装の分割．

    Returns:
        dict[str, object]: 分割ごとの一致と形状．
    """
    if not OFFICIAL_H5_PATH.is_file():
        return {"available": False}
    official = load_official_h5()
    result: dict[str, object] = {"available": True, "path": str(OFFICIAL_H5_PATH.relative_to(ROOT))}
    for split in SPLITS:
        result[f"{split}_shape"] = list(official[split].shape)
        result[f"{split}_equal"] = bool(np.array_equal(official[split].astype(np.uint8), splits[split].astype(np.uint8)))
        result[f"{split}_sha256_official"] = sha256_array(official[split])
    return result


def save_orientation_figure(splits: dict[str, np.ndarray], path: Path) -> None:
    """公式の C 順序 reshape と表示用の転置を並べて保存する．

    Args:
        splits (dict[str, np.ndarray]): 本実装の分割．
        path (Path): PNG の保存先．

    Returns:
        None
    """
    indices = np.linspace(0, EXPECTED_ROWS["test"] - 1, 10).round().astype(int)
    images = splits["test"][indices]
    fig, axes = plt.subplots(2, len(indices), figsize=(12, 3))
    for col, image in enumerate(images):
        axes[0, col].imshow(image.reshape(IMAGE_SIDE, IMAGE_SIDE), cmap="gray_r", vmin=0, vmax=1)
        axes[1, col].imshow(to_display(image), cmap="gray_r", vmin=0, vmax=1)
        axes[0, col].set_title(f"test {indices[col]}", fontsize=7)
        for row in range(2):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
    axes[0, 0].set_ylabel("C-order\n(official)", fontsize=8)
    axes[1, 0].set_ylabel("transposed\n(display)", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """検証を実行し，JSON と PNG を保存する．

    Returns:
        None
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    rebuilt = build_official_splits(raw)
    cached = load_splits()
    cache_consistent = all(
        np.array_equal(rebuilt[split], cached[split].astype(np.uint8)) for split in SPLITS
    )
    splits = {split: rebuilt[split] for split in SPLITS}
    alphabets = {
        split: sorted(int(value) for value in np.unique(rebuilt[f"{split}_alphabet"])) for split in SPLITS
    }
    unused_alphabets = sorted(int(v) for v in np.unique(raw["target"].argmax(axis=0)[TRAIN_STOP:VALID_STOP]))
    report = {
        "source": {
            "file": str(RAW_PATH.relative_to(ROOT)),
            "url": "https://github.com/yburda/iwae/raw/master/datasets/OMNIGLOT/chardata.mat",
            "sha256": sha256_file(RAW_PATH),
            "keys": {key: list(value.shape) for key, value in raw.items()},
            "dtype_data": str(raw["data"].dtype),
        },
        "split_rule": {
            "train": "round(data.T[0:23845])",
            "valid": "round(data.T[0:500])",
            "test": "round(testdata.T[0:8070])",
            "unused": "data.T[23845:24345] (500 images)",
            "reshape": "data.T[i] as 784-vector, official reshape (1,1,28,28) in C order",
        },
        "counts": {split: int(splits[split].shape[0]) for split in SPLITS},
        "expected_counts": EXPECTED_ROWS,
        "pixel_values": {split: sorted(int(v) for v in np.unique(splits[split])) for split in SPLITS},
        "binarization": binarization_stats(raw),
        "duplicates": duplicate_stats(splits),
        "alphabets": {
            "n_train": len(alphabets["train"]),
            "n_valid": len(alphabets["valid"]),
            "n_test": len(alphabets["test"]),
            "valid_alphabet_ids": alphabets["valid"],
            "unused_alphabet_ids": unused_alphabets,
            "test_sorted_by_alphabet": bool(np.all(np.diff(rebuilt["test_alphabet"]) >= 0)),
        },
        "official_h5": compare_with_official(splits),
        "cache": {"path": str(CACHE_PATH.relative_to(ROOT)), "consistent_with_raw": bool(cache_consistent)},
        "sha256_binarized_uint8": {split: sha256_array(splits[split]) for split in SPLITS},
        "orientation": (
            "chardata.mat は列優先で保存されている．公式の C 順序 reshape は文字を転置した画像になる．"
            "全結合モデルには画素の固定置換であるため学習と評価は公式の並びで行い，図だけ転置して表示する．"
        ),
    }
    with (OUT_DIR / "dataset_verification.json").open("w") as handle:
        json.dump(report, handle, indent=4, ensure_ascii=False)
    save_orientation_figure(splits, OUT_DIR / "orientation_check.png")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
