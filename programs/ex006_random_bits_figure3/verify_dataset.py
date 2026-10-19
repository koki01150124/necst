"""Random bits データセットの生成と検証．

1. 公式 `gen_random_bits.py` をそのまま実行して `datasets/ex006_random_bits_figure3/official/` に保存する．
2. `data.py` の再生成（`datasets/ex006_random_bits_figure3/random/`）と全要素を比べる．
3. 件数，ビット数，値域，ビット 1 の割合，分割内・分割間の重複，SHA-256 を記録する．
4. 学習 seed を 0，1，2 と変えて DataLoader を作っても，データの中身が変わらないことを確かめる．

結果は `outputs/ex006_random_bits_figure3/dataset/dataset_check.json` に保存する．
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import (  # noqa: E402
    DATA_DIR,
    DATA_SEED,
    EXPECTED_ROWS,
    INPUT_DIM,
    OFFICIAL_DIR,
    OFFICIAL_SCRIPT,
    ROOT,
    SPLITS,
    generate_random_bits,
    load_dataloader,
    load_splits,
    sha256_array,
    sha256_file,
    to_record_dtype,
)

OUT_DIR = ROOT / "outputs" / "ex006_random_bits_figure3" / "dataset"


def run_official_generator(out_dir: Path = OFFICIAL_DIR) -> dict[str, np.ndarray]:
    """公式スクリプトを実行し，出力された .npy を読む．既に出力があれば再実行しない．

    Args:
        out_dir (Path): 公式スクリプトの出力先．

    Returns:
        dict[str, np.ndarray]: train，valid，test の配列（公式の dtype のまま）．
    """
    paths = {name: out_dir / f"random_bits_{name}.npy" for name in SPLITS}
    if not all(path.is_file() for path in paths.values()):
        subprocess.run([sys.executable, str(OFFICIAL_SCRIPT), str(out_dir), str(INPUT_DIM)], check=True)
    return {name: np.load(path) for name, path in paths.items()}


def _row_keys(array: np.ndarray) -> list[bytes]:
    """各行をバイト列にする．

    Args:
        array (np.ndarray): 形状 (N, 100) の 0/1．

    Returns:
        list[bytes]: 行ごとのキー．
    """
    packed = np.packbits(np.asarray(array, dtype=np.uint8), axis=1)
    return [row.tobytes() for row in packed]


def duplicate_counts(splits: dict[str, np.ndarray]) -> dict[str, int]:
    """分割内の重複行数と，分割間で共通する行数を数える．

    Args:
        splits (dict[str, np.ndarray]): 分割名から (N, 100) 配列への辞書．

    Returns:
        dict[str, int]: `within_<split>` と `<a>_<b>` の重複数．
    """
    keys = {name: _row_keys(splits[name]) for name in SPLITS}
    counts = {f"within_{name}": len(keys[name]) - len(set(keys[name])) for name in SPLITS}
    for left, right in (("train", "valid"), ("train", "test"), ("valid", "test")):
        counts[f"{left}_{right}"] = len(set(keys[left]) & set(keys[right]))
    return counts


def loader_contents(seed: int) -> dict[str, str]:
    """学習 seed を与えて作った DataLoader の中身（順序に依らない）のハッシュを返す．

    Args:
        seed (int): 学習 seed．

    Returns:
        dict[str, str]: train と valid について，行を辞書順に並べた配列の SHA-256．
    """
    train_loader, valid_loader = load_dataloader(seed=seed, batch_size=100)
    result = {}
    for name, loader in (("train", train_loader), ("valid", valid_loader)):
        rows = torch.cat([inputs for inputs, _ in loader], dim=0).numpy()
        order = np.lexsort(rows.T[::-1])
        result[name] = sha256_array(rows[order])
    return result


def main() -> None:
    """検証を実行して JSON を保存する．

    Returns:
        None
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    official = run_official_generator()
    regenerated = generate_random_bits()
    splits = load_splits()
    record: dict[str, object] = {
        "data_seed": DATA_SEED,
        "official_script": str(OFFICIAL_SCRIPT.relative_to(ROOT)),
        "official_dir": str(OFFICIAL_DIR.relative_to(ROOT)),
        "data_dir": str(DATA_DIR.relative_to(ROOT)),
        "splits": {},
    }
    for name in SPLITS:
        array = splits[name]
        stored = np.load(DATA_DIR / f"random_bits_{name}.npy")
        record["splits"][name] = {
            "shape": list(array.shape),
            "expected_rows": EXPECTED_ROWS[name],
            "values": sorted(float(value) for value in np.unique(array)),
            "dtype_npy": str(stored.dtype),
            "dtype_train": str(array.dtype),
            "one_rate": float(array.mean()),
            "one_rate_per_position_min": float(array.mean(axis=0).min()),
            "one_rate_per_position_max": float(array.mean(axis=0).max()),
            "equal_official": bool(np.array_equal(official[name], regenerated[name])),
            "equal_official_dtype": str(official[name].dtype) == str(regenerated[name].dtype),
            "equal_record_roundtrip": bool(np.array_equal(to_record_dtype(official[name]), array)),
            "sha256_npy_file": sha256_file(DATA_DIR / f"random_bits_{name}.npy"),
            "sha256_official_npy_file": sha256_file(OFFICIAL_DIR / f"random_bits_{name}.npy"),
            "sha256_float32": sha256_array(array),
        }
    record["duplicates"] = duplicate_counts(splits)
    record["n_unique_patterns_total"] = len(set(sum((_row_keys(splits[name]) for name in SPLITS), [])))
    by_seed = {seed: loader_contents(seed) for seed in (0, 1, 2)}
    record["loader_content_sha256_by_training_seed"] = by_seed
    record["data_unchanged_across_training_seeds"] = all(by_seed[seed] == by_seed[0] for seed in by_seed)
    with (OUT_DIR / "dataset_check.json").open("w") as handle:
        json.dump(record, handle, indent=4, ensure_ascii=False)
    print(json.dumps(record, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
