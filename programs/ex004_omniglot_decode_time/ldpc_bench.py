"""Neal の LDPC 復号を，プロセス起動とファイル入出力を除いて計測する．

`ldpc_time.c` を Neal のオブジェクトファイルとリンクし，受信語をメモリへ読み込んでから
尤度比の計算，`prprp_decode`，`check` の区間だけを `clock_gettime` で測る．
符号の作り方と BSC は `programs/ex003_binary_mnist_figure3/ldpc.py` を読み取り専用で使う．
"""

from __future__ import annotations

import importlib.util
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LDPC_DIR = ROOT / "third_party" / "LDPC-codes"
HERE = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "outputs" / "ex004_omniglot_decode_time"
DATASET_DIR = ROOT / "datasets" / "ex004_omniglot_decode_time"
BUILD_DIR = OUTPUT_ROOT / "build"
HARNESS = BUILD_DIR / "ldpc_time"
COMPILE_FLAGS = ["-O"]
NEAL_OBJECTS = [
    "mod2sparse.o",
    "mod2dense.o",
    "mod2convert.o",
    "enc.o",
    "check.o",
    "rcode.o",
    "rand.o",
    "alloc.o",
    "intio.o",
    "blockio.o",
    "dec.o",
    "open.o",
    "channel.o",
]


def _load_ex003_ldpc() -> Any:
    """ex003 の `ldpc.py` を別名のモジュールとして読む．

    Returns:
        Any: `prepare_rate_half_code` などを持つモジュール．
    """
    path = ROOT / "programs" / "ex003_binary_mnist_figure3" / "ldpc.py"
    spec = importlib.util.spec_from_file_location("ex003_ldpc", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"読めません: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EX003_LDPC = _load_ex003_ldpc()


def compiler_version() -> str:
    """C コンパイラの版を返す．

    Returns:
        str: `cc --version` の 1 行目．
    """
    result = subprocess.run(["cc", "--version"], check=True, capture_output=True, text=True)
    return result.stdout.splitlines()[0]


def build_harness() -> dict[str, Any]:
    """計測用の C プログラムを作る．Neal のソースは変更しない．

    Returns:
        dict[str, Any]: 実行ファイル，コンパイラ，フラグ，リンクしたオブジェクト．
    """
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    source = HERE / "ldpc_time.c"
    obj = BUILD_DIR / "ldpc_time.o"
    missing = [name for name in NEAL_OBJECTS if not (LDPC_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Neal のオブジェクトがありません: {missing}．{LDPC_DIR} で make してください")
    needs_build = not HARNESS.is_file() or HARNESS.stat().st_mtime < source.stat().st_mtime
    if needs_build:
        subprocess.run(["cc", "-c", *COMPILE_FLAGS, f"-I{LDPC_DIR}", str(source), "-o", str(obj)], check=True)
        objects = [str(LDPC_DIR / name) for name in NEAL_OBJECTS]
        subprocess.run(["cc", str(obj), *objects, "-lm", "-o", str(HARNESS)], check=True)
    return {
        "harness": str(HARNESS),
        "compiler": compiler_version(),
        "harness_flags": COMPILE_FLAGS,
        "neal_flags": "cc -c -O（third_party/LDPC-codes/Makefile）",
        "neal_objects": NEAL_OBJECTS,
        "timer": "clock_gettime(CLOCK_MONOTONIC)",
    }


def prepare_code(n_transmitted: int, n_source: int, seed: int = 1, work_dir: Path | None = None) -> dict[str, Path | int]:
    """レート 1/2 の正則 LDPC 符号を用意する．

    `make-ldpc evenboth 3 no4cycle` と `make-gen dense` を使う．

    Args:
        n_transmitted (int): 符号長．
        n_source (int): 情報長．
        seed (int): 符号のシード．既定は 1．
        work_dir (Path | None): 保存先．None なら `datasets/ex004_omniglot_decode_time/ldpc`．

    Returns:
        dict[str, Path | int]: pchk，gen，検査数，符号長，情報長，シード．
    """
    if work_dir is None:
        work_dir = DATASET_DIR / "ldpc"
    return EX003_LDPC.prepare_rate_half_code(
        n_transmitted=n_transmitted,
        n_source=n_source,
        seed=seed,
        work_dir=work_dir,
    )


def code_structure(code: dict[str, Path | int]) -> dict[str, Any]:
    """検査行列の階数，重み，4-cycle 数を返す．

    Args:
        code (dict[str, Path | int]): `prepare_code` の戻り値．

    Returns:
        dict[str, Any]: 行列の形，GF(2) 階数，列重みと行重みの範囲，4-cycle 数．
    """
    parity = EX003_LDPC.load_parity_check(Path(code["pchk"]))
    col = parity.sum(axis=0)
    row = parity.sum(axis=1)
    return {
        "shape": [int(parity.shape[0]), int(parity.shape[1])],
        "gf2_rank": int(EX003_LDPC.gf2_rank(parity)),
        "column_weight_min": int(col.min()),
        "column_weight_max": int(col.max()),
        "row_weight_min": int(row.min()),
        "row_weight_max": int(row.max()),
        "row_weight_mean": float(row.mean()),
        "four_cycles": int(EX003_LDPC.count_4_cycles(parity)),
    }


def make_received(
    code: dict[str, Path | int],
    eps: float,
    n_blocks: int,
    seed: int,
    work_dir: Path,
) -> dict[str, Any]:
    """一様な情報ビットを符号化し，BSC を通した受信語を作る．

    Args:
        code (dict[str, Path | int]): 符号．
        eps (float): ビット反転確率．
        n_blocks (int): ブロック数．
        seed (int): 情報ビットと BSC のシード．
        work_dir (Path): 受信語ファイルの保存先．

    Returns:
        dict[str, Any]: messages (n_blocks, k)，codewords (n_blocks, n)，received (n_blocks, n)，path．
    """
    tag = f"n{int(code['n_transmitted'])}_eps{eps:.1f}_b{n_blocks}_s{seed}"
    rec_path = work_dir / f"{tag}.rec"
    npz_path = work_dir / f"{tag}.npz"
    if rec_path.is_file() and npz_path.is_file():
        data = np.load(npz_path)
        return {
            "messages": data["messages"],
            "codewords": data["codewords"],
            "received": data["received"],
            "path": rec_path,
        }
    work_dir.mkdir(parents=True, exist_ok=True)
    generator = np.random.default_rng(seed)
    messages = generator.integers(0, 2, size=(n_blocks, int(code["n_source"])), dtype=np.uint8)
    codewords = EX003_LDPC.encode_messages(messages, code, work_dir / f"{tag}_encode")
    received = EX003_LDPC.apply_bsc(codewords, eps, seed=seed + 1)
    EX003_LDPC.write_blocks(rec_path, received)
    np.savez(npz_path, messages=messages, codewords=codewords, received=received)
    return {"messages": messages, "codewords": codewords, "received": received, "path": rec_path}


def _parse_stats(path: Path) -> dict[str, Any]:
    """`ldpc_time` の統計ファイルを読む．

    Args:
        path (Path): 統計ファイル．

    Returns:
        dict[str, Any]: total_ns，call_ns，iterations，valid など．
    """
    stats: dict[str, Any] = {}
    for line in path.read_text().splitlines():
        key, _, rest = line.partition(" ")
        values = rest.split()
        if key in ("call_ns", "iterations", "valid"):
            stats[key] = np.asarray([int(value) for value in values], dtype=np.int64)
        elif key == "eps":
            stats[key] = float(values[0])
        else:
            stats[key] = int(values[0])
    return stats


def run_harness(
    code: dict[str, Path | int],
    rec_path: Path,
    eps: float,
    max_iter: int,
    batch: int,
    warmup: int,
    work_dir: Path,
) -> dict[str, Any]:
    """C の計測プログラムを 1 回起動し，内部で測った時間と復号結果を返す．

    Args:
        code (dict[str, Path | int]): 符号．
        rec_path (Path): 受信語ファイル．
        eps (float): 復号器に渡す ε．0 もそのまま渡す．
        max_iter (int): 正なら早期停止つきの最大反復，負なら固定反復．
        batch (int): 1 回の計測区間で復号するブロック数．
        warmup (int): 計測前に捨てて復号するブロック数．
        work_dir (Path): 出力の置き場．

    Returns:
        dict[str, Any]: total_ns，call_ns (n_calls,)，iterations (n_blocks,)，valid (n_blocks,)，
        decoded (n_blocks, n)，process_wall_ns．
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    decoded_path = work_dir / "decoded.txt"
    stats_path = work_dir / "stats.txt"
    t0 = time.perf_counter_ns()
    subprocess.run(
        [
            str(HARNESS),
            str(code["pchk"]),
            str(rec_path),
            repr(float(eps)),
            str(int(max_iter)),
            str(int(batch)),
            str(int(warmup)),
            str(decoded_path),
            str(stats_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    wall = time.perf_counter_ns() - t0
    stats = _parse_stats(stats_path)
    stats["decoded"] = EX003_LDPC.read_blocks(decoded_path, int(code["n_transmitted"]))
    stats["process_wall_ns"] = int(wall)
    return stats


def run_neal_cli(
    code: dict[str, Path | int],
    received: np.ndarray,
    eps: float,
    max_iter: int,
    work_dir: Path,
) -> dict[str, Any]:
    """Neal の `decode` を `-t` 付きで起動し，結果とプロセス全体の時間を返す．

    Args:
        code (dict[str, Path | int]): 符号．
        received (np.ndarray): 形状 (n_blocks, n) の受信語．
        eps (float): ε．0 より大きいこと．
        max_iter (int): 最大反復．負なら固定反復．
        work_dir (Path): 中間ファイルの置き場．

    Returns:
        dict[str, Any]: decoded (n_blocks, n)，iterations，valid，process_wall_ns．
    """
    if eps <= 0.0:
        raise ValueError("Neal の decode は ε = 0 を受け付けない")
    t0 = time.perf_counter_ns()
    decoded, stats = EX003_LDPC.decode_codewords(received, code, eps, work_dir, max_iterations=max_iter)
    wall = time.perf_counter_ns() - t0
    return {
        "decoded": decoded,
        "iterations": np.asarray(stats["iterations"], dtype=np.int64),
        "valid": np.asarray(stats["valid"], dtype=np.int64),
        "process_wall_ns": int(wall),
    }


def compare_with_neal(
    code: dict[str, Path | int],
    received: dict[str, Any],
    eps: float,
    max_iter: int,
    work_dir: Path,
) -> dict[str, Any]:
    """計測プログラムと Neal の `decode` の出力が一致するかを調べる．

    Args:
        code (dict[str, Path | int]): 符号．
        received (dict[str, Any]): `make_received` の戻り値．
        eps (float): ε．
        max_iter (int): 最大反復．
        work_dir (Path): 中間ファイルの置き場．

    Returns:
        dict[str, Any]: ビット一致，反復一致，valid 一致，両者の valid 数．
    """
    ours = run_harness(code, received["path"], eps, max_iter, batch=1, warmup=0, work_dir=work_dir / "harness")
    if eps <= 0.0:
        return {
            "eps": eps,
            "max_iter": max_iter,
            "reference": "受信語（BSC を通っていない符号語）",
            "bits_equal": bool(np.array_equal(ours["decoded"], received["codewords"])),
            "iterations_equal": None,
            "valid_equal": None,
            "harness_valid": int(ours["valid"].sum()),
            "harness_mean_iterations": float(ours["iterations"].mean()),
            "n_blocks": int(ours["decoded"].shape[0]),
        }
    neal = run_neal_cli(code, received["received"], eps, max_iter, work_dir / "neal")
    return {
        "eps": eps,
        "max_iter": max_iter,
        "reference": "Neal decode -t",
        "bits_equal": bool(np.array_equal(ours["decoded"], neal["decoded"])),
        "iterations_equal": bool(np.array_equal(ours["iterations"], neal["iterations"])),
        "valid_equal": bool(np.array_equal(ours["valid"], neal["valid"])),
        "harness_valid": int(ours["valid"].sum()),
        "neal_valid": int(neal["valid"].sum()),
        "harness_mean_iterations": float(ours["iterations"].mean()),
        "n_blocks": int(ours["decoded"].shape[0]),
    }
