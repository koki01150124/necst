"""論文 Figure 3（右）相当のデコード時間ベンチマーク．

Omniglot 200-bit NECST デコーダと LDPC BP（50 反復）の推論時間を，
チャネルノイズごとに比較する．
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ldpc_setup import (  # noqa: E402
    clean_decoded,
    ensure_ldpc_built,
    ldpc_available,
    prepare_received_blocks,
    run_ldpc_decode,
)
from model import load_omniglot_decoder  # noqa: E402

OUTPUT_ROOT = ROOT / "outputs" / "ex002_omniglot_decode_timing"

# ---------------------------------------------------------------------------
# 実験条件（論文 Figure 3 Right / §5.4）
# - 横軸: BSC ノイズ ε，縦軸: デコード時間 [s]（対数）
# - 系列: LDPC / NECST CPU / NECST GPU
# - LDPC は早期終了するためノイズ依存，NECST はほぼ一定
# ---------------------------------------------------------------------------
N_BITS = 200
N_CHECKS = 100
BP_ITERS = 50
N_RUNS = 10
N_WARMUP = 20
# 論文図に合わせた主条件（バッチあり）．batch=1 も併記する．
BATCH_SIZES = [100, 1]
NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
SEED = 0


def _done(target_dir: Path) -> bool:
    """正常終了済みかを判定する．

    Args:
        target_dir (Path): 結果ディレクトリ．

    Returns:
        bool: timing.json が存在すれば True．
    """
    return (target_dir / "timing.json").is_file()


def _save_json(path: Path, data: dict[str, Any]) -> None:
    """辞書を JSON として保存する．

    Args:
        path (Path): 保存先．
        data (dict[str, Any]): 保存データ．

    Returns:
        None
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _summarize(times_s: list[float]) -> dict[str, Any]:
    """計測時間リストから要約統計を作る．

    Args:
        times_s (list[float]): 秒単位の計測値．

    Returns:
        dict[str, Any]: mean/std/min/max/runs_ms を含む辞書．
    """
    arr = np.asarray(times_s, dtype=np.float64)
    return {
        "mean_s": float(arr.mean()),
        "std_s": float(arr.std(ddof=0)),
        "min_s": float(arr.min()),
        "max_s": float(arr.max()),
        "mean_ms": float(arr.mean() * 1000.0),
        "std_ms": float(arr.std(ddof=0) * 1000.0),
        "runs_s": [float(t) for t in times_s],
        "runs_ms": [float(t * 1000.0) for t in times_s],
    }


def _hp_name(batch_size: int, noise: float) -> str:
    """ハイパーパラメータディレクトリ名を返す．

    Args:
        batch_size (int): バッチサイズ．
        noise (float): BSC ノイズ．

    Returns:
        str: ディレクトリ名．
    """
    return f"bits{N_BITS}_bp{BP_ITERS}_bs{batch_size}_noise{noise}_runs{N_RUNS}"


@torch.no_grad()
def benchmark_necst(
    batch_size: int,
    device: str,
    n_bits: int = N_BITS,
    n_runs: int = N_RUNS,
    n_warmup: int = N_WARMUP,
    seed: int = SEED,
) -> dict[str, Any]:
    """NECST デコーダの forward 時間を計測する．

    Args:
        batch_size (int): ミニバッチサイズ B．
        device (str): 'cpu' または 'cuda'．
        n_bits (int): 潜在ビット数．
        n_runs (int): 計測回数．
        n_warmup (int): ウォームアップ回数．
        seed (int): 乱数シード．

    Returns:
        dict[str, Any]: 計測結果．
    """
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA が利用できません．")

    decoder = load_omniglot_decoder(n_bits=n_bits, seed=seed, device=device)
    z = torch.randint(0, 2, (batch_size, n_bits), device=device, dtype=torch.float32)

    for _ in range(n_warmup):
        _ = decoder(z)
        if device == "cuda":
            torch.cuda.synchronize()

    times: list[float] = []
    for _ in tqdm(range(n_runs), desc=f"NECST-{device}-B{batch_size}", leave=False):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = decoder(z)
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    summary = _summarize(times)
    method_name = "NECST_GPU" if device == "cuda" else "NECST_CPU"
    return {
        "method": method_name,
        "device": device,
        "batch_size": batch_size,
        "n_bits": n_bits,
        "n_runs": n_runs,
        "n_warmup": n_warmup,
        "implementation": "pytorch_mlp_decoder",
        **summary,
    }


def benchmark_ldpc(
    batch_size: int,
    n_bits: int = N_BITS,
    n_checks: int = N_CHECKS,
    max_iterations: int = BP_ITERS,
    bsc_noise: float = 0.1,
    n_runs: int = N_RUNS,
    n_warmup: int = N_WARMUP,
    seed: int = SEED,
) -> dict[str, Any]:
    """LDPC BP デコード時間を計測する．

    Args:
        batch_size (int): 同時デコードするブロック数．
        n_bits (int): 符号長 N．
        n_checks (int): パリティ数 M．
        max_iterations (int): BP 最大反復数．
        bsc_noise (float): BSC 誤り率．
        n_runs (int): 計測回数．
        n_warmup (int): ウォームアップ回数．
        seed (int): 乱数シード．

    Returns:
        dict[str, Any]: 計測結果．
    """
    if not ensure_ldpc_built():
        raise RuntimeError("LDPC-codes のビルドに失敗しました．")

    files = prepare_received_blocks(
        n_blocks=batch_size,
        n_bits=n_bits,
        n_checks=n_checks,
        bsc_noise=bsc_noise,
        seed=seed + 1,
    )
    decoded = files["work_dir"] / f"decoded_b{batch_size}_eps{bsc_noise}.dec"

    for _ in range(n_warmup):
        clean_decoded(decoded)
        run_ldpc_decode(
            pchk=files["pchk"],
            rec=files["rec"],
            decoded=decoded,
            bsc_noise=bsc_noise,
            max_iterations=max_iterations,
        )

    times: list[float] = []
    for _ in tqdm(
        range(n_runs), desc=f"LDPC-B{batch_size}-eps{bsc_noise}", leave=False
    ):
        clean_decoded(decoded)
        t0 = time.perf_counter()
        run_ldpc_decode(
            pchk=files["pchk"],
            rec=files["rec"],
            decoded=decoded,
            bsc_noise=bsc_noise,
            max_iterations=max_iterations,
        )
        times.append(time.perf_counter() - t0)

    summary = _summarize(times)
    return {
        "method": "LDPC_BP",
        "device": "cpu",
        "batch_size": batch_size,
        "n_bits": n_bits,
        "n_checks": n_checks,
        "bp_iterations": max_iterations,
        "bsc_noise": bsc_noise,
        "n_runs": n_runs,
        "n_warmup": n_warmup,
        "implementation": "radford_neal_ldpc_codes_c",
        **summary,
    }


def run_one(job: dict[str, Any]) -> str:
    """1条件の計測を実行して保存する．

    Args:
        job (dict[str, Any]): method / batch_size / device / noise 等．

    Returns:
        str: 結果メッセージ．
    """
    method = job["method"]
    batch_size = int(job["batch_size"])
    noise = float(job["noise"])
    target_dir = OUTPUT_ROOT / method / _hp_name(batch_size, noise) / str(SEED)
    if _done(target_dir):
        return f"SKIP {target_dir}"

    if method == "LDPC_BP":
        result = benchmark_ldpc(batch_size=batch_size, bsc_noise=noise)
    elif method.startswith("NECST_"):
        result = benchmark_necst(batch_size=batch_size, device=job["device"])
        result["bsc_noise"] = noise
    else:
        raise ValueError(f"不明な手法: {method}")

    config = {
        "method": method,
        "n_bits": N_BITS,
        "n_checks": N_CHECKS,
        "bp_iterations": BP_ITERS,
        "bsc_noise": noise,
        "batch_size": batch_size,
        "n_runs": N_RUNS,
        "n_warmup": N_WARMUP,
        "seed": SEED,
        "dataset_setting": "omniglot_200bit_architecture",
        "paper_ref": "Choi et al. ICML 2019 Figure 3 (Right)",
    }
    result["bsc_noise"] = noise
    result["batch_size"] = batch_size
    _save_json(target_dir / "config.json", config)
    _save_json(target_dir / "timing.json", result)
    return (
        f"OK {method} B={batch_size} eps={noise} "
        f"mean={result['mean_s']:.6e} s"
    )


def build_jobs() -> list[dict[str, Any]]:
    """計測ジョブ一覧を構築する．

    Returns:
        list[dict[str, Any]]: ジョブ辞書のリスト．
    """
    jobs: list[dict[str, Any]] = []
    for batch_size in BATCH_SIZES:
        for noise in NOISE_LEVELS:
            jobs.append(
                {
                    "method": "LDPC_BP",
                    "batch_size": batch_size,
                    "device": "cpu",
                    "noise": noise,
                }
            )
            jobs.append(
                {
                    "method": "NECST_CPU",
                    "batch_size": batch_size,
                    "device": "cpu",
                    "noise": noise,
                }
            )
            if torch.cuda.is_available():
                jobs.append(
                    {
                        "method": "NECST_GPU",
                        "batch_size": batch_size,
                        "device": "cuda",
                        "noise": noise,
                    }
                )
    return jobs


def main() -> None:
    """全条件のデコード時間計測を実行する．"""
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"LDPC available: {ldpc_available()}")
    if not ldpc_available():
        print("警告: LDPC C 実装が利用できません．LDPC 条件は失敗します．")

    jobs = build_jobs()
    print(f"Jobs: {len(jobs)}")
    for job in tqdm(jobs, desc="benchmark", leave=False):
        msg = run_one(job)
        print(msg)


if __name__ == "__main__":
    main()
