"""ex005 で学習した NECST デコーダと LDPC の復号時間を，ex004 と同じ方法で測る．

- Phase 1: 18 個のチェックポイントの検証（別プロセス），LDPC の復号結果と ex004 の照合，
  ε = 0.1，seed 0 の短い計測（2 回）．結果は `phase1/` に置き，主結果には使わない．
- Phase 2: ε 6 点 × 学習 seed 3 × batch 1，100 × CPU，GPU の学習済みデコーダ，
  同じ計測で比べる未学習デコーダ（ex004 と同じ seed 0 の Glorot 一様），LDPC（最大 50 反復，早期停止）を各 10 回．

    python -u programs/ex007_omniglot_decode_time_trained/benchmark.py --phase 1
    python -u programs/ex007_omniglot_decode_time_trained/benchmark.py --phase 2

計測関数（`time_necst_cpu`，`time_necst_gpu`），実行設定（`configure_runtime`），LDPC の C 計測プログラム，
受信語は ex004 のものを変更せずに使う．
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from model import (  # noqa: E402
    NOISE_LEVELS,
    ROOT,
    SEEDS,
    UNTRAINED_SEED,
    ex004_benchmark,
    ex004_ldpc_bench,
    load_all_decoders,
    sha256_file,
)

OUTPUT_ROOT = ROOT / "outputs" / "ex007_omniglot_decode_time_trained"
PHASE1_ROOT = OUTPUT_ROOT / "phase1"
EX004_OUTPUT = ROOT / "outputs" / "ex004_omniglot_decode_time"
EX004_DATASET = ROOT / "datasets" / "ex004_omniglot_decode_time"
STATUS_PATH = OUTPUT_ROOT / "bench_status.txt"
LOG_PATH = OUTPUT_ROOT / "progress.log"

# ---------------------------------------------------------------------------
# Order 028 の計測条件（ex004 の Phase 2 と同じ）
# - 200 bit，NECST デコーダ 200→500→500→784，LDPC n200_m100_s1，prprp 最大 50 反復・早期停止
# - ε ∈ {0.0, ..., 0.5}，batch 1 と 100，各条件 10 回，1 回 10,000 ブロック
# - 受信語は ex004 の datasets/ex004_omniglot_decode_time/phase2/received（seed 0 + 1000 × 10ε）
# - NECST: ex005 の学習済み 18 モデル（ε と学習 seed）と，ex004 と同じ未学習（seed 0）
# - CPU スレッド 14（ex004 と同じ），CUBLAS_WORKSPACE_CONFIG は外す（ex004 の主結果と同じ）
# ---------------------------------------------------------------------------
BATCH_SIZES = ex004_benchmark.BATCH_SIZES
N_RUNS = ex004_benchmark.N_RUNS
BP_ITERATIONS = ex004_benchmark.BP_ITERATIONS
N_BLOCKS = int(ex004_benchmark.PHASE_SETTINGS[2]["n_blocks"])
CPU_THREADS = 14
PHASE1_RUNS = 2
PHASE1_EPS = 0.1
PHASE1_SEED = 0
DEVICES = ["CPU", "GPU"]


def _format_duration(seconds: float | None) -> str:
    """秒を時:分:秒にする．

    Args:
        seconds (float | None): 秒．None は未計測．

    Returns:
        str: ゼロ埋めの時:分:秒，または `計測中`．
    """
    if seconds is None:
        return "計測中"
    total = max(0, int(round(seconds)))
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def announce(message: str) -> None:
    """標準出力，状態ファイル，ログへ同じ 1 行を出す．

    Args:
        message (str): 進捗の 1 行．

    Returns:
        None
    """
    stamped = time.strftime("[%Y-%m-%d %H:%M:%S] ") + message
    print(stamped, flush=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text(stamped + "\n")
    with LOG_PATH.open("a") as handle:
        handle.write(stamped + "\n")


class Progress:
    """完了した計測単位の数，経過時間，推定残り時間を持つ．"""

    def __init__(self, phase: int, units: dict[str, int]) -> None:
        """初期化する．

        Args:
            phase (int): 1 または 2．
            units (dict[str, int]): 計測の種類ごとの単位数（1 単位は 1 回分の計測）．
        """
        self.phase = phase
        self.remaining = dict(units)
        self.total = sum(units.values())
        self.done = 0
        self.seconds: dict[str, list[float]] = {}
        self.t0 = time.perf_counter()
        self.conditions_done = 0

    def eta(self) -> float | None:
        """種類ごとの 1 単位の実時間から残りを見積もる．

        Returns:
            float | None: 残り秒．まだ測っていなければ None．
        """
        measured = [value for values in self.seconds.values() for value in values]
        if not measured:
            return None
        fallback = float(np.mean(measured))
        return float(sum(count * float(np.mean(self.seconds.get(kind, [fallback]))) for kind, count in self.remaining.items()))

    def update(self, kind: str, wall: float, label: str, status: str = "計測中") -> None:
        """1 単位の計測を終えたときに 1 行を出す．

        Args:
            kind (str): 計測の種類．
            wall (float): この単位の実時間．
            label (str): Phase，ε，seed，計測対象，batch，測定番号などの説明．
            status (str): 実行状態．

        Returns:
            None
        """
        self.done += 1
        self.remaining[kind] -= 1
        self.seconds.setdefault(kind, []).append(wall)
        announce(
            f"状態={status} Phase {self.phase} {label} 完了条件 {self.conditions_done} "
            f"全体 {self.done}/{self.total} ({self.done / self.total * 100:.1f}%) "
            f"経過 {_format_duration(time.perf_counter() - self.t0)} 残り {_format_duration(self.eta())}"
        )


def load_received(eps: float) -> dict[str, Any]:
    """ex004 の Phase 2 で作った受信語を読む．無ければ作らずに例外にする．

    Args:
        eps (float): ビット反転確率．

    Returns:
        dict[str, Any]: messages，codewords，received，path，z_cpu (10000, 200)，z_gpu，seed．
    """
    seed = ex004_benchmark.DATA_SEED + int(round(eps * 10)) * 1000
    work_dir = EX004_DATASET / "phase2" / "received"
    tag = f"n200_eps{eps:.1f}_b{N_BLOCKS}_s{seed}"
    for suffix in (".rec", ".npz"):
        if not (work_dir / f"{tag}{suffix}").is_file():
            raise FileNotFoundError(f"ex004 の受信語がありません: {work_dir / (tag + suffix)}")
    data = ex004_ldpc_bench.make_received(load_code(), eps, N_BLOCKS, seed=seed, work_dir=work_dir)
    data["seed"] = seed
    data["z_cpu"] = torch.from_numpy(data["received"].astype(np.float32))
    if torch.cuda.is_available():
        data["z_gpu"] = data["z_cpu"].cuda()
    return data


def load_code() -> dict[str, Any]:
    """ex004 の 200 bit 符号を返す．無ければ作らずに例外にする．

    Returns:
        dict[str, Any]: pchk，gen，検査数，符号長，情報長，seed．
    """
    code_dir = EX004_DATASET / "ldpc"
    for name in ("n200_m100_s1.pchk", "n200_m100_s1.gen"):
        if not (code_dir / name).is_file():
            raise FileNotFoundError(f"ex004 の LDPC 符号がありません: {code_dir / name}")
    return ex004_ldpc_bench.prepare_code(200, 100, seed=1, work_dir=code_dir)


def ex004_decoded(eps: float, batch: int) -> np.ndarray:
    """ex004 の LDPC_EARLY50 が最後の計測回に出力した復号語を読む．

    Args:
        eps (float): ビット反転確率．
        batch (int): バッチサイズ．

    Returns:
        np.ndarray: 形状 (10000, 200) の 0/1．
    """
    path = EX004_OUTPUT / "LDPC_EARLY50" / f"bs{batch}_eps{eps:.1f}" / "0" / "work" / "decoded.txt"
    return ex004_ldpc_bench.EX003_LDPC.read_blocks(path, 200)


def harness_info() -> dict[str, Any]:
    """ex004 で作った LDPC 計測プログラムの場所とハッシュを返す．ビルドはしない．

    Returns:
        dict[str, Any]: 実行ファイル，ソース，SHA-256．
    """
    harness = Path(ex004_ldpc_bench.HARNESS)
    source = ex004_ldpc_bench.HERE / "ldpc_time.c"
    if not harness.is_file():
        raise FileNotFoundError(f"ex004 の計測プログラムがありません: {harness}")
    return {
        "harness": str(harness.relative_to(ROOT)),
        "harness_sha256": sha256_file(harness),
        "source": str(source.relative_to(ROOT)),
        "source_sha256": sha256_file(source),
        "harness_newer_than_source": harness.stat().st_mtime >= source.stat().st_mtime,
    }


def runtime_state() -> dict[str, Any]:
    """計測時点の決定論的設定と cuBLAS の環境変数を返す．

    Returns:
        dict[str, Any]: deterministic_algorithms，cublas_workspace_config，スレッド数．
    """
    return {
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "torch_threads": torch.get_num_threads(),
    }


def _assert_runtime() -> None:
    """ex004 の主結果と同じ実行設定のままかを確かめる．

    Returns:
        None
    """
    state = runtime_state()
    if state["deterministic_algorithms"] or state["cublas_workspace_config"] is not None:
        raise RuntimeError(f"計測時の設定が ex004 の主結果と異なります: {state}")


def measure_necst(decoder: torch.nn.Module, data: dict[str, Any], device: str, batch: int) -> dict[str, Any]:
    """ex004 の計測関数で NECST デコーダの forward だけを 1 回分測る．

    Args:
        decoder (torch.nn.Module): 対象デバイス上のデコーダ．
        data (dict[str, Any]): `load_received` の戻り値．
        device (str): `CPU` または `GPU`．
        batch (int): バッチサイズ．

    Returns:
        dict[str, Any]: total_ns，first_call_ns，threads または wall_ns，loadavg．
    """
    _assert_runtime()
    if device == "CPU":
        out = ex004_benchmark.time_necst_cpu(decoder, data["z_cpu"], batch, CPU_THREADS)
        record = {"total_ns": int(out["total_ns"]), "first_call_ns": int(out["first_call_ns"]), "threads": int(out["threads"])}
    else:
        out = ex004_benchmark.time_necst_gpu(decoder, data["z_gpu"], batch)
        record = {"total_ns": int(out["total_ns"]), "first_call_ns": int(out["first_call_ns"]), "wall_ns": int(out["wall_ns"])}
    record["loadavg_1min"] = os.getloadavg()[0]
    return record


def measure_ldpc(code: dict[str, Any], data: dict[str, Any], eps: float, batch: int, work_dir: Path, reference: np.ndarray) -> dict[str, Any]:
    """ex004 の C 計測プログラムで LDPC（最大 50 反復，早期停止）を 1 回分測る．

    Args:
        code (dict[str, Any]): 符号．
        data (dict[str, Any]): `load_received` の戻り値．
        eps (float): ε．0 もそのまま渡し，実際の BP を通す．
        batch (int): 1 回の計測区間で復号するブロック数．
        work_dir (Path): 出力の置き場．
        reference (np.ndarray): ex004 の復号語 (10000, 200)．

    Returns:
        dict[str, Any]: total_ns，反復回数の統計，検査成立率，ex004 との一致．
    """
    out = ex004_ldpc_bench.run_harness(
        code,
        data["path"],
        eps,
        BP_ITERATIONS,
        batch=batch,
        warmup=ex004_benchmark.LDPC_WARMUP_BLOCKS,
        work_dir=work_dir,
    )
    decoded = np.asarray(out["decoded"])
    return {
        "total_ns": int(out["total_ns"]),
        "process_wall_ns": int(out["process_wall_ns"]),
        "mean_iterations": float(out["iterations"].mean()),
        "max_iterations_seen": int(out["iterations"].max()),
        "n_zero_iteration_blocks": int(np.sum(out["iterations"] == 0)),
        "valid_rate": float(out["valid"].mean()),
        "codeword_bit_error_rate": float(np.mean(decoded != data["codewords"])),
        "decoded_equal_ex004": bool(np.array_equal(decoded, reference)),
        "iterations_histogram": np.bincount(out["iterations"], minlength=BP_ITERATIONS + 1).tolist(),
        "loadavg_1min": os.getloadavg()[0],
    }


def summarize(records: list[dict[str, Any]], batch: int) -> dict[str, float]:
    """10 回の合計時間から平均と標本標準偏差を作る（ex004 の `_summary_line` と同じ）．

    Args:
        records (list[dict[str, Any]]): 各回の記録．
        batch (int): バッチサイズ．

    Returns:
        dict[str, float]: 合計，1 ブロック，1 呼び出しの平均，標準偏差，中央値，CV．
    """
    times = np.asarray([item["total_ns"] for item in records], dtype=np.float64) * 1e-9
    return ex004_benchmark._summary_line(times, N_BLOCKS, N_BLOCKS // batch)


def _necst_dir(root: Path, device: str, trained: bool, batch: int, eps: float, seed: int) -> Path:
    """NECST の 1 条件の保存先を返す．

    Args:
        root (Path): 出力ルート．
        device (str): `CPU` または `GPU`．
        trained (bool): 学習済みなら True．
        batch (int): バッチサイズ．
        eps (float): ε．
        seed (int): 学習 seed，未学習なら初期化 seed．

    Returns:
        Path: `NECST_{CPU,GPU}[_UNTRAINED]/bs{batch}_eps{ε}/{seed}`．
    """
    method = f"NECST_{device}" + ("" if trained else "_UNTRAINED")
    return root / method / f"bs{batch}_eps{eps:.1f}" / str(seed)


def _write_timing(target: Path, meta: dict[str, Any], records: list[dict[str, Any]], batch: int) -> None:
    """1 条件の 10 回の記録と要約を `timing.json` に保存する．

    Args:
        target (Path): 保存先ディレクトリ．
        meta (dict[str, Any]): 条件．
        records (list[dict[str, Any]]): 各回の記録．
        batch (int): バッチサイズ．

    Returns:
        None
    """
    target.mkdir(parents=True, exist_ok=True)
    result = {
        **meta,
        "batch_size": batch,
        "n_bits": 200,
        "n_runs": len(records),
        "n_blocks_per_run": N_BLOCKS,
        "n_calls_per_run": N_BLOCKS // batch,
        "necst_warmup_calls": ex004_benchmark.NECST_WARMUP_CALLS,
        "ldpc_warmup_blocks": ex004_benchmark.LDPC_WARMUP_BLOCKS,
        "bp_iterations": BP_ITERATIONS,
        "runs": records,
        **summarize(records, batch),
    }
    (target / "timing.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))


def run_necst_group(
    root: Path,
    decoders: dict[str, dict[str, torch.nn.Module]],
    data: dict[str, Any],
    device: str,
    batch: int,
    eps: float,
    seeds: list[int],
    n_runs: int,
    progress: Progress,
) -> None:
    """1 つの（デバイス，batch，ε）について，未学習と学習済みのデコーダを測定回ごとに交互に測る．

    同じ測定番号の中で全デコーダを続けて測るため，計算機の負荷の時間変化は全デコーダにほぼ等しく掛かる．
    測定番号ごとに順序を 1 つずつ巡回させ（1 回目は 未学習 → seed 0 → …，2 回目は seed 0 → … → 未学習），
    測る順番による偏りが特定のデコーダに偏らないようにする．

    Args:
        root (Path): 出力ルート．
        decoders (dict[str, dict[str, torch.nn.Module]]): デバイスごとのデコーダ．
        data (dict[str, Any]): 受信語．
        device (str): `CPU` または `GPU`．
        batch (int): バッチサイズ．
        eps (float): ε．
        seeds (list[int]): 学習 seed．
        n_runs (int): 測定回数．
        progress (Progress): 進捗．

    Returns:
        None
    """
    entries = [("untrained", False, UNTRAINED_SEED)] + [(f"eps{eps:.1f}_s{seed}", True, seed) for seed in seeds]
    targets = {key: _necst_dir(root, device, trained, batch, eps, seed) for key, trained, seed in entries}
    if all((path / "timing.json").is_file() for path in targets.values()):
        progress.conditions_done += len(entries)
        for _ in range(n_runs):
            progress.update("NECST_" + device, 0.0, f"{device} batch={batch} ε={eps:.1f} 完了済み", "スキップ")
        return
    records: dict[str, list[dict[str, Any]]] = {key: [] for key, _, _ in entries}
    for run in range(1, n_runs + 1):
        wall0 = time.perf_counter()
        shift = (run - 1) % len(entries)
        order = entries[shift:] + entries[:shift]
        for position, (key, _, _) in enumerate(order):
            record = measure_necst(decoders[device][key], data, device, batch)
            record["run"] = run
            record["order_in_run"] = position
            records[key].append(record)
        means = {key: np.mean([item["total_ns"] for item in values]) * 1e-9 / N_BLOCKS for key, values in records.items()}
        text = " ".join(f"{key.split('_')[-1]}={value:.2e}" for key, value in means.items())
        progress.update(
            "NECST_" + device,
            time.perf_counter() - wall0,
            f"計測対象=NECST {device} ε={eps:.1f} seed=未学習,{','.join(map(str, seeds))} batch={batch} 測定 {run}/{n_runs} s/block[{text}]",
        )
    for key, trained, seed in entries:
        meta = {
            "method": f"NECST_{device}" + ("" if trained else "_UNTRAINED"),
            "eps": eps,
            "model_eps": eps if trained else None,
            "seed": seed,
            "weights": "trained_ex005_best_model" if trained else "untrained_glorot_seed0",
            "received_seed": data["seed"],
            "cpu_threads": CPU_THREADS if device == "CPU" else None,
        }
        _write_timing(targets[key], meta, records[key], batch)
    progress.conditions_done += len(entries)


def run_ldpc_condition(root: Path, code: dict[str, Any], data: dict[str, Any], eps: float, batch: int, n_runs: int, progress: Progress) -> None:
    """LDPC の 1 条件を n_runs 回測る．LDPC は学習 seed に依存しないため 1 系列だけ測る．

    Args:
        root (Path): 出力ルート．
        code (dict[str, Any]): 符号．
        data (dict[str, Any]): 受信語．
        eps (float): ε．
        batch (int): バッチサイズ．
        n_runs (int): 測定回数．
        progress (Progress): 進捗．

    Returns:
        None
    """
    target = root / "LDPC_EARLY50" / f"bs{batch}_eps{eps:.1f}" / "0"
    if (target / "timing.json").is_file():
        progress.conditions_done += 1
        for _ in range(n_runs):
            progress.update("LDPC", 0.0, f"LDPC batch={batch} ε={eps:.1f} 完了済み", "スキップ")
        return
    reference = ex004_decoded(eps, batch)
    records = []
    for run in range(1, n_runs + 1):
        wall0 = time.perf_counter()
        record = measure_ldpc(code, data, eps, batch, target / "work", reference)
        record["run"] = run
        records.append(record)
        mean = np.mean([item["total_ns"] for item in records]) * 1e-9 / N_BLOCKS
        progress.update(
            "LDPC",
            time.perf_counter() - wall0,
            f"計測対象=LDPC ε={eps:.1f} batch={batch} 測定 {run}/{n_runs} 平均={mean:.3e}s/block "
            f"反復={record['mean_iterations']:.2f} ex004一致={record['decoded_equal_ex004']}",
        )
        if not record["decoded_equal_ex004"]:
            raise RuntimeError(f"LDPC の復号結果が ex004 と一致しません: ε={eps}, batch={batch}")
    meta = {"method": "LDPC_EARLY50", "eps": eps, "seed": None, "received_seed": data["seed"], "max_iterations": BP_ITERATIONS, "early_stop": True}
    _write_timing(target, meta, records, batch)
    progress.conditions_done += 1


def prepare(seeds: list[int]) -> dict[str, Any]:
    """デコーダを読み，ex004 と同じ実行設定にし，GPU へ置く．

    `set_seed` は `CUBLAS_WORKSPACE_CONFIG` を設定するため，すべての読み込みを終えてから
    cuBLAS を初めて使う前に ex004 の `configure_runtime(False)` を適用する．

    Args:
        seeds (list[int]): 読み込む学習 seed．

    Returns:
        dict[str, Any]: decoders（デバイスごと），runtime，code．
    """
    loaded = load_all_decoders()
    keep = {"untrained"} | {f"eps{eps:.1f}_s{seed}" for eps in NOISE_LEVELS for seed in seeds}
    cpu = {key: value for key, value in loaded.items() if key in keep}
    runtime = ex004_benchmark.configure_runtime(False)
    torch.set_num_threads(CPU_THREADS)
    decoders = {"CPU": cpu}
    if torch.cuda.is_available():
        gpu = {}
        for key, module in cpu.items():
            replica = type(module)(200)
            replica.load_state_dict(module.state_dict())
            gpu[key] = replica.eval().cuda()
        decoders["GPU"] = gpu
    _assert_runtime()
    return {"decoders": decoders, "runtime": runtime, "code": load_code()}


def write_conditions(root: Path, phase: int, ctx: dict[str, Any]) -> None:
    """計測条件と計測環境を保存する．

    Args:
        root (Path): 保存先．
        phase (int): 1 または 2．
        ctx (dict[str, Any]): `prepare` の戻り値．

    Returns:
        None
    """
    meta = {
        "phase": phase,
        "runtime_after_configure": ctx["runtime"],
        "runtime_state": runtime_state(),
        "environment": ex004_benchmark.environment(),
        "loadavg_at_start": os.getloadavg(),
        "harness": harness_info(),
        "code": {key: str(value) for key, value in ctx["code"].items()},
        "code_structure": ex004_ldpc_bench.code_structure(ctx["code"]),
        "code_sha256": {"pchk": sha256_file(Path(ctx["code"]["pchk"])), "gen": sha256_file(Path(ctx["code"]["gen"]))},
        "n_runs": N_RUNS if phase == 2 else PHASE1_RUNS,
        "n_blocks_per_run": N_BLOCKS,
        "batch_sizes": BATCH_SIZES,
        "cpu_threads": CPU_THREADS,
        "ex004_default_threads": ex004_benchmark.DEFAULT_THREADS,
        "necst_warmup_calls": ex004_benchmark.NECST_WARMUP_CALLS,
        "ldpc_warmup_blocks": ex004_benchmark.LDPC_WARMUP_BLOCKS,
        "bp_iterations": BP_ITERATIONS,
        "measurement_order": "（デバイス，batch，ε）ごとに，測定番号 1〜10 の各回で全デコーダを続けて測る．順序は 未学習，seed 0，seed 1，seed 2 を測定番号ごとに 1 つずつ巡回させる",
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / f"phase{phase}_conditions.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))


def verify_ldpc_against_ex004(ctx: dict[str, Any]) -> dict[str, Any]:
    """全 ε と batch について，計測プログラムの復号語と反復回数が ex004 と一致するかを調べる．

    Args:
        ctx (dict[str, Any]): `prepare` の戻り値．

    Returns:
        dict[str, Any]: 条件ごとの一致結果．
    """
    rows = []
    for eps, batch in itertools.product(NOISE_LEVELS, BATCH_SIZES):
        data = load_received(eps)
        out = ex004_ldpc_bench.run_harness(ctx["code"], data["path"], eps, BP_ITERATIONS, batch=batch, warmup=0, work_dir=PHASE1_ROOT / "ldpc_check" / f"bs{batch}_eps{eps:.1f}")
        reference = json.loads((EX004_OUTPUT / "LDPC_EARLY50" / f"bs{batch}_eps{eps:.1f}" / "0" / "timing.json").read_text())
        rows.append(
            {
                "eps": eps,
                "batch": batch,
                "decoded_equal_ex004": bool(np.array_equal(np.asarray(out["decoded"]), ex004_decoded(eps, batch))),
                "mean_iterations": float(out["iterations"].mean()),
                "ex004_mean_iterations": float(reference["runs"][-1]["mean_iterations"]),
                "valid_rate": float(out["valid"].mean()),
                "ex004_valid_rate": float(reference["runs"][-1]["valid_rate"]),
                "n_zero_iteration_blocks": int(np.sum(out["iterations"] == 0)),
            }
        )
        announce(f"検証 Phase 1 LDPC ε={eps:.1f} batch={batch} ex004一致={rows[-1]['decoded_equal_ex004']} 反復={rows[-1]['mean_iterations']:.2f}")
    ok = all(row["decoded_equal_ex004"] and row["mean_iterations"] == row["ex004_mean_iterations"] for row in rows)
    return {"all_equal": bool(ok), "rows": rows}


def run_phase1() -> None:
    """Phase 1 を実行する．

    1. 別プロセスで 18 個のチェックポイントを検証する（GPU の forward を含むため，計測プロセスと分ける）．
    2. デコーダを読み，ex004 と同じ実行設定にする．
    3. LDPC の復号結果を ex004 と照合する．
    4. ε = 0.1，seed 0 と未学習で，CPU と GPU，batch 1 と 100 を 2 回ずつ測る．

    Returns:
        None
    """
    announce("開始 Phase 1 チェックポイントの検証（別プロセス）")
    check = subprocess.run([sys.executable, str(HERE / "model.py")], capture_output=True, text=True, check=False)
    announce(f"検証 Phase 1 チェックポイント {check.stdout.strip()}")
    if check.returncode != 0:
        announce(f"エラー Phase 1 チェックポイントの検証に失敗しました: {check.stderr[-2000:]}")
        raise SystemExit(1)
    ctx = prepare([PHASE1_SEED])
    write_conditions(PHASE1_ROOT, 1, ctx)
    verification = verify_ldpc_against_ex004(ctx)
    (PHASE1_ROOT / "ldpc_check.json").write_text(json.dumps(verification, indent=2, ensure_ascii=False))
    if not verification["all_equal"]:
        announce("エラー Phase 1 LDPC の復号結果が ex004 と一致しません")
        raise SystemExit(1)
    data = load_received(PHASE1_EPS)
    devices = [device for device in DEVICES if device in ctx["decoders"]]
    units = {f"NECST_{device}": PHASE1_RUNS * len(BATCH_SIZES) for device in devices}
    units["LDPC"] = PHASE1_RUNS * len(BATCH_SIZES)
    progress = Progress(1, units)
    for device, batch in itertools.product(devices, BATCH_SIZES):
        run_necst_group(PHASE1_ROOT, ctx["decoders"], data, device, batch, PHASE1_EPS, [PHASE1_SEED], PHASE1_RUNS, progress)
    for batch in BATCH_SIZES:
        run_ldpc_condition(PHASE1_ROOT, ctx["code"], data, PHASE1_EPS, batch, PHASE1_RUNS, progress)
    (PHASE1_ROOT / "runtime_at_end.json").write_text(json.dumps(runtime_state(), indent=2))
    announce(f"完了 Phase 1 経過 {_format_duration(time.perf_counter() - progress.t0)}")


def run_phase2() -> None:
    """Phase 2 を実行する．完了済みの条件は飛ばす．

    Returns:
        None
    """
    announce("開始 Phase 2 全条件の復号時間の計測")
    ctx = prepare(SEEDS)
    write_conditions(OUTPUT_ROOT, 2, ctx)
    devices = [device for device in DEVICES if device in ctx["decoders"]]
    n_groups = len(BATCH_SIZES) * len(NOISE_LEVELS)
    units = {f"NECST_{device}": N_RUNS * n_groups for device in devices}
    units["LDPC"] = N_RUNS * n_groups
    progress = Progress(2, units)
    received = {eps: load_received(eps) for eps in NOISE_LEVELS}
    for device, batch, eps in itertools.product(devices, BATCH_SIZES, NOISE_LEVELS):
        run_necst_group(OUTPUT_ROOT, ctx["decoders"], received[eps], device, batch, eps, SEEDS, N_RUNS, progress)
    for batch, eps in itertools.product(BATCH_SIZES, NOISE_LEVELS):
        run_ldpc_condition(OUTPUT_ROOT, ctx["code"], received[eps], eps, batch, N_RUNS, progress)
    (OUTPUT_ROOT / "runtime_at_end.json").write_text(json.dumps(runtime_state(), indent=2))
    announce(f"完了 Phase 2 全 {progress.conditions_done} 条件 経過 {_format_duration(time.perf_counter() - progress.t0)}")


def main() -> None:
    """指定した Phase を実行する．

    Returns:
        None
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=int, choices=[1, 2], required=True)
    args = parser.parse_args()
    try:
        run_phase1() if args.phase == 1 else run_phase2()
    except Exception as exc:
        announce(f"状態=エラー Phase {args.phase} {type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
