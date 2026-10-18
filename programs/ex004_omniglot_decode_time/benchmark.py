"""NECST デコーダと LDPC の belief propagation の復号時間を測る．

Phase 1 は Binary MNIST の 100 bit で計測方法を確かめる．Figure 3（右）には使わない．
Phase 2 は Omniglot 条件の 200 bit で，ε ごとに NECST CPU，NECST GPU，LDPC を測る．

    python -u programs/ex004_omniglot_decode_time/benchmark.py --phase 1
    python -u programs/ex004_omniglot_decode_time/benchmark.py --phase 2
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ldpc_bench  # noqa: E402
from model import load_model  # noqa: E402

ROOT = HERE.parents[1]
OUTPUT_ROOT = ROOT / "outputs" / "ex004_omniglot_decode_time"
DATASET_DIR = ROOT / "datasets" / "ex004_omniglot_decode_time"
STATUS_PATH = OUTPUT_ROOT / "bench_status.txt"
LOG_PATH = OUTPUT_ROOT / "progress.log"

# ---------------------------------------------------------------------------
# Order 025 の計測条件
# - Phase 1: Binary MNIST 100 bit（ex003 の NECST 重みと n100_m50_s1 符号），計測方法の検証だけ
# - Phase 2: Omniglot 条件 200 bit，NECST デコーダ 200→500→500→784，LDPC n=200，k=100，50 反復
# - ε ∈ {0.0, 0.1, 0.2, 0.3, 0.4, 0.5}，batch size 1 と 100，各条件 10 回
# - 1 回の計測で 10,000 ブロックを復号する（Phase 1 は 2,000）．NECST と LDPC で同じ受信語を使う
# - Omniglot の学習済み重みは無いので，Phase 2 の NECST は未学習の重みで測る
# ---------------------------------------------------------------------------
NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
BATCH_SIZES = [1, 100]
N_RUNS = 10
BP_ITERATIONS = 50
NECST_WARMUP_CALLS = 100
LDPC_WARMUP_BLOCKS = 1000
DATA_SEED = 0
MODEL_SEED = 0
PHASE_SETTINGS = {
    1: {
        "n_bits": 100,
        "n_source": 50,
        "noise_levels": [0.0, 0.1, 0.5],
        "n_blocks": 2000,
        "root": OUTPUT_ROOT / "phase1",
        "trained_weight": ROOT / "outputs" / "ex003_binary_mnist_figure3" / "NECST" / "eps0.1" / "0" / "best_model.pth",
        "code_dir": ROOT / "datasets" / "ex003_binary_mnist_figure3" / "ldpc",
    },
    2: {
        "n_bits": 200,
        "n_source": 100,
        "noise_levels": NOISE_LEVELS,
        "n_blocks": 10000,
        "root": OUTPUT_ROOT,
        "trained_weight": None,
        "code_dir": DATASET_DIR / "ldpc",
    },
}
DEFAULT_THREADS = torch.get_num_threads()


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
    """統合ターミナル，状態ファイル，ログへ同じ 1 行を出す．

    Args:
        message (str): 進捗の 1 行．

    Returns:
        None
    """
    tqdm.write(message, file=sys.stdout)
    sys.stdout.flush()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text(message + "\n")
    with LOG_PATH.open("a") as handle:
        handle.write(time.strftime("%Y-%m-%dT%H:%M:%S ") + message + "\n")


class Progress:
    """全計測回の進捗と推定残り時間を持つ．"""

    def __init__(self, phase: int, jobs: list[dict[str, Any]]) -> None:
        """初期化する．

        Args:
            phase (int): 1 または 2．
            jobs (list[dict[str, Any]]): 実行する条件．
        """
        self.phase = phase
        self.remaining = {job["method"]: 0 for job in jobs}
        for job in jobs:
            self.remaining[job["method"]] += N_RUNS
        self.total = sum(self.remaining.values())
        self.done = 0
        self.seconds: dict[str, list[float]] = {}
        self.t0 = time.perf_counter()
        self.bar = tqdm(total=self.total, leave=False, dynamic_ncols=True, file=sys.stdout, mininterval=0.5)

    def eta(self) -> float | None:
        """手法ごとの 1 回あたりの実時間から残りを見積もる．

        Returns:
            float | None: 残り秒．まだ 1 回も測っていなければ None．
        """
        measured = [value for values in self.seconds.values() for value in values]
        if not measured:
            return None
        fallback = float(np.mean(measured))
        return float(sum(count * float(np.mean(self.seconds.get(method, [fallback]))) for method, count in self.remaining.items()))

    def update(self, job: dict[str, Any], run: int, wall: float, blocks: int, mean_block_s: float, status: str) -> None:
        """1 回の計測を終えたときに表示を更新する．

        Args:
            job (dict[str, Any]): 条件．
            run (int): 測定番号．1 始まり．
            wall (float): この回の実時間（受信語の読み込みなどを含む）．
            blocks (int): この条件で計測済みのブロック数．
            mean_block_s (float): ここまでの 1 ブロックあたり平均時間．
            status (str): `計測中` または `完了`．

        Returns:
            None
        """
        self.done += 1
        self.remaining[job["method"]] -= 1
        self.seconds.setdefault(job["method"], []).append(wall)
        self.bar.update(1)
        self.bar.set_postfix(status=status, method=job["method"], eps=job["eps"], B=job["batch"], refresh=False)
        announce(self.line(job, run, blocks, mean_block_s, status))

    def line(self, job: dict[str, Any], run: int, blocks: int, mean_block_s: float | None, status: str) -> str:
        """ターミナルの 1 行を作る．

        Args:
            job (dict[str, Any]): 条件．
            run (int): 測定番号．
            blocks (int): 計測済みブロック数．
            mean_block_s (float | None): 平均時間．
            status (str): 実行状態．

        Returns:
            str: 進捗の 1 行．
        """
        mean_text = f"{mean_block_s:.3e}s/block" if mean_block_s is not None else "なし"
        return (
            f"{status} Phase {self.phase} {job['method']} ε={job['eps']:.1f} batch={job['batch']} "
            f"run {run}/{N_RUNS} blocks={blocks} 平均={mean_text} "
            f"全体 {self.done}/{self.total} ({self.done / self.total * 100:.1f}%) "
            f"経過 {_format_duration(time.perf_counter() - self.t0)} ETA {_format_duration(self.eta())}"
        )

    def skip(self, job: dict[str, Any]) -> None:
        """完了済みの条件を飛ばす．

        Args:
            job (dict[str, Any]): 条件．

        Returns:
            None
        """
        self.done += N_RUNS
        self.remaining[job["method"]] -= N_RUNS
        self.bar.update(N_RUNS)
        announce(self.line(job, N_RUNS, 0, None, "完了") + " スキップ")


def environment() -> dict[str, Any]:
    """計測した計算機とライブラリの情報を集める．

    Returns:
        dict[str, Any]: CPU，GPU，PyTorch，CUDA，コンパイラ，スレッド数など．
    """
    cpu = ""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "torch_default_threads": DEFAULT_THREADS,
        "torch_interop_threads": torch.get_num_interop_threads(),
        "mkldnn": bool(torch.backends.mkldnn.is_available()),
        "torch_parallel_info": torch.__config__.parallel_info(),
        "execution": "PyTorch eager，float32，model.eval()，torch.inference_mode()，torch.compile なし",
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cuda_available": bool(torch.cuda.is_available()),
        "compiler": ldpc_bench.compiler_version(),
    }
    if torch.cuda.is_available():
        info["cuda_runtime"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
        info["gpu"] = torch.cuda.get_device_name(0)
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        info["nvidia_smi"] = smi.stdout.strip()
    return info


def _batches(z: torch.Tensor, batch: int) -> list[torch.Tensor]:
    """入力を batch ごとの連続な塊へ分ける．

    Args:
        z (torch.Tensor): 形状 (n_blocks, n_bits)．
        batch (int): バッチサイズ．

    Returns:
        list[torch.Tensor]: 形状 (batch, n_bits) のテンソル列．
    """
    return [z[start : start + batch].contiguous() for start in range(0, z.shape[0], batch)]


def time_necst_cpu(decoder: torch.nn.Module, z: torch.Tensor, batch: int, threads: int) -> dict[str, Any]:
    """CPU でデコーダの forward だけを測る．

    Args:
        decoder (torch.nn.Module): CPU 上のデコーダ．
        z (torch.Tensor): 形状 (n_blocks, n_bits) の受信ビット．
        batch (int): バッチサイズ．
        threads (int): `torch.set_num_threads` に渡す数．

    Returns:
        dict[str, Any]: total_ns，call_ns，first_call_ns，threads．
    """
    torch.set_num_threads(threads)
    chunks = _batches(z, batch)
    decoder.eval()
    with torch.inference_mode():
        t0 = time.perf_counter_ns()
        decoder(chunks[0])
        first = time.perf_counter_ns() - t0
        for index in range(NECST_WARMUP_CALLS):
            decoder(chunks[index % len(chunks)])
        call_ns = np.empty(len(chunks), dtype=np.int64)
        for index, chunk in enumerate(chunks):
            start = time.perf_counter_ns()
            decoder(chunk)
            call_ns[index] = time.perf_counter_ns() - start
    return {"total_ns": int(call_ns.sum()), "call_ns": call_ns, "first_call_ns": int(first), "threads": torch.get_num_threads()}


def time_necst_gpu(decoder: torch.nn.Module, z: torch.Tensor, batch: int) -> dict[str, Any]:
    """GPU 上の入力に対するデコーダの計算だけを CUDA イベントで測る．

    Args:
        decoder (torch.nn.Module): GPU 上のデコーダ．
        z (torch.Tensor): GPU 上の受信ビット，形状 (n_blocks, n_bits)．
        batch (int): バッチサイズ．

    Returns:
        dict[str, Any]: total_ns（CUDA イベント），wall_ns（同期つき実時間），first_call_ns．
    """
    chunks = _batches(z, batch)
    with torch.inference_mode():
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        decoder(chunks[0])
        torch.cuda.synchronize()
        first = time.perf_counter_ns() - t0
        for index in range(NECST_WARMUP_CALLS):
            decoder(chunks[index % len(chunks)])
        torch.cuda.synchronize()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        wall0 = time.perf_counter_ns()
        start_event.record()
        for chunk in chunks:
            decoder(chunk)
        end_event.record()
        torch.cuda.synchronize()
        wall = time.perf_counter_ns() - wall0
    total_ns = int(round(start_event.elapsed_time(end_event) * 1e6))
    return {"total_ns": total_ns, "wall_ns": int(wall), "first_call_ns": int(first)}


def time_necst_gpu_transfer(decoder: torch.nn.Module, z_cpu: torch.Tensor, batch: int) -> dict[str, Any]:
    """CPU にある入力を GPU へ送り，復号し，ロジットを CPU へ戻すまでを測る．

    Args:
        decoder (torch.nn.Module): GPU 上のデコーダ．
        z_cpu (torch.Tensor): CPU 上の受信ビット（ページロックなし），形状 (n_blocks, n_bits)．
        batch (int): バッチサイズ．

    Returns:
        dict[str, Any]: total_ns，call_ns，first_call_ns．
    """
    chunks = _batches(z_cpu, batch)
    device = torch.device("cuda")
    with torch.inference_mode():
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        decoder(chunks[0].to(device)).to("cpu")
        first = time.perf_counter_ns() - t0
        for index in range(NECST_WARMUP_CALLS):
            decoder(chunks[index % len(chunks)].to(device)).to("cpu")
        torch.cuda.synchronize()
        call_ns = np.empty(len(chunks), dtype=np.int64)
        for index, chunk in enumerate(chunks):
            start = time.perf_counter_ns()
            decoder(chunk.to(device)).to("cpu")
            call_ns[index] = time.perf_counter_ns() - start
    return {"total_ns": int(call_ns.sum()), "call_ns": call_ns, "first_call_ns": int(first)}


def build_jobs(phase: int, deterministic: bool = False) -> list[dict[str, Any]]:
    """計測する条件を並べる．

    Args:
        phase (int): 1 または 2．
        deterministic (bool): True なら決定論的設定の GPU だけを `_DET` 付きで測る．

    Returns:
        list[dict[str, Any]]: method，eps，batch，target_dir を持つ条件．
    """
    setting = PHASE_SETTINGS[phase]
    if deterministic:
        methods = ["NECST_GPU", "NECST_GPU_TRANSFER"] if torch.cuda.is_available() else []
    else:
        methods = ["LDPC_EARLY50", "LDPC_FIXED50", "NECST_CPU", "NECST_CPU_1T"]
        if torch.cuda.is_available():
            methods += ["NECST_GPU", "NECST_GPU_TRANSFER"]
        if phase == 1:
            methods += ["NECST_CPU_UNTRAINED", "LDPC_PROCESS"]
    jobs = []
    for method, eps, batch in itertools.product(methods, setting["noise_levels"], BATCH_SIZES):
        if method == "LDPC_PROCESS" and (eps <= 0.0 or batch != 100):
            continue
        name = method + ("_DET" if deterministic else "")
        target = Path(setting["root"]) / name / f"bs{batch}_eps{eps:.1f}" / str(DATA_SEED)
        jobs.append({"method": name, "eps": float(eps), "batch": int(batch), "target_dir": target})
    return jobs


def configure_runtime(deterministic: bool) -> dict[str, Any]:
    """計測時の PyTorch の実行方式を決める．

    `set_seed` は学習の再現性のために `CUBLAS_WORKSPACE_CONFIG=:4096:8` と決定論的アルゴリズムを有効にする．
    この環境では前者だけで GPU の線形層が約 5 倍遅くなるため，既定では cuBLAS を初めて使う前に両方を外す．

    Args:
        deterministic (bool): True なら `set_seed` の設定を残す．

    Returns:
        dict[str, Any]: 適用後の設定．
    """
    if not deterministic:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        torch.use_deterministic_algorithms(False)
    return {
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
    }


def _summary_line(times: np.ndarray, n_blocks: int, n_calls: int) -> dict[str, float]:
    """10 回の合計時間から平均と標本標準偏差を作る．

    Args:
        times (np.ndarray): 形状 (n_runs,) の秒．各回の合計時間．
        n_blocks (int): 1 回あたりのブロック数．
        n_calls (int): 1 回あたりの呼び出し数．

    Returns:
        dict[str, float]: 合計，1 ブロックあたり，1 呼び出しあたりの平均と標準偏差．
    """
    return {
        "total_mean_s": float(times.mean()),
        "total_std_s": float(times.std(ddof=1)),
        "per_block_mean_s": float(times.mean() / n_blocks),
        "per_block_std_s": float(times.std(ddof=1) / n_blocks),
        "per_call_mean_s": float(times.mean() / n_calls),
        "per_call_std_s": float(times.std(ddof=1) / n_calls),
        "per_block_median_s": float(np.median(times) / n_blocks),
        "cv": float(times.std(ddof=1) / times.mean()),
    }


class Context:
    """符号，受信語，デコーダをまとめて持つ．"""

    def __init__(self, phase: int) -> None:
        """符号を作り，計測プログラムをビルドし，デコーダを読む．

        Args:
            phase (int): 1 または 2．
        """
        setting = PHASE_SETTINGS[phase]
        self.phase = phase
        self.setting = setting
        self.build = ldpc_bench.build_harness()
        self.code = ldpc_bench.prepare_code(setting["n_bits"], setting["n_source"], seed=1, work_dir=setting["code_dir"])
        self.structure = ldpc_bench.code_structure(self.code)
        self.received: dict[float, dict[str, Any]] = {}
        weight = setting["trained_weight"]
        self.decoder_cpu = load_model(weight_path=str(weight) if weight else None, seed=MODEL_SEED, n_bits=setting["n_bits"])
        self.decoder_untrained = load_model(weight_path=None, seed=MODEL_SEED, n_bits=setting["n_bits"])
        self.decoder_gpu = None
        if torch.cuda.is_available():
            self.decoder_gpu = load_model(weight_path=str(weight) if weight else None, seed=MODEL_SEED, n_bits=setting["n_bits"]).cuda()

    def blocks(self, eps: float) -> dict[str, Any]:
        """ε の受信語を返す．全手法で同じブロックを使う．

        Args:
            eps (float): ビット反転確率．

        Returns:
            dict[str, Any]: `ldpc_bench.make_received` の戻り値に，NECST 用テンソルを加えたもの．
        """
        if eps not in self.received:
            data = ldpc_bench.make_received(
                self.code,
                eps,
                int(self.setting["n_blocks"]),
                seed=DATA_SEED + int(round(eps * 10)) * 1000,
                work_dir=DATASET_DIR / f"phase{self.phase}" / "received",
            )
            data["z_cpu"] = torch.from_numpy(data["received"].astype(np.float32))
            if torch.cuda.is_available():
                data["z_gpu"] = data["z_cpu"].cuda()
            self.received[eps] = data
        return self.received[eps]


def measure_once(ctx: Context, job: dict[str, Any], run: int) -> dict[str, Any]:
    """1 条件の 1 回分を測る．

    Args:
        ctx (Context): 符号とデコーダ．
        job (dict[str, Any]): 条件．
        run (int): 測定番号．1 始まり．

    Returns:
        dict[str, Any]: total_ns と，手法ごとの付随情報（反復回数など）．
    """
    method, eps, batch = job["method"].removesuffix("_DET"), job["eps"], job["batch"]
    data = ctx.blocks(eps)
    if method in ("LDPC_EARLY50", "LDPC_FIXED50"):
        max_iter = BP_ITERATIONS if method == "LDPC_EARLY50" else -BP_ITERATIONS
        out = ldpc_bench.run_harness(
            ctx.code,
            data["path"],
            eps,
            max_iter,
            batch=batch,
            warmup=LDPC_WARMUP_BLOCKS,
            work_dir=Path(job["target_dir"]) / "work",
        )
        info_bits = np.asarray(out["decoded"])
        return {
            "total_ns": int(out["total_ns"]),
            "process_wall_ns": int(out["process_wall_ns"]),
            "mean_iterations": float(out["iterations"].mean()),
            "max_iterations_seen": int(out["iterations"].max()),
            "valid_rate": float(out["valid"].mean()),
            "codeword_bit_error_rate": float(np.mean(info_bits != data["codewords"])),
            "iterations_histogram": np.bincount(out["iterations"], minlength=BP_ITERATIONS + 1).tolist(),
        }
    if method == "LDPC_PROCESS":
        out = ldpc_bench.run_neal_cli(ctx.code, data["received"], eps, BP_ITERATIONS, Path(job["target_dir"]) / "work")
        return {"total_ns": int(out["process_wall_ns"]), "note": "decode プロセスの起動，ファイル入出力，-t の表を含む"}
    if method in ("NECST_CPU", "NECST_CPU_1T", "NECST_CPU_UNTRAINED"):
        threads = 1 if method == "NECST_CPU_1T" else DEFAULT_THREADS
        decoder = ctx.decoder_untrained if method == "NECST_CPU_UNTRAINED" else ctx.decoder_cpu
        out = time_necst_cpu(decoder, data["z_cpu"], batch, threads)
        return {"total_ns": out["total_ns"], "first_call_ns": out["first_call_ns"], "threads": out["threads"]}
    if method == "NECST_GPU":
        out = time_necst_gpu(ctx.decoder_gpu, data["z_gpu"], batch)
        return {"total_ns": out["total_ns"], "wall_ns": out["wall_ns"], "first_call_ns": out["first_call_ns"]}
    if method == "NECST_GPU_TRANSFER":
        out = time_necst_gpu_transfer(ctx.decoder_gpu, data["z_cpu"], batch)
        return {"total_ns": out["total_ns"], "first_call_ns": out["first_call_ns"]}
    raise ValueError(f"未知の手法: {method}")


def run_job(ctx: Context, job: dict[str, Any], progress: Progress) -> None:
    """1 条件を 10 回測って保存する．

    Args:
        ctx (Context): 符号とデコーダ．
        job (dict[str, Any]): 条件．
        progress (Progress): 進捗表示．

    Returns:
        None
    """
    target = Path(job["target_dir"])
    target.mkdir(parents=True, exist_ok=True)
    n_blocks = int(ctx.setting["n_blocks"])
    n_calls = n_blocks // job["batch"]
    records = []
    for run in range(1, N_RUNS + 1):
        wall0 = time.perf_counter()
        record = measure_once(ctx, job, run)
        record["run"] = run
        records.append(record)
        totals = np.asarray([item["total_ns"] for item in records], dtype=np.float64) * 1e-9
        status = "完了" if run == N_RUNS else "計測中"
        progress.update(job, run, time.perf_counter() - wall0, run * n_blocks, float(totals.mean() / n_blocks), status)
    times = np.asarray([item["total_ns"] for item in records], dtype=np.float64) * 1e-9
    result = {
        "phase": ctx.phase,
        "method": job["method"],
        "eps": job["eps"],
        "batch_size": job["batch"],
        "n_bits": int(ctx.setting["n_bits"]),
        "n_runs": N_RUNS,
        "n_blocks_per_run": n_blocks,
        "n_calls_per_run": n_calls,
        "necst_warmup_calls": NECST_WARMUP_CALLS,
        "ldpc_warmup_blocks": LDPC_WARMUP_BLOCKS,
        "bp_iterations": BP_ITERATIONS,
        "weights": "trained_ex003" if (ctx.setting["trained_weight"] and job["method"] != "NECST_CPU_UNTRAINED") else "untrained_glorot",
        "runs": records,
        **_summary_line(times, n_blocks, n_calls),
    }
    (target / "timing.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))


def verify(ctx: Context) -> dict[str, Any]:
    """計測プログラムの復号結果が Neal の `decode` と一致することを確かめる．

    Args:
        ctx (Context): 符号．

    Returns:
        dict[str, Any]: ε と反復の設定ごとの一致結果．
    """
    checks = []
    for eps, max_iter in itertools.product(ctx.setting["noise_levels"], (BP_ITERATIONS, -BP_ITERATIONS)):
        data = ctx.blocks(eps)
        subset = {
            "path": DATASET_DIR / f"phase{ctx.phase}" / "verify" / f"eps{eps:.1f}.rec",
            "received": data["received"][:1000],
            "codewords": data["codewords"][:1000],
        }
        ldpc_bench.EX003_LDPC.write_blocks(subset["path"], subset["received"])
        result = ldpc_bench.compare_with_neal(ctx.code, subset, eps, max_iter, DATASET_DIR / f"phase{ctx.phase}" / "verify" / f"{eps:.1f}_{max_iter}")
        checks.append(result)
        announce(f"検証 Phase {ctx.phase} LDPC ε={eps:.1f} max_iter={max_iter} ビット一致={result['bits_equal']} 反復一致={result['iterations_equal']}")
    return {"checks": checks, "all_bits_equal": all(item["bits_equal"] for item in checks)}


def main() -> None:
    """指定した Phase を測り，条件，環境，検証結果を保存する．

    Returns:
        None
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=int, choices=[1, 2], required=True)
    parser.add_argument("--deterministic", action="store_true", help="set_seed の決定論的設定のまま GPU を測る")
    args = parser.parse_args()
    phase = int(args.phase)
    deterministic = bool(args.deterministic)
    root = Path(PHASE_SETTINGS[phase]["root"])
    root.mkdir(parents=True, exist_ok=True)
    suffix = "_deterministic" if deterministic else ""
    announce(f"開始 Phase {phase} 復号時間の計測{' 決定論的設定' if deterministic else ''}")
    ctx = Context(phase)
    runtime = configure_runtime(deterministic)
    meta = {
        "phase": phase,
        "runtime": runtime,
        "environment": environment(),
        "build": ctx.build,
        "code": {key: str(value) for key, value in ctx.code.items()},
        "code_structure": ctx.structure,
        "setting": {key: str(value) for key, value in ctx.setting.items()},
        "n_runs": N_RUNS,
        "batch_sizes": BATCH_SIZES,
        "necst_warmup_calls": NECST_WARMUP_CALLS,
        "ldpc_warmup_blocks": LDPC_WARMUP_BLOCKS,
        "bp_iterations": BP_ITERATIONS,
    }
    (root / f"phase{phase}_conditions{suffix}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    if not deterministic:
        verification = verify(ctx)
        (root / f"phase{phase}_ldpc_verification.json").write_text(json.dumps(verification, indent=2, ensure_ascii=False))
        if not verification["all_bits_equal"]:
            announce(f"エラー Phase {phase} 計測プログラムの復号結果が Neal の decode と一致しません")
            raise SystemExit(1)
    jobs = build_jobs(phase, deterministic)
    progress = Progress(phase, jobs)
    for job in jobs:
        if (Path(job["target_dir"]) / "timing.json").is_file():
            progress.skip(job)
            continue
        try:
            run_job(ctx, job, progress)
        except Exception as exc:
            announce(f"エラー Phase {phase} {job['method']} ε={job['eps']:.1f} batch={job['batch']} {type(exc).__name__}: {exc}")
            raise
    progress.bar.close()
    announce(f"完了 Phase {phase} 全 {len(jobs)} 条件 経過 {_format_duration(time.perf_counter() - progress.t0)}")


if __name__ == "__main__":
    main()
