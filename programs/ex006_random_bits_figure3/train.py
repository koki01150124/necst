"""Random bits の NECST と VAE+LDPC を学習し，テスト集合で評価する．

実行モード（同時に 1 つだけ指定する）:

- `--smoke`: Phase 1．ε = 0.1，seed 0 の 2 モデルを 3 epoch だけ学習し，
  中断と再開で重みが一致するかも確かめる．保存先は `phase1_smoke/` で，本学習には流用しない．
- `--phase2`: Phase 2．ε = 0.1，seed 0 の 2 モデルを 200 epoch 学習する．
- `--full`: Phase 3．全 36 モデルを 200 epoch 学習する．完了済みのモデルはスキップする．
  `--workers N` で N プロセスに並列化する．
- `--reeval`: Phase 4．完了済みの全モデルを最良チェックポイントから再評価し，保存値と照合する．

ex005（Binary Omniglot）の `train.py` と同じ学習・評価・再開の処理を，入力 100 bit，
NECST 50 bit，VAE 25 bit + 50 bit LDPC に置き換えて使う．
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import random
import socket
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".ai" / "ai-dev-kit" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from machine_learning_utils import ResultLogger, set_seed  # noqa: E402

from data import DATA_SEED, EXPECTED_ROWS, INPUT_DIM, load_dataloader, load_splits, load_test_dataloader, preview_indices, sha256_array  # noqa: E402
from ldpc import DEFAULT_ITERATIONS, N_SOURCE, N_TRANSMITTED, ldpc_roundtrip, prepare_code  # noqa: E402
from model import NECST_BITS, VAE_BITS, RandomBitsJSCC, load_model  # noqa: E402

# ---------------------------------------------------------------------------
# Order 027 の実験条件
# - Random bits（公式 gen_random_bits.py，データ生成 seed 1234）: train 5000 / valid 1000 / test 1000，100 bit
# - NECST: m = 50．VAE: m = 25 を レート 1/2 LDPC で 50 bit にして送る
# - ε ∈ {0.0, 0.1, 0.2, 0.3, 0.4, 0.5}，学習時と評価時を一致させる
# - epoch 200，batch 100，Adam lr 0.001，VIMCO K = 5，エンコーダ L2 0.001，学習 seed 0, 1, 2
# - LDPC は新規の n50_m25（列重み 3，4-cycle 0），BP（prprp）最大 50 反復，検査成立で早期停止
# - 評価乱数は学習 seed と分離し，EVAL_SEEDS の先頭を主評価に使う
# ---------------------------------------------------------------------------

OUTPUT_ROOT = ROOT / "outputs" / "ex006_random_bits_figure3"
SMOKE_ROOT = OUTPUT_ROOT / "phase1_smoke"
NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
SEEDS = [0, 1, 2]
METHODS = ["NECST", "VAE_LDPC"]
EPOCHS = 200
SMOKE_EPOCHS = 3
SMOKE_INTERRUPT_EPOCH = 2
BATCH_SIZE = 100
LR = 0.001
VIMCO_K = 5
REG_PARAM = 0.001
PHASE2_NOISE = 0.1
PHASE2_SEED = 0
N_MODELS = len(METHODS) * len(NOISE_LEVELS) * len(SEEDS)
N_PREVIEW = 8
EVAL_SEEDS = (1000, 1001, 1002, 1003, 1004)
STATUS_EVERY_BATCHES = 10

_PATHS: dict[str, Path] = {
    "status": OUTPUT_ROOT / "train_status.txt",
    "log": OUTPUT_ROOT / "train_progress.log",
    "error": OUTPUT_ROOT / "errors.jsonl",
}
_PHASE = {"name": "Phase 1"}


class SimulatedInterrupt(RuntimeError):
    """スモークテストで中断を再現するための例外．"""


# ---------------------------------------------------------------------------
# 目的関数と評価指標（ex003，ex005 と同じ処理）
# ---------------------------------------------------------------------------


def build_vimco_loss(nll: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """公式 `build_vimco_loss` と同じ制御変量と重みを作る．

    学習信号はビットごとの交差エントロピーの和であり，対数尤度ではない．

    Args:
        nll (torch.Tensor): 形状 (K, B) の非負の再構成損失．

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            local_l (K, B)，w (K, B)，L_hat (B,)．
    """
    k, _ = nll.shape
    kf = float(k)
    l_logsumexp = torch.logsumexp(nll, dim=0, keepdim=True)
    bound = l_logsumexp - np.log(kf)
    total = torch.sum(nll, dim=0, keepdim=True)
    diff = (total - nll).unsqueeze(0)
    diag = torch.eye(k, device=nll.device, dtype=nll.dtype).unsqueeze(-1)
    off = 1.0 - diag
    replaced = (1.0 / (kf - 1.0)) * diff * diag
    stacked = nll.unsqueeze(0).expand(k, -1, -1)
    leave = replaced + off * stacked
    bound_minus = torch.logsumexp(leave, dim=1) - np.log(kf)
    weights = torch.exp(nll - l_logsumexp).detach()
    local = (bound - bound_minus).detach()
    return local, weights, bound.squeeze(0)


def bernoulli_kl_uniform(probs: torch.Tensor) -> torch.Tensor:
    """因子化 Bernoulli と一様分布 Bern(0.5) の KL を返す．

    Args:
        probs (torch.Tensor): 形状 (B, m) のビット確率．

    Returns:
        torch.Tensor: バッチ平均のスカラー．ビット方向には和を取る．
    """
    p = probs.clamp(1e-6, 1.0 - 1e-6)
    kl = p * torch.log(2.0 * p) + (1.0 - p) * torch.log(2.0 * (1.0 - p))
    return kl.sum(dim=-1).mean()


def loss_func(
    outputs: dict[str, torch.Tensor],
    teacher_signals: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """VIMCO のエンコーダ損失とデコーダ損失を計算する．

    Args:
        outputs (dict[str, torch.Tensor]): recon (K, B, 100)，log_q (K, B)，probs (B, m)，model を含む．
        teacher_signals (torch.Tensor): 形状 (B, 100) のビット列．

    Returns:
        dict[str, torch.Tensor]: theta_loss，phi_loss，reconstr_bound，mean_bce（いずれもスカラー）．
    """
    recon = outputs["recon"]
    log_q = outputs["log_q"]
    k = recon.size(0)
    target = teacher_signals.unsqueeze(0).expand(k, -1, -1)
    per_bit = F.binary_cross_entropy_with_logits(recon, target, reduction="none")
    nll = per_bit.sum(dim=-1)
    local, weights, bound = build_vimco_loss(nll)
    theta_loss = (weights * nll).sum(dim=0).mean()
    phi_loss = (local * log_q + weights * nll).sum(dim=0).mean()
    model: RandomBitsJSCC = outputs["model"]
    phi_loss = phi_loss + model.encoder_l2_penalty()
    if model.objective == "vae":
        phi_loss = phi_loss + bernoulli_kl_uniform(outputs["probs"])
    return {
        "theta_loss": theta_loss,
        "phi_loss": phi_loss,
        "reconstr_bound": bound.mean(),
        "mean_bce": per_bit.mean(),
    }


def _hard_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """ロジットを 0 以上で 1，それ未満で 0 に硬判定する．

    Args:
        logits (torch.Tensor): 任意形状のロジット．

    Returns:
        torch.Tensor: 同じ形状の 0/1．
    """
    return (logits >= 0).to(dtype=logits.dtype)


def metrics_func(
    outputs: dict[str, torch.Tensor],
    teacher_signals: torch.Tensor,
) -> dict[str, float]:
    """再構成誤差を返す．

    Figure 3 の比較に使うのは 100 bit 平均のハミング率 `hamming_rate` である．
    BCE は補助指標であり，ハミング率とは別に記録する．

    Args:
        outputs (dict[str, torch.Tensor]): recon を含む．形状 (K, B, 100) または (B, 100)．
        teacher_signals (torch.Tensor): 形状 (B, 100)．

    Returns:
        dict[str, float]: hamming_rate，mean_bce，bce_sum，prob_mse，hard_l2_sum（ミニバッチ平均）．
    """
    recon = outputs["recon"]
    if recon.dim() == 3:
        recon = recon[0]
    hard = _hard_from_logits(recon)
    diff = hard - teacher_signals
    per_sample_hamming = diff.abs().mean(dim=-1)
    bce = F.binary_cross_entropy_with_logits(recon, teacher_signals, reduction="none")
    probs = torch.sigmoid(recon)
    return {
        "hamming_rate": float(per_sample_hamming.mean().item()),
        "mean_bce": float(bce.mean().item()),
        "bce_sum": float(bce.sum(dim=-1).mean().item()),
        "prob_mse": float(((probs - teacher_signals) ** 2).mean().item()),
        "hard_l2_sum": float((diff ** 2).sum(dim=-1).mean().item()),
    }


def iteration(
    model: RandomBitsJSCC,
    inputs: torch.Tensor,
    teacher_signals: torch.Tensor,
    optimizer: dict[str, torch.optim.Optimizer] | None = None,
) -> dict[str, float]:
    """1 ミニバッチを学習または評価する．

    Args:
        model (RandomBitsJSCC): モデル．
        inputs (torch.Tensor): 形状 (B, 100)．
        teacher_signals (torch.Tensor): 形状 (B, 100)．
        optimizer (dict[str, torch.optim.Optimizer] | None):
            `theta`（デコーダ）と `phi`（エンコーダ）の Adam．None なら評価．

    Returns:
        dict[str, float]: 損失と評価指標．値はミニバッチ平均．
    """
    if optimizer is not None:
        if not isinstance(optimizer, dict):
            raise TypeError("optimizer は theta と phi を持つ辞書である")
        if not isinstance(optimizer["theta"], torch.optim.Adam):
            raise TypeError("theta は Adam である")
        if not isinstance(optimizer["phi"], torch.optim.Adam):
            raise TypeError("phi は Adam である")
        model.train()
        out = model(inputs, n_samples=model.vimco_samples, apply_channel=True)
        out["model"] = model
        losses = loss_func(out, teacher_signals)
        optimizer["theta"].zero_grad(set_to_none=True)
        optimizer["phi"].zero_grad(set_to_none=True)
        dec_params = [param for param in model.decoder.parameters() if param.requires_grad]
        enc_params = [param for param in model.encoder.parameters() if param.requires_grad]
        grads_theta = torch.autograd.grad(losses["theta_loss"], dec_params, retain_graph=True)
        grads_phi = torch.autograd.grad(losses["phi_loss"], enc_params)
        for param, grad in zip(dec_params, grads_theta):
            param.grad = grad
        for param, grad in zip(enc_params, grads_phi):
            param.grad = grad
        optimizer["theta"].step()
        optimizer["phi"].step()
        metrics = metrics_func(out, teacher_signals)
        return {
            "loss": float(losses["reconstr_bound"].detach().item()),
            "theta_loss": float(losses["theta_loss"].detach().item()),
            "phi_loss": float(losses["phi_loss"].detach().item()),
            **metrics,
        }

    model.eval()
    with torch.no_grad():
        out = model(inputs, n_samples=model.vimco_samples, apply_channel=True)
        out["model"] = model
        losses = loss_func(out, teacher_signals)
        metrics = metrics_func(out, teacher_signals)
        return {
            "loss": float(losses["reconstr_bound"].item()),
            "theta_loss": float(losses["theta_loss"].item()),
            "phi_loss": float(losses["phi_loss"].item()),
            **metrics,
        }


# ---------------------------------------------------------------------------
# 進捗表示と記録
# ---------------------------------------------------------------------------


def _format_duration(seconds: float) -> str:
    """秒を時:分:秒にする．

    Args:
        seconds (float): 経過秒．

    Returns:
        str: ゼロ埋めの時:分:秒．
    """
    total = max(0, int(seconds))
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def _proc_status_bytes(field: str) -> int:
    """`/proc/self/status` のメモリ欄をバイトで返す．

    Args:
        field (str): `VmRSS` や `VmHWM`．

    Returns:
        int: バイト数．読めないときは 0．
    """
    status = Path("/proc/self/status")
    if not status.is_file():
        return 0
    for line in status.read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1]) * 1024
    return 0


def count_completed(root: Path = OUTPUT_ROOT) -> int:
    """本学習の 36 モデルのうち完了済みの数を数える．

    Args:
        root (Path): 本学習の保存先．

    Returns:
        int: 完了済みモデル数．
    """
    return sum(run_already_done(Path(job["target_dir"])) for job in all_jobs(root=root))


def update_status(message: str) -> str:
    """状態ファイルだけを最新の 1 行で上書きする．

    Args:
        message (str): 学習状況の 1 行．

    Returns:
        str: 時刻と Phase を付けた 1 行．
    """
    stamped = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {_PHASE['name']} {message}"
    _PATHS["status"].parent.mkdir(parents=True, exist_ok=True)
    _PATHS["status"].write_text(stamped + "\n")
    return stamped


def announce(message: str) -> None:
    """統合ターミナル，状態ファイル，進捗ログへ同じ 1 行を即時に出す．

    Args:
        message (str): 学習状況の 1 行．

    Returns:
        None
    """
    stamped = update_status(message)
    print(stamped, flush=True)
    with _PATHS["log"].open("a") as handle:
        handle.write(stamped + "\n")


def _eta_seconds(
    pace: dict[str, float | None],
    run_index: int,
    run_total: int,
    epoch: int,
    epochs: int,
    batch_fraction: float,
) -> float | None:
    """観測した 1 epoch の時間から，このプロセスで残る学習全体の秒数を見積もる．

    Args:
        pace (dict[str, float | None]): `sec_per_epoch` と `eval_sec`．
        run_index (int): このプロセスで学習するモデルのうち何番目か．1 始まり．
        run_total (int): このプロセスで学習するモデル数．
        epoch (int): 現在の epoch．1 始まり．
        epochs (int): 総 epoch 数．
        batch_fraction (float): 今の epoch 内のバッチ割合．0 以上 1 以下．

    Returns:
        float | None: 残り秒数．1 epoch の時間が未計測なら None．
    """
    rate = pace.get("sec_per_epoch")
    if rate is None:
        return None
    remain_this = float(epochs) - ((int(epoch) - 1) + float(batch_fraction))
    later_jobs = int(run_total) - int(run_index)
    eval_sec = float(pace.get("eval_sec") or 0.0)
    return max(0.0, remain_this * float(rate) + eval_sec + later_jobs * (float(epochs) * float(rate) + eval_sec))


def _status_message(
    state: dict[str, Any],
    status: str,
    batch_index: int,
    n_batches: int,
    loss: float,
    elapsed: float,
) -> str:
    """ターミナル 1 行分の学習状況を作る．

    Args:
        state (dict[str, Any]): 手法，ε，seed，モデル番号，epoch，ペース，完了数．
        status (str): `学習中`，`評価中`，`完了`，`再開`，`エラー` のいずれか．
        batch_index (int): 現在のバッチ番号．1 始まり．
        n_batches (int): バッチ総数．
        loss (float): その時点の train loss．
        elapsed (float): このモデルの経過秒．

    Returns:
        str: 完了数，epoch，損失，経過時間，推定残り時間を含む 1 行．
    """
    n_batches = max(int(n_batches), 1)
    eta = _eta_seconds(
        state.get("pace") or {},
        int(state["run_index"]),
        int(state["run_total"]),
        int(state["epoch"]),
        int(state["epochs"]),
        batch_index / n_batches,
    )
    eta_text = _format_duration(eta) if eta is not None else "計測中"
    val_loss = state.get("val_loss")
    val_text = f"{float(val_loss):.4f}" if val_loss is not None else "なし"
    return (
        f"状態={status} 手法={state['method']} ε={float(state['noise']):.1f} seed={state['seed']} "
        f"モデル#{state['model_no']} 完了 {state.get('n_done', '?')}/{state['n_models']} "
        f"epoch {state['epoch']}/{state['epochs']} batch {batch_index}/{n_batches} "
        f"train_loss={loss:.4f} val_loss={val_text} "
        f"経過 {_format_duration(elapsed)} 残り {eta_text}"
    )


def _capture_rng(train_loader: torch.utils.data.DataLoader) -> dict[str, Any]:
    """学習の続きに必要な乱数状態を集める．

    Args:
        train_loader (DataLoader): シャッフル用 Generator を持つ学習ローダー．

    Returns:
        dict[str, Any]: Python，NumPy，PyTorch，CUDA，DataLoader の状態．
    """
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().cpu().numpy(),
    }
    if torch.cuda.is_available():
        state["cuda"] = [tensor.cpu().numpy() for tensor in torch.cuda.get_rng_state_all()]
    generator = getattr(train_loader, "generator", None)
    if generator is not None:
        state["loader"] = generator.get_state().cpu().numpy()
    return state


def _restore_rng(state: dict[str, Any], train_loader: torch.utils.data.DataLoader) -> None:
    """保存した乱数状態を戻す．

    Args:
        state (dict[str, Any]): `_capture_rng` の戻り値．
        train_loader (DataLoader): 状態を戻す学習ローダー．

    Returns:
        None
    """
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(torch.from_numpy(np.asarray(state["torch"], dtype=np.uint8)))
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(
            [torch.from_numpy(np.asarray(tensor, dtype=np.uint8)) for tensor in state["cuda"]]
        )
    generator = getattr(train_loader, "generator", None)
    if generator is not None and "loader" in state:
        generator.set_state(torch.from_numpy(np.asarray(state["loader"], dtype=np.uint8)))


def _append_progress(target_dir: str, record: dict[str, Any]) -> None:
    """1 エポックの進捗を JSONL へ追記する．

    Args:
        target_dir (str): 実験ディレクトリ．
        record (dict[str, Any]): epoch，損失，経過時間など．

    Returns:
        None
    """
    path = Path(target_dir) / "progress.jsonl"
    with path.open("a") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def epoch(
    model: RandomBitsJSCC,
    dataloader: torch.utils.data.DataLoader,
    optimizer: dict[str, torch.optim.Optimizer] | None = None,
    progress_state: dict[str, Any] | None = None,
) -> dict[str, float]:
    """1 エポックの平均指標を返す．

    バッチ単位の情報は状態ファイルだけを更新し，標準出力には書かない．

    Args:
        model (RandomBitsJSCC): モデル．
        dataloader (torch.utils.data.DataLoader): 入力と教師のローダー．各要素は (B, 100) の組．
        optimizer (dict | None): 学習時の Adam．None なら評価．
        progress_state (dict | None): 学習エポックのとき，状態ファイルに書く情報．

    Returns:
        dict[str, float]: 1 データあたりの平均．
    """
    device = next(model.parameters()).device
    totals: dict[str, float] = {}
    n_total = 0
    n_batches = max(len(dataloader), 1)
    training = optimizer is not None and progress_state is not None
    for batch_index, (inputs, teacher_signals) in enumerate(dataloader, start=1):
        inputs = inputs.to(device)
        teacher_signals = teacher_signals.to(device)
        batch = int(inputs.size(0))
        metrics = iteration(model, inputs, teacher_signals, optimizer=optimizer)
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value) * batch
        n_total += batch
        if training and (batch_index % STATUS_EVERY_BATCHES == 0 or batch_index == n_batches):
            elapsed = time.perf_counter() - float(progress_state["t0"])
            loss_now = totals["loss"] / n_total
            update_status(_status_message(progress_state, "学習中", batch_index, n_batches, loss_now, elapsed))
    if n_total == 0:
        raise RuntimeError("空の DataLoader です")
    averaged = {key: totals[key] / n_total for key in totals}
    for key, value in averaged.items():
        if not np.isfinite(value):
            raise RuntimeError(f"非有限の指標です: {key}={value}")
    return averaged


def _method_bits(method: str) -> tuple[str, int]:
    """手法名を objective と潜在ビット数に変換する．

    Args:
        method (str): `NECST` または `VAE_LDPC`．

    Returns:
        tuple[str, int]: objective とビット数．
    """
    if method == "NECST":
        return "necst", NECST_BITS
    if method == "VAE_LDPC":
        return "vae", VAE_BITS
    raise ValueError(f"未知の手法: {method}")


LOG_NAMES = (
    "train_loss",
    "train_hamming_rate",
    "train_mean_bce",
    "train_bce_sum",
    "train_prob_mse",
    "train_hard_l2_sum",
    "val_loss",
    "val_hamming_rate",
    "val_mean_bce",
    "val_bce_sum",
    "val_prob_mse",
    "val_hard_l2_sum",
)
_METRIC_KEYS = ("loss", "hamming_rate", "mean_bce", "bce_sum", "prob_mse", "hard_l2_sum")


def _log_epoch(logger: ResultLogger, train_metrics: dict[str, float], val_metrics: dict[str, float]) -> None:
    """学習と検証の指標を 1 行記録する．

    Args:
        logger (ResultLogger): ロガー．
        train_metrics (dict[str, float]): 学習の平均指標．
        val_metrics (dict[str, float]): 検証の平均指標．

    Returns:
        None
    """
    logger(*[train_metrics[key] for key in _METRIC_KEYS], *[val_metrics[key] for key in _METRIC_KEYS])


def _write_config(target_dir: str, method: str, objective: str, noise: float, n_bits: int, epochs: int, batch_size: int, seed: int) -> None:
    """実験条件を `config.json` に保存する．

    Args:
        target_dir (str): 保存先．
        method (str): 手法名．
        objective (str): `necst` または `vae`．
        noise (float): ε．
        n_bits (int): 潜在ビット数．
        epochs (int): エポック数．
        batch_size (int): バッチサイズ．
        seed (int): 学習シード．

    Returns:
        None
    """
    splits = load_splits()
    meta = {
        "dataset": "random_bits (official gen_random_bits.py, np.random.seed(1234))",
        "data_seed": DATA_SEED,
        "input_dim": INPUT_DIM,
        "n_train": EXPECTED_ROWS["train"],
        "n_valid": EXPECTED_ROWS["valid"],
        "n_test": EXPECTED_ROWS["test"],
        "data_sha256_float32": {name: sha256_array(array) for name, array in splits.items()},
        "method": method,
        "objective": objective,
        "noise": noise,
        "n_bits": n_bits,
        "transmitted_bits": N_TRANSMITTED,
        "lr": LR,
        "optimizer": "Adam (encoder と decoder で別インスタンス)",
        "vimco_samples": VIMCO_K,
        "reg_param": REG_PARAM,
        "l2": "encoder kernel only, scale * 1/2 * sum(W^2)",
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "eval_seeds": list(EVAL_SEEDS),
        "channel": "bsc",
        "activation": "leaky_relu_0.2",
        "decoder": "bernoulli_logits",
        "batch_norm": False,
        "checkpoint_selection": "min validation mean BCE (1000 samples)",
        "ldpc": {
            "code": f"datasets/ex006_random_bits_figure3/ldpc/{Path(prepare_code()['pchk']).stem}",
            "decoder": "prprp",
            "max_iterations": DEFAULT_ITERATIONS,
            "early_stop": True,
        }
        if method == "VAE_LDPC"
        else None,
    }
    with open(os.path.join(target_dir, "config.json"), "w") as handle:
        json.dump(meta, handle, indent=4, ensure_ascii=False)


def _resume_from_checkpoint(
    last_path: str,
    log_path: str,
    model: RandomBitsJSCC,
    optimizer: dict[str, torch.optim.Optimizer],
    train_loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[ResultLogger, dict[str, Any]]:
    """最終チェックポイントからモデル，Adam，乱数状態，ログを戻す．

    Args:
        last_path (str): `last_checkpoint.pth`．
        log_path (str): `log.json`．
        model (RandomBitsJSCC): 重みを戻すモデル．
        optimizer (dict[str, torch.optim.Optimizer]): 状態を戻す Adam．
        train_loader (DataLoader): シャッフル状態を戻すローダー．
        device (torch.device): 読み込み先．

    Returns:
        tuple[ResultLogger, dict[str, Any]]: ログと，completed，best_val，best_epoch，elapsed_sec，n_resumes．
    """
    logger = ResultLogger(log_path)
    checkpoint = torch.load(last_path, map_location=device, weights_only=False)
    if "rng" not in checkpoint:
        raise RuntimeError(f"チェックポイントに乱数状態がありません: {last_path}")
    model.load_state_dict(checkpoint["model"])
    optimizer["theta"].load_state_dict(checkpoint["optimizer_theta"])
    optimizer["phi"].load_state_dict(checkpoint["optimizer_phi"])
    completed = int(checkpoint["epoch"])
    for name in logger.names:
        logger.history[name] = list(logger.history[name])[: completed + 1]
    _restore_rng(checkpoint["rng"], train_loader)
    info = {
        "completed": completed,
        "best_val": float(checkpoint["best_val_mean_bce"]),
        "best_epoch": int(checkpoint.get("best_epoch", 0)),
        "elapsed_sec": float(checkpoint.get("elapsed_sec", 0.0)),
        "n_resumes": int(checkpoint.get("n_resumes", 0)) + 1,
    }
    return logger, info


def _initial_evaluation(
    target_dir: str,
    model: RandomBitsJSCC,
    train_loader: torch.utils.data.DataLoader,
    valid_loader: torch.utils.data.DataLoader,
    state: dict[str, Any],
    log_path: str,
) -> ResultLogger:
    """学習前（epoch 0）の学習・検証指標を記録する．

    Args:
        target_dir (str): 保存先．
        model (RandomBitsJSCC): 初期化直後のモデル．
        train_loader (DataLoader): 学習ローダー．
        valid_loader (DataLoader): 検証ローダー．
        state (dict[str, Any]): 表示用の状態．val_loss を更新する．
        log_path (str): `log.json`．

    Returns:
        ResultLogger: epoch 0 を記録したロガー．
    """
    logger = ResultLogger()
    logger.set_names(*LOG_NAMES)
    progress_path = Path(target_dir) / "progress.jsonl"
    if progress_path.exists():
        progress_path.unlink()
    announce(_status_message(state, "評価中", 0, 1, float("nan"), 0.0) + " 初期評価（epoch 0）")
    train_metrics0 = epoch(model, train_loader, optimizer=None)
    val_metrics0 = epoch(model, valid_loader, optimizer=None)
    _log_epoch(logger, train_metrics0, val_metrics0)
    state["val_loss"] = float(val_metrics0["loss"])
    logger.save(log_path)
    _append_progress(
        target_dir,
        {
            "status": "評価中",
            "epoch": 0,
            "train_loss": train_metrics0["loss"],
            "val_loss": val_metrics0["loss"],
            "train_mean_bce": train_metrics0["mean_bce"],
            "val_mean_bce": val_metrics0["mean_bce"],
            "val_hamming_rate": val_metrics0["hamming_rate"],
            "elapsed_sec": 0.0,
        },
    )
    return logger


def train(
    target_dir: str,
    ModelClass: type = RandomBitsJSCC,
    load_dataloader_fn: Callable = load_dataloader,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    seed: int = 0,
    hyperparams: dict[str, Any] | None = None,
    display: dict[str, Any] | None = None,
    pace: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    """1 条件を学習し，最良重み，最終チェックポイント，ログ，テスト評価を保存する．

    最後のチェックポイントがありテストが未完了なら，そのエポックの続きから再開する．

    Args:
        target_dir (str): 保存先．
        ModelClass (type): モデルクラス．
        load_dataloader_fn (Callable): 学習と検証のローダーを返す関数．
        epochs (int): エポック数．
        batch_size (int): バッチサイズ．
        seed (int): 学習シード．
        hyperparams (dict[str, Any] | None): method，noise，epochs，interrupt_after_epoch．
        display (dict[str, Any] | None): model_no，n_models，run_index，run_total，count_root．
        pace (dict[str, float | None] | None): モデル間で共有する 1 epoch の秒数と評価秒数．

    Returns:
        dict[str, Any]: 学習時間と主評価のハミング率．スキップしたときは空の辞書．
    """
    hyperparams = hyperparams or {}
    display = display or {"model_no": 1, "n_models": 1, "run_index": 1, "run_total": 1}
    if pace is None:
        pace = {"sec_per_epoch": None, "eval_sec": None}
    method = str(hyperparams.get("method", "NECST"))
    objective, n_bits = _method_bits(method)
    noise = float(hyperparams.get("noise", 0.1))
    epochs = int(hyperparams.get("epochs", epochs))
    interrupt_after = hyperparams.get("interrupt_after_epoch")
    count_root = Path(display.get("count_root", OUTPUT_ROOT))
    best_path = os.path.join(target_dir, "best_model.pth")
    last_path = os.path.join(target_dir, "last_checkpoint.pth")
    metrics_path = os.path.join(target_dir, "test_metrics.json")
    log_path = os.path.join(target_dir, "log.json")
    if os.path.isfile(metrics_path) and os.path.isfile(best_path) and os.path.isfile(last_path):
        return {}
    os.makedirs(target_dir, exist_ok=True)
    _write_config(target_dir, method, objective, noise, n_bits, epochs, batch_size, seed)

    set_seed(seed)
    train_loader, valid_loader = load_dataloader_fn(seed=seed, batch_size=batch_size)
    model = load_model(
        ModelClass=ModelClass,
        seed=seed,
        n_bits=n_bits,
        noise=noise,
        vimco_samples=VIMCO_K,
        reg_param=REG_PARAM,
        objective=objective,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    optimizer = {
        "theta": torch.optim.Adam(model.decoder.parameters(), lr=LR),
        "phi": torch.optim.Adam(model.encoder.parameters(), lr=LR),
    }
    state = {
        "method": method,
        "noise": noise,
        "seed": seed,
        "epoch": 1,
        "epochs": epochs,
        "pace": pace,
        "val_loss": None,
        "n_done": count_completed(count_root),
        **display,
    }
    best_val = float("inf")
    best_epoch = 0
    t0 = time.perf_counter()
    start_epoch = 1
    n_resumes = 0
    if os.path.isfile(last_path) and os.path.isfile(log_path):
        logger, info = _resume_from_checkpoint(last_path, log_path, model, optimizer, train_loader, device)
        best_val, best_epoch, n_resumes = info["best_val"], info["best_epoch"], info["n_resumes"]
        start_epoch = info["completed"] + 1
        t0 -= info["elapsed_sec"]
        if logger["val_loss"]:
            state["val_loss"] = float(logger["val_loss"][-1])
        if info["completed"] > 0:
            pace["sec_per_epoch"] = info["elapsed_sec"] / info["completed"]
        state["epoch"] = start_epoch
        announce(_status_message(state, "再開", 0, 1, float(logger["train_loss"][-1]), time.perf_counter() - t0))
    else:
        logger = _initial_evaluation(target_dir, model, train_loader, valid_loader, state, log_path)

    epoch_bar = tqdm(
        range(start_epoch, epochs + 1),
        desc=f"#{display['model_no']} {method} ε={noise:.1f} seed={seed}",
        leave=False,
        dynamic_ncols=True,
        file=sys.stderr,
        initial=start_epoch - 1,
        total=epochs,
        mininterval=5.0,
        disable=None,
    )
    for ep in epoch_bar:
        ep_t0 = time.perf_counter()
        state["epoch"] = ep
        state["t0"] = t0
        train_metrics = epoch(model, train_loader, optimizer=optimizer, progress_state=state)
        val_metrics = epoch(model, valid_loader, optimizer=None)
        _log_epoch(logger, train_metrics, val_metrics)
        state["val_loss"] = float(val_metrics["loss"])
        elapsed = time.perf_counter() - t0
        pace["sec_per_epoch"] = elapsed / ep
        if val_metrics["mean_bce"] < best_val:
            best_val = val_metrics["mean_bce"]
            best_epoch = ep
            torch.save(model.state_dict(), best_path)
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer_theta": optimizer["theta"].state_dict(),
                "optimizer_phi": optimizer["phi"].state_dict(),
                "epoch": ep,
                "best_val_mean_bce": best_val,
                "best_epoch": best_epoch,
                "elapsed_sec": elapsed,
                "n_resumes": n_resumes,
                "rng": _capture_rng(train_loader),
            },
            last_path,
        )
        logger.save(log_path)
        _append_progress(
            target_dir,
            {
                "status": "学習中",
                "phase": _PHASE["name"],
                "method": method,
                "noise": noise,
                "seed": seed,
                "epoch": ep,
                "epochs": epochs,
                "model_no": display["model_no"],
                "n_models": display["n_models"],
                "train_loss": train_metrics["loss"],
                "val_loss": val_metrics["loss"],
                "train_mean_bce": train_metrics["mean_bce"],
                "val_mean_bce": val_metrics["mean_bce"],
                "train_hamming_rate": train_metrics["hamming_rate"],
                "val_hamming_rate": val_metrics["hamming_rate"],
                "best_epoch": best_epoch,
                "epoch_sec": time.perf_counter() - ep_t0,
                "elapsed_sec": elapsed,
                "eta_sec": _eta_seconds(pace, display["run_index"], display["run_total"], ep, epochs, 1.0),
                "rss_bytes": _proc_status_bytes("VmRSS"),
                "vram_peak_bytes": int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0,
            },
        )
        announce(_status_message(state, "学習中", 1, 1, train_metrics["loss"], elapsed) + f" best_epoch={best_epoch}")
        if interrupt_after is not None and ep == int(interrupt_after):
            epoch_bar.close()
            raise SimulatedInterrupt(f"epoch {ep} で中断を再現しました")
    epoch_bar.close()
    train_sec = time.perf_counter() - t0
    peak_train_vram = int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0

    eval_t0 = time.perf_counter()
    announce(_status_message(state, "評価中", 1, 1, float(logger["train_loss"][-1]), train_sec) + f" テスト {EXPECTED_ROWS['test']} サンプル")
    test_metrics = evaluate_test(model, best_path, method, noise, Path(target_dir), batch_size)
    eval_sec = time.perf_counter() - eval_t0
    pace["eval_sec"] = eval_sec
    epoch_secs = [
        float(json.loads(line)["epoch_sec"])
        for line in (Path(target_dir) / "progress.jsonl").read_text().splitlines()
        if '"epoch_sec"' in line
    ]
    timing = {
        "train_sec_total": train_sec,
        "n_epochs": epochs,
        "sec_per_epoch_mean": train_sec / epochs,
        "epoch_sec_mean_recorded": float(np.mean(epoch_secs)) if epoch_secs else None,
        "test_eval_sec": eval_sec,
        "best_epoch": best_epoch,
        "best_val_mean_bce": best_val,
        "n_resumes": n_resumes,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "peak_vram_allocated_bytes_train": peak_train_vram,
        "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0,
        "peak_vram_reserved_bytes": int(torch.cuda.max_memory_reserved()) if device.type == "cuda" else 0,
        "process_peak_rss_bytes": _proc_status_bytes("VmHWM"),
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    with open(os.path.join(target_dir, "timing.json"), "w") as handle:
        json.dump(timing, handle, indent=4)
    with open(metrics_path, "w") as handle:
        json.dump(test_metrics, handle, indent=4)
    figure_hamming = test_metrics["figure_hamming_rate"]
    state["n_done"] = count_completed(count_root)
    announce(
        f"状態=完了 手法={method} ε={noise:.1f} seed={seed} モデル#{display['model_no']} "
        f"完了 {state['n_done']}/{display['n_models']} test_hamming={figure_hamming:.5f} best_epoch={best_epoch} "
        f"学習 {_format_duration(train_sec)} 評価 {eval_sec:.1f}s"
    )
    return {"train_sec": train_sec, "eval_sec": eval_sec, "figure_hamming_rate": figure_hamming}


# ---------------------------------------------------------------------------
# テスト評価
# ---------------------------------------------------------------------------


def evaluate_necst(model: RandomBitsJSCC, test_loader: torch.utils.data.DataLoader, eval_seed: int) -> dict[str, float]:
    """周辺化 BSC の分布から 1 標本を引いて復号し，テスト集合の指標を返す．

    Args:
        model (RandomBitsJSCC): 学習済みモデル．
        test_loader (DataLoader): テストローダー．
        eval_seed (int): 評価乱数の seed（学習 seed とは別）．

    Returns:
        dict[str, float]: `epoch` と同じ指標．
    """
    set_seed(eval_seed)
    return epoch(model, test_loader, optimizer=None)


def evaluate_test(
    model: RandomBitsJSCC,
    best_path: str,
    method: str,
    noise: float,
    target_dir: Path,
    batch_size: int = BATCH_SIZE,
) -> dict[str, Any]:
    """最良チェックポイントを読み，テスト集合で評価する．評価乱数を変えた再測定とプレビューも保存する．

    主評価は EVAL_SEEDS[0] で行う．EVAL_SEEDS の全件で同じ評価を繰り返し，
    評価時のサンプリングによる変動を `eval_sampling.json` に保存する．

    Args:
        model (RandomBitsJSCC): 学習済みモデル（重みは best_path で上書きする）．
        best_path (str): 最良重みのパス．
        method (str): `NECST` または `VAE_LDPC`．
        noise (float): ε．
        target_dir (Path): 保存先．
        batch_size (int): バッチサイズ．

    Returns:
        dict[str, Any]: テスト指標．`figure_hamming_rate` が Figure 3 と比べる値である．
            VAE+LDPC は `ldpc_` 接頭辞の指標を含む．
    """
    device = next(model.parameters()).device
    state = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    test_loader = load_test_dataloader(batch_size=batch_size)
    per_seed: list[dict[str, Any]] = []
    for eval_seed in EVAL_SEEDS:
        metrics: dict[str, Any] = evaluate_necst(model, test_loader, eval_seed)
        metrics["eval_seed"] = eval_seed
        if method == "VAE_LDPC":
            metrics.update(evaluate_vae_ldpc(model, test_loader, noise, eval_seed, target_dir / f"ldpc_eval_{eval_seed}"))
        per_seed.append(metrics)
    figure_key = "ldpc_hamming_rate" if method == "VAE_LDPC" else "hamming_rate"
    test_metrics = dict(per_seed[0])
    test_metrics["figure_hamming_rate"] = float(test_metrics[figure_key])
    test_metrics["figure_metric"] = figure_key
    test_metrics["checkpoint"] = "best_val_mean_bce"
    test_metrics["channel_path"] = "ldpc" if method == "VAE_LDPC" else "collapsed_bsc"
    test_metrics["n_test"] = len(test_loader.dataset)
    values = np.asarray([row[figure_key] for row in per_seed], dtype=np.float64)
    sampling = {
        "figure_metric": figure_key,
        "eval_seeds": list(EVAL_SEEDS),
        "hamming": values.tolist(),
        "hamming_mean": float(values.mean()),
        "hamming_sd": float(values.std(ddof=1)),
        "hamming_range": float(values.max() - values.min()),
        "mean_bce": [float(row["mean_bce"]) for row in per_seed],
        "per_seed": per_seed,
    }
    with open(target_dir / "eval_sampling.json", "w") as handle:
        json.dump(sampling, handle, indent=4)
    preview = collect_preview(model, noise=noise, method=method, eval_seed=EVAL_SEEDS[0], work_dir=target_dir / "ldpc_preview")
    np.savez(target_dir / "preview.npz", **preview)
    return test_metrics


def evaluate_vae_ldpc(
    model: RandomBitsJSCC,
    dataloader: torch.utils.data.DataLoader,
    noise: float,
    eval_seed: int,
    work_dir: Path,
) -> dict[str, float]:
    """チャネルを掛ける前の 25 bit を 1 標本引き，LDPC で 50 bit 送信してハミング率を測る．

    学習中の検証はチャネルを周辺化した 25 bit 復号である．LDPC は最終テストだけで通す．

    Args:
        model (RandomBitsJSCC): 学習済み VAE．
        dataloader (DataLoader): テストローダー．各要素は (B, 100) の組．
        noise (float): 送信語に掛ける ε．
        eval_seed (int): 潜在サンプルと BSC のシード．
        work_dir (Path): LDPC の中間ファイル．

    Returns:
        dict[str, float]: `ldpc_` 接頭辞の指標と，検査方程式の成否別のハミング率．
    """
    device = next(model.parameters()).device
    model.eval()
    set_seed(eval_seed)
    originals = []
    messages = []
    with torch.no_grad():
        for inputs, teacher in dataloader:
            logits = model.encoder(inputs.to(device))
            bits = torch.distributions.Bernoulli(logits=logits).sample()
            originals.append(teacher.cpu())
            messages.append(bits.cpu())
    source = torch.cat(messages, dim=0).numpy().astype(np.uint8)
    targets = torch.cat(originals, dim=0)
    recovered, info = ldpc_roundtrip(source, noise, eval_seed, work_dir)
    with torch.no_grad():
        logits = model.decoder(torch.from_numpy(recovered.astype(np.float32)).to(device)).cpu()
    hard = _hard_from_logits(logits)
    diff = hard - targets
    per_sample = diff.abs().mean(dim=-1).numpy()
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    valid = info["valid"].astype(bool)
    np.savez_compressed(
        work_dir / "blocks.npz",
        valid=info["valid"],
        iterations=info["iterations"],
        per_sample_hamming=per_sample,
        info_bit_errors=(recovered != source).sum(axis=1),
    )
    n_blocks = int(source.shape[0])
    return {
        "ldpc_hamming_rate": float(per_sample.mean()),
        "ldpc_mean_bce": float(bce.mean().item()),
        "ldpc_bce_sum": float(bce.sum(dim=-1).mean().item()),
        "ldpc_hard_l2_sum": float((diff ** 2).sum(dim=-1).mean().item()),
        "ldpc_prob_mse": float(((torch.sigmoid(logits) - targets) ** 2).mean().item()),
        "ldpc_n_blocks": float(n_blocks),
        "ldpc_n_invalid": float(n_blocks - int(valid.sum())),
        "ldpc_check_fail_rate": float(1.0 - valid.mean()),
        "ldpc_info_bit_error_rate": float(np.mean(recovered != source)),
        "ldpc_codeword_bit_error_rate": info["codeword_error_rate"],
        "ldpc_mean_iterations": float(info["iterations"].mean()),
        "ldpc_flip_rate": info["flip_rate"],
        "ldpc_hamming_rate_valid_blocks": float(per_sample[valid].mean()) if valid.any() else float("nan"),
        "ldpc_hamming_rate_invalid_blocks": float(per_sample[~valid].mean()) if (~valid).any() else float("nan"),
        "ldpc_transmitted_bits": float(N_TRANSMITTED),
        "ldpc_source_bits": float(N_SOURCE),
        "ldpc_source_bit_one_rate": float(source.mean()),
    }


def collect_preview(
    model: RandomBitsJSCC,
    noise: float,
    method: str,
    eval_seed: int,
    work_dir: Path,
    n_samples: int = N_PREVIEW,
) -> dict[str, np.ndarray]:
    """テスト集合の先頭 n_samples 個の原入力と硬判定の復元を返す．

    Args:
        model (RandomBitsJSCC): モデル．
        noise (float): ε．VAE は LDPC 経由で復号する．
        method (str): `NECST` または `VAE_LDPC`．
        eval_seed (int): 評価シード．
        work_dir (Path): VAE の LDPC 中間ファイル．
        n_samples (int): 個数．

    Returns:
        dict[str, np.ndarray]: indices (n,)，original (n, 100)，recon (n, 100)．
    """
    indices = preview_indices(n_samples)
    inputs = torch.from_numpy(load_splits()["test"][indices])
    device = next(model.parameters()).device
    model.eval()
    set_seed(eval_seed)
    with torch.no_grad():
        if method == "VAE_LDPC":
            logits = model.encoder(inputs.to(device))
            bits = torch.distributions.Bernoulli(logits=logits).sample().cpu().numpy().astype(np.uint8)
            recovered, _ = ldpc_roundtrip(bits, noise, eval_seed, work_dir)
            recon = model.decoder(torch.from_numpy(recovered.astype(np.float32)).to(device))
        else:
            out = model(inputs.to(device), n_samples=1, apply_channel=True)
            recon = out["recon"][0]
        hard = _hard_from_logits(recon).cpu().numpy()
    return {"indices": indices, "original": inputs.numpy(), "recon": hard}


# ---------------------------------------------------------------------------
# ジョブ管理
# ---------------------------------------------------------------------------


def run_already_done(target_dir: Path) -> bool:
    """必須ファイルが揃っていれば学習を飛ばす．

    Args:
        target_dir (Path): 結果ディレクトリ．

    Returns:
        bool: 完了していれば True．
    """
    required = ["log.json", "best_model.pth", "last_checkpoint.pth", "test_metrics.json", "config.json", "timing.json"]
    return all((target_dir / name).is_file() for name in required)


def all_jobs(root: Path = OUTPUT_ROOT, epochs: int = EPOCHS) -> list[dict[str, Any]]:
    """全 36 モデルの一覧を通し番号付きで返す．

    Args:
        root (Path): 保存先のルート．
        epochs (int): エポック数．

    Returns:
        list[dict[str, Any]]: `train` へ渡すジョブ．`model_no` は 1 始まり．
    """
    jobs = []
    for number, (method, noise, seed) in enumerate(itertools.product(METHODS, NOISE_LEVELS, SEEDS), start=1):
        jobs.append(
            {
                "model_no": number,
                "target_dir": str(root / method / f"eps{noise:.1f}" / str(seed)),
                "seed": seed,
                "epochs": epochs,
                "batch_size": BATCH_SIZE,
                "hyperparams": {"method": method, "noise": noise, "epochs": epochs},
            }
        )
    return jobs


def build_jobs(mode: str) -> list[dict[str, Any]]:
    """実行する条件の一覧を返す．

    Args:
        mode (str): `smoke`，`phase2`，`full` のいずれか．

    Returns:
        list[dict[str, Any]]: `train` へ渡すジョブ．
    """
    if mode == "full":
        return all_jobs()
    if mode == "phase2":
        return [job for job in all_jobs() if job["hyperparams"]["noise"] == PHASE2_NOISE and job["seed"] == PHASE2_SEED]
    if mode == "smoke":
        return [
            job
            for job in all_jobs(root=SMOKE_ROOT, epochs=SMOKE_EPOCHS)
            if job["hyperparams"]["noise"] == PHASE2_NOISE and job["seed"] == PHASE2_SEED
        ]
    raise ValueError(f"未知の学習モード: {mode}")


def _record_error(job: dict[str, Any], exc_type: str, exc_text: str, trace: str) -> None:
    """失敗したモデルと例外を JSONL とターミナルへ残す．

    Args:
        job (dict[str, Any]): `build_jobs` の 1 件．
        exc_type (str): 例外クラス名．
        exc_text (str): 例外メッセージ．
        trace (str): トレースバック．

    Returns:
        None
    """
    method = job["hyperparams"]["method"]
    noise = float(job["hyperparams"]["noise"])
    announce(f"状態=エラー 手法={method} ε={noise:.1f} seed={job['seed']} モデル#{job['model_no']} {exc_type}: {exc_text}")
    _PATHS["error"].parent.mkdir(parents=True, exist_ok=True)
    record = {
        "status": "エラー",
        "phase": _PHASE["name"],
        "model_no": job["model_no"],
        "method": method,
        "noise": noise,
        "seed": job["seed"],
        "target_dir": job["target_dir"],
        "error_type": exc_type,
        "error": exc_text,
        "traceback": trace,
        "time": datetime.now().isoformat(timespec="seconds"),
    }
    with _PATHS["error"].open("a") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _worker(job: dict[str, Any], display: dict[str, Any], phase: str, paths: dict[str, str]) -> dict[str, Any]:
    """別プロセスで 1 モデルを学習する．

    Args:
        job (dict[str, Any]): `build_jobs` の 1 件．
        display (dict[str, Any]): 表示情報．
        phase (str): Phase 名．
        paths (dict[str, str]): 状態ファイル，進捗ログ，エラーログのパス．

    Returns:
        dict[str, Any]: ok，job，結果または例外情報．
    """
    _PHASE["name"] = phase
    _PATHS.update({key: Path(value) for key, value in paths.items()})
    try:
        result = train(
            target_dir=job["target_dir"],
            epochs=job["epochs"],
            batch_size=job["batch_size"],
            seed=job["seed"],
            hyperparams=job["hyperparams"],
            display=display,
        )
        return {"ok": True, "job": job, "result": result}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "job": job, "type": type(exc).__name__, "error": str(exc), "trace": traceback.format_exc()}


def _skip_completed(jobs: list[dict[str, Any]], n_models: int) -> list[dict[str, Any]]:
    """完了済みのジョブを告知して除き，未完了のジョブを返す．

    Args:
        jobs (list[dict[str, Any]]): ジョブ．
        n_models (int): 表示に使う全モデル数．

    Returns:
        list[dict[str, Any]]: 未完了のジョブ．
    """
    pending = []
    for job in jobs:
        if run_already_done(Path(job["target_dir"])):
            announce(
                f"状態=スキップ 手法={job['hyperparams']['method']} ε={float(job['hyperparams']['noise']):.1f} "
                f"seed={job['seed']} モデル#{job['model_no']}/{n_models} 完了済み"
            )
            continue
        pending.append(job)
    return pending


def run_jobs(jobs: list[dict[str, Any]], n_models: int, count_root: Path = OUTPUT_ROOT) -> int:
    """ジョブを順番に 1 つずつ学習する．完了済みはスキップする．

    Args:
        jobs (list[dict[str, Any]]): 学習するジョブ．
        n_models (int): 表示に使う全モデル数．
        count_root (Path): 完了数を数える保存先．

    Returns:
        int: 失敗したモデル数．
    """
    pending = _skip_completed(jobs, n_models)
    pace: dict[str, float | None] = {"sec_per_epoch": None, "eval_sec": None}
    failures = 0
    for run_index, job in enumerate(pending, start=1):
        display = {
            "model_no": job["model_no"],
            "n_models": n_models,
            "run_index": run_index,
            "run_total": len(pending),
            "count_root": str(count_root),
        }
        try:
            train(
                target_dir=job["target_dir"],
                epochs=job["epochs"],
                batch_size=job["batch_size"],
                seed=job["seed"],
                hyperparams=job["hyperparams"],
                display=display,
                pace=pace,
            )
        except Exception as exc:  # noqa: BLE001
            failures += 1
            _record_error(job, type(exc).__name__, str(exc), traceback.format_exc())
    return failures


def run_jobs_parallel(jobs: list[dict[str, Any]], n_models: int, workers: int) -> int:
    """ジョブを `workers` 個のプロセスで並列に学習する．完了済みはスキップする．

    各モデルの初期化とシャッフルは学習 seed だけで決まるため，並列数は結果に影響しない．
    各プロセスの残り時間は自分のモデルだけを数え，全体の残り時間は親プロセスが完了のたびに出す．

    Args:
        jobs (list[dict[str, Any]]): 学習するジョブ．
        n_models (int): 表示に使う全モデル数．
        workers (int): プロセス数．

    Returns:
        int: 失敗したモデル数．
    """
    pending = _skip_completed(jobs, n_models)
    paths = {key: str(value) for key, value in _PATHS.items()}
    failures = 0
    t0 = time.perf_counter()
    finished = 0
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        futures = []
        for job in pending:
            display = {"model_no": job["model_no"], "n_models": n_models, "run_index": 1, "run_total": 1, "count_root": str(OUTPUT_ROOT)}
            futures.append(pool.submit(_worker, job, display, _PHASE["name"], paths))
        for future in as_completed(futures):
            outcome = future.result()
            finished += 1
            if not outcome["ok"]:
                failures += 1
                _record_error(outcome["job"], outcome["type"], outcome["error"], outcome["trace"])
            elapsed = time.perf_counter() - t0
            remaining = len(pending) - finished
            eta = elapsed / finished * remaining
            announce(
                f"状態=全体 完了 {count_completed()}/{n_models} 今回 {finished}/{len(pending)} "
                f"並列 {workers} 経過 {_format_duration(elapsed)} 推定残り {_format_duration(eta)} 失敗 {failures}"
            )
    return failures


# ---------------------------------------------------------------------------
# Phase 1 のスモークテストと Phase 4 の再評価
# ---------------------------------------------------------------------------


def _compare_runs(reference: Path, resumed: Path) -> dict[str, Any]:
    """中断なしの run と，中断して再開した run の重み，Adam 状態，ログ，テスト指標を比べる．

    Args:
        reference (Path): 中断なしの run．
        resumed (Path): 中断して再開した run．

    Returns:
        dict[str, Any]: 一致の有無と最大差．
    """
    ref_ckpt = torch.load(reference / "last_checkpoint.pth", map_location="cpu", weights_only=False)
    res_ckpt = torch.load(resumed / "last_checkpoint.pth", map_location="cpu", weights_only=False)
    max_weight_diff = max(float((ref_ckpt["model"][key] - res_ckpt["model"][key]).abs().max()) for key in ref_ckpt["model"])
    adam_equal = all(
        torch.equal(ref_ckpt[name]["state"][index]["exp_avg"], res_ckpt[name]["state"][index]["exp_avg"])
        for name in ("optimizer_theta", "optimizer_phi")
        for index in ref_ckpt[name]["state"]
    )
    ref_log = json.loads((reference / "log.json").read_text())
    res_log = json.loads((resumed / "log.json").read_text())
    ref_test = json.loads((reference / "test_metrics.json").read_text())
    res_test = json.loads((resumed / "test_metrics.json").read_text())
    return {
        "max_abs_weight_diff": max_weight_diff,
        "adam_exp_avg_equal": bool(adam_equal),
        "log_equal": ref_log == res_log,
        "test_reference": ref_test["figure_hamming_rate"],
        "test_resumed": res_test["figure_hamming_rate"],
        "test_equal": ref_test["figure_hamming_rate"] == res_test["figure_hamming_rate"],
        "n_resumes": int(res_ckpt.get("n_resumes", 0)),
    }


def run_smoke() -> int:
    """Phase 1 のスモークテストを行う．

    1. ε = 0.1，seed 0 の NECST と VAE+LDPC を 3 epoch 学習し，テスト評価まで通す．
    2. 同じ条件を epoch 2 で中断し，再開して 3 epoch まで学習し，1 と一致するか確かめる．

    Returns:
        int: 失敗数．
    """
    jobs = build_jobs("smoke")
    failures = run_jobs(jobs, n_models=N_MODELS, count_root=SMOKE_ROOT)
    results: dict[str, Any] = {}
    for job in jobs:
        method = job["hyperparams"]["method"]
        resume_dir = SMOKE_ROOT / "resume_check" / method / "eps0.1" / "0"
        interrupted = {**job["hyperparams"], "interrupt_after_epoch": SMOKE_INTERRUPT_EPOCH}
        display = {"model_no": job["model_no"], "n_models": N_MODELS, "run_index": 1, "run_total": 1, "count_root": str(SMOKE_ROOT)}
        if not run_already_done(resume_dir):
            try:
                train(str(resume_dir), seed=job["seed"], epochs=SMOKE_EPOCHS, hyperparams=interrupted, display=display)
            except SimulatedInterrupt as exc:
                announce(f"状態=中断再現 手法={method} {exc}")
            train(str(resume_dir), seed=job["seed"], epochs=SMOKE_EPOCHS, hyperparams=job["hyperparams"], display=display)
        results[method] = _compare_runs(Path(job["target_dir"]), resume_dir)
    with (SMOKE_ROOT / "resume_check.json").open("w") as handle:
        json.dump(results, handle, indent=4)
    announce("再開の照合 " + json.dumps(results, ensure_ascii=False))
    ok = all(
        item["max_abs_weight_diff"] == 0.0 and item["adam_exp_avg_equal"] and item["log_equal"] and item["test_equal"]
        for item in results.values()
    )
    return failures + (0 if ok else 1)


def reevaluate_all() -> int:
    """完了済みの全モデルを最良チェックポイントから再評価し，保存したテスト指標と照合する．

    Returns:
        int: 照合が一致しなかったモデル数．
    """
    mismatches = 0
    rows = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for job in all_jobs():
        target = Path(job["target_dir"])
        if not run_already_done(target):
            continue
        method = job["hyperparams"]["method"]
        noise = float(job["hyperparams"]["noise"])
        objective, n_bits = _method_bits(method)
        model = load_model(n_bits=n_bits, noise=noise, vimco_samples=VIMCO_K, reg_param=REG_PARAM, objective=objective).to(device)
        work = target / "reeval"
        work.mkdir(exist_ok=True)
        metrics = evaluate_test(model, str(target / "best_model.pth"), method, noise, work)
        stored = json.loads((target / "test_metrics.json").read_text())
        same = float(metrics["figure_hamming_rate"]) == float(stored["figure_hamming_rate"])
        same_bce = float(metrics["mean_bce"]) == float(stored["mean_bce"])
        mismatches += 0 if (same and same_bce) else 1
        rows.append(
            {
                "model_no": job["model_no"],
                "method": method,
                "noise": noise,
                "seed": job["seed"],
                "stored": stored["figure_hamming_rate"],
                "reeval": metrics["figure_hamming_rate"],
                "equal": same,
                "mean_bce_equal": same_bce,
            }
        )
        with (work / "reeval_metrics.json").open("w") as handle:
            json.dump(metrics, handle, indent=4)
        announce(f"状態=再評価 手法={method} ε={noise:.1f} seed={job['seed']} 一致={same and same_bce} 処理 {len(rows)}/{N_MODELS}")
    with (OUTPUT_ROOT / "reeval_check.json").open("w") as handle:
        json.dump({"n_models": len(rows), "n_mismatch": mismatches, "rows": rows}, handle, indent=4)
    announce(f"再評価 {len(rows)} モデル，不一致 {mismatches}")
    return mismatches


def main() -> None:
    """Phase 1，Phase 2，Phase 3，Phase 4 の再評価のいずれかを実行する．

    Returns:
        None
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Phase 1: ε = 0.1，seed 0 の 2 モデルを 3 epoch と再開確認")
    parser.add_argument("--phase2", action="store_true", help="Phase 2: ε = 0.1，seed 0 の 2 モデルを 200 epoch")
    parser.add_argument("--full", action="store_true", help="Phase 3: 全 36 モデルを 200 epoch（完了済みはスキップ）")
    parser.add_argument("--reeval", action="store_true", help="Phase 4: 完了済み全モデルの再評価と照合")
    parser.add_argument("--workers", type=int, default=1, help="--full の並列プロセス数")
    args = parser.parse_args()
    modes = [name for name in ("smoke", "phase2", "full", "reeval") if getattr(args, name)]
    if len(modes) != 1:
        raise SystemExit("--smoke，--phase2，--full，--reeval のいずれか 1 つを指定してください")
    mode = modes[0]
    if mode == "smoke":
        _PATHS.update(status=SMOKE_ROOT / "train_status.txt", log=SMOKE_ROOT / "train_progress.log", error=SMOKE_ROOT / "errors.jsonl")
    _PATHS["log"].parent.mkdir(parents=True, exist_ok=True)
    _PHASE["name"] = {"smoke": "Phase 1", "phase2": "Phase 2", "full": "Phase 3", "reeval": "Phase 4"}[mode]
    announce(f"開始 mode={mode} workers={args.workers} device={'cuda' if torch.cuda.is_available() else 'cpu'}")
    t0 = time.perf_counter()
    if mode == "smoke":
        failures = run_smoke()
    elif mode == "reeval":
        failures = reevaluate_all()
    elif mode == "full" and args.workers > 1:
        failures = run_jobs_parallel(build_jobs(mode), n_models=N_MODELS, workers=args.workers)
    else:
        failures = run_jobs(build_jobs(mode), n_models=N_MODELS)
    if failures:
        announce(f"状態=エラー 実行を終了しました．mode={mode} 失敗={failures} 経過 {_format_duration(time.perf_counter() - t0)}")
        raise SystemExit(1)
    announce(f"状態=完了 すべての処理が正常に終了しました．mode={mode} 経過 {_format_duration(time.perf_counter() - t0)}")


if __name__ == "__main__":
    main()
