"""Binary Omniglot の NECST と VAE+LDPC を学習し，テスト集合で評価する．

実行モード（同時に 1 つだけ指定する）:

- `--smoke`: Phase 1．ε = 0.1，seed 0 の 2 モデルを 3 epoch だけ学習し，
  中断と再開で重みが一致するかも確かめる．保存先は `phase1_smoke/` で，本学習には流用しない．
- `--phase2`: Phase 2．ε = 0.1，seed 0 の 2 モデルを 500 epoch 学習する．
- `--full`: Phase 3．全 36 モデルを 500 epoch 学習する．完了済みのモデルはスキップする．
- `--reeval`: Phase 4．完了済みの全モデルを最良チェックポイントから再評価し，保存値と照合する．
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import socket
import sys
import time
import traceback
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

from data import EXPECTED_ROWS, load_dataloader, load_splits, load_test_dataloader, preview_indices  # noqa: E402
from ldpc import (  # noqa: E402
    DEFAULT_ITERATIONS,
    N_SOURCE,
    N_TRANSMITTED,
    _ex003_ldpc,
    apply_bsc,
    decode_codewords,
    encode_messages,
    prepare_code,
)
from model import NECST_BITS, VAE_BITS, BinaryJSCC, load_model  # noqa: E402

# ---------------------------------------------------------------------------
# Order 026 の実験条件
# - Binary Omniglot（公式 convert_omniglot_h5.py の分割）: train 23845 / valid 500 / test 8070
# - NECST: m = 200．VAE: m = 100 を レート 1/2 LDPC で 200 bit にして送る
# - ε ∈ {0.0, 0.1, 0.2, 0.3, 0.4, 0.5}，学習時と評価時を一致させる
# - epoch 500，batch 100，Adam lr 0.001，VIMCO K = 5，エンコーダ L2 0.001，seed 0, 1, 2
# - LDPC は ex004 の n200_m100_s1，BP（prprp）最大 50 反復，検査成立で早期停止
# ---------------------------------------------------------------------------

OUTPUT_ROOT = ROOT / "outputs" / "ex005_binary_omniglot_figure3"
SMOKE_ROOT = OUTPUT_ROOT / "phase1_smoke"
NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
SEEDS = [0, 1, 2]
METHODS = ["NECST", "VAE_LDPC"]
EPOCHS = 500
SMOKE_EPOCHS = 3
SMOKE_INTERRUPT_EPOCH = 2
BATCH_SIZE = 100
LR = 0.001
VIMCO_K = 5
REG_PARAM = 0.001
PHASE2_NOISE = 0.1
PHASE2_SEED = 0
N_PREVIEW = 10

_PATHS: dict[str, Path] = {
    "status": OUTPUT_ROOT / "train_status.txt",
    "log": OUTPUT_ROOT / "train_progress.log",
    "error": OUTPUT_ROOT / "errors.jsonl",
}
_PHASE = {"name": "Phase 1"}


class SimulatedInterrupt(RuntimeError):
    """スモークテストで中断を再現するための例外．"""


# ---------------------------------------------------------------------------
# 目的関数と評価指標（ex003 と同じ処理）
# ---------------------------------------------------------------------------


def build_vimco_loss(nll: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """公式 `build_vimco_loss` と同じ制御変量と重みを作る．

    学習信号は画素ごとの交差エントロピーの和であり，対数尤度ではない．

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
        outputs (dict[str, torch.Tensor]): recon (K, B, 784)，log_q (K, B)，probs (B, m)，model を含む．
        teacher_signals (torch.Tensor): 形状 (B, 784) の二値画像．

    Returns:
        dict[str, torch.Tensor]: theta_loss，phi_loss，reconstr_bound，mean_bce（いずれもスカラー）．
    """
    recon = outputs["recon"]
    log_q = outputs["log_q"]
    k = recon.size(0)
    target = teacher_signals.unsqueeze(0).expand(k, -1, -1)
    per_pixel = F.binary_cross_entropy_with_logits(recon, target, reduction="none")
    nll = per_pixel.sum(dim=-1)
    local, weights, bound = build_vimco_loss(nll)
    theta_loss = (weights * nll).sum(dim=0).mean()
    phi_loss = (local * log_q + weights * nll).sum(dim=0).mean()
    model: BinaryJSCC = outputs["model"]
    phi_loss = phi_loss + model.encoder_l2_penalty()
    if model.objective == "vae":
        phi_loss = phi_loss + bernoulli_kl_uniform(outputs["probs"])
    return {
        "theta_loss": theta_loss,
        "phi_loss": phi_loss,
        "reconstr_bound": bound.mean(),
        "mean_bce": per_pixel.mean(),
    }


def _hard_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """ロジットを 0.5 閾値の 0/1 にする．

    Args:
        logits (torch.Tensor): 任意形状のロジット．

    Returns:
        torch.Tensor: 同じ形状の 0/1．ロジットが 0 以上なら 1．
    """
    return (logits >= 0).to(dtype=logits.dtype)


def metrics_func(
    outputs: dict[str, torch.Tensor],
    teacher_signals: torch.Tensor,
) -> dict[str, float]:
    """再構成誤差を複数の定義で返す．

    Figure 3 の比較に使うのは画素平均のハミング率 `hamming_rate` である．

    Args:
        outputs (dict[str, torch.Tensor]): recon を含む．形状 (K, B, 784) または (B, 784)．
        teacher_signals (torch.Tensor): 形状 (B, 784)．

    Returns:
        dict[str, float]: hamming_rate，mean_bce，bce_sum，prob_mse，hard_l2_sum（ミニバッチ平均）．
    """
    recon = outputs["recon"]
    if recon.dim() == 3:
        recon = recon[0]
    hard = _hard_from_logits(recon)
    diff = hard - teacher_signals
    per_image_hamming = diff.abs().mean(dim=-1)
    bce = F.binary_cross_entropy_with_logits(recon, teacher_signals, reduction="none")
    probs = torch.sigmoid(recon)
    return {
        "hamming_rate": float(per_image_hamming.mean().item()),
        "mean_bce": float(bce.mean().item()),
        "bce_sum": float(bce.sum(dim=-1).mean().item()),
        "prob_mse": float(((probs - teacher_signals) ** 2).mean().item()),
        "hard_l2_sum": float((diff ** 2).sum(dim=-1).mean().item()),
    }


def iteration(
    model: BinaryJSCC,
    inputs: torch.Tensor,
    teacher_signals: torch.Tensor,
    optimizer: dict[str, torch.optim.Optimizer] | None = None,
) -> dict[str, float]:
    """1 ミニバッチを学習または評価する．

    Args:
        model (BinaryJSCC): モデル．
        inputs (torch.Tensor): 形状 (B, 784)．
        teacher_signals (torch.Tensor): 形状 (B, 784)．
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
    tqdm.write(stamped, file=sys.stdout)
    sys.stdout.flush()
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
    """観測した 1 epoch の時間から，今回の実行で残る学習全体の秒数を見積もる．

    Args:
        pace (dict[str, float | None]): `sec_per_epoch` と `eval_sec`．
        run_index (int): 今回の実行で学習するモデルのうち何番目か．1 始まり．
        run_total (int): 今回の実行で学習するモデル数．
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
        state (dict[str, Any]): 手法，ε，seed，モデル番号，epoch，ペース．
        status (str): `学習中`，`評価中`，`完了`，`エラー` のいずれか．
        batch_index (int): 現在のバッチ番号．1 始まり．
        n_batches (int): バッチ総数．
        loss (float): その時点の train loss．
        elapsed (float): このモデルの経過秒．

    Returns:
        str: 進捗，損失，経過時間，ETA を含む 1 行．
    """
    n_batches = max(int(n_batches), 1)
    within = ((int(state["epoch"]) - 1) + batch_index / n_batches) / float(state["epochs"])
    overall = ((int(state["run_index"]) - 1) + within) / float(state["run_total"])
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
        f"{status} モデル {state['model_no']}/{state['n_models']} "
        f"{state['method']} ε={float(state['noise']):.1f} seed={state['seed']} "
        f"epoch {state['epoch']}/{state['epochs']} "
        f"batch {batch_index}/{n_batches} "
        f"進捗 {overall * 100:.1f}%（今回 {state['run_index']}/{state['run_total']} モデル目） "
        f"train_loss={loss:.4f} val_loss={val_text} "
        f"経過 {_format_duration(elapsed)} ETA {eta_text}"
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
        record (dict[str, Any]): epoch，損失，進捗率，経過時間．

    Returns:
        None
    """
    path = Path(target_dir) / "progress.jsonl"
    with path.open("a") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def epoch(
    model: BinaryJSCC,
    dataloader: torch.utils.data.DataLoader,
    optimizer: dict[str, torch.optim.Optimizer] | None = None,
    progress_state: dict[str, Any] | None = None,
) -> dict[str, float]:
    """1 エポックの平均指標を返す．

    Args:
        model (BinaryJSCC): モデル．
        dataloader (torch.utils.data.DataLoader): 入力と教師のローダー．各要素は (B, 784) の組．
        optimizer (dict | None): 学習時の Adam．None なら評価．
        progress_state (dict | None): 学習エポックのとき，ターミナル表示に使う情報．

    Returns:
        dict[str, float]: 1 データあたりの平均．
    """
    device = next(model.parameters()).device
    totals: dict[str, float] = {}
    n_total = 0
    desc = "train" if optimizer is not None else "eval"
    progress = tqdm(dataloader, desc=desc, leave=False, mininterval=0.5, dynamic_ncols=True, file=sys.stdout)
    n_batches = max(len(dataloader), 1)
    training = optimizer is not None and progress_state is not None
    for batch_index, (inputs, teacher_signals) in enumerate(progress, start=1):
        inputs = inputs.to(device)
        teacher_signals = teacher_signals.to(device)
        batch = int(inputs.size(0))
        metrics = iteration(model, inputs, teacher_signals, optimizer=optimizer)
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value) * batch
        n_total += batch
        loss_now = totals["loss"] / n_total
        if training:
            elapsed = time.perf_counter() - float(progress_state["t0"])
            eta = _eta_seconds(
                progress_state.get("pace") or {},
                int(progress_state["run_index"]),
                int(progress_state["run_total"]),
                int(progress_state["epoch"]),
                int(progress_state["epochs"]),
                batch_index / n_batches,
            )
            eta_text = _format_duration(eta) if eta is not None else "計測中"
            progress.set_postfix(status="学習中", loss=f"{loss_now:.4f}", ETA=eta_text, refresh=False)
            if batch_index % 50 == 0 or batch_index == n_batches:
                update_status(_status_message(progress_state, "学習中", batch_index, n_batches, loss_now, elapsed))
        else:
            progress.set_postfix(loss=f"{loss_now:.4f}", refresh=False)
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
    meta = {
        "dataset": "binary_omniglot (official convert_omniglot_h5.py split)",
        "n_train": EXPECTED_ROWS["train"],
        "n_valid": EXPECTED_ROWS["valid"],
        "n_test": EXPECTED_ROWS["test"],
        "valid_overlaps_train_first_500": True,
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
        "channel": "bsc",
        "activation": "leaky_relu_0.2",
        "decoder": "bernoulli_logits",
        "batch_norm": False,
        "checkpoint_selection": "min validation mean BCE (500 images)",
        "ldpc": {
            "code": "datasets/ex004_omniglot_decode_time/ldpc/n200_m100_s1",
            "decoder": "prprp",
            "max_iterations": DEFAULT_ITERATIONS,
            "early_stop": True,
        }
        if method == "VAE_LDPC"
        else None,
    }
    with open(os.path.join(target_dir, "config.json"), "w") as handle:
        json.dump(meta, handle, indent=4, ensure_ascii=False)


def train(
    target_dir: str,
    ModelClass: type = BinaryJSCC,
    load_dataloader_fn: Callable = load_dataloader,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    seed: int = 0,
    hyperparams: dict[str, Any] | None = None,
    display: dict[str, Any] | None = None,
    pace: dict[str, float | None] | None = None,
) -> None:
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
        display (dict[str, Any] | None): model_no，n_models，run_index，run_total．
        pace (dict[str, float | None] | None): モデル間で共有する 1 epoch の秒数と評価秒数．

    Returns:
        None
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
    best_path = os.path.join(target_dir, "best_model.pth")
    last_path = os.path.join(target_dir, "last_checkpoint.pth")
    metrics_path = os.path.join(target_dir, "test_metrics.json")
    log_path = os.path.join(target_dir, "log.json")
    if os.path.isfile(metrics_path) and os.path.isfile(best_path) and os.path.isfile(last_path):
        return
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
        **display,
    }
    best_val = float("inf")
    best_epoch = 0
    t0 = time.perf_counter()
    start_epoch = 1
    n_resumes = 0
    if os.path.isfile(last_path) and os.path.isfile(log_path):
        logger = ResultLogger(log_path)
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer["theta"].load_state_dict(checkpoint["optimizer_theta"])
        optimizer["phi"].load_state_dict(checkpoint["optimizer_phi"])
        best_val = float(checkpoint["best_val_mean_bce"])
        best_epoch = int(checkpoint.get("best_epoch", 0))
        completed = int(checkpoint["epoch"])
        n_resumes = int(checkpoint.get("n_resumes", 0)) + 1
        for name in logger.names:
            logger.history[name] = list(logger.history[name])[: completed + 1]
        start_epoch = completed + 1
        t0 -= float(checkpoint.get("elapsed_sec", 0.0))
        if logger["val_loss"]:
            state["val_loss"] = float(logger["val_loss"][-1])
        if "rng" not in checkpoint:
            raise RuntimeError(f"チェックポイントに乱数状態がありません: {last_path}")
        _restore_rng(checkpoint["rng"], train_loader)
        if completed > 0:
            pace["sec_per_epoch"] = float(checkpoint.get("elapsed_sec", 0.0)) / completed
        state["epoch"] = start_epoch
        announce(_status_message(state, "再開", 0, 1, float(logger["train_loss"][-1]), time.perf_counter() - t0))
    else:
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
                "val_mean_bce": val_metrics0["mean_bce"],
                "val_hamming_rate": val_metrics0["hamming_rate"],
                "elapsed_sec": time.perf_counter() - t0,
            },
        )

    epoch_bar = tqdm(
        range(start_epoch, epochs + 1),
        desc=f"[{display['model_no']}/{display['n_models']}] {method} ε={noise:.1f} seed={seed}",
        leave=False,
        dynamic_ncols=True,
        file=sys.stdout,
        initial=start_epoch - 1,
        total=epochs,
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
                "progress": ((display["run_index"] - 1) + ep / epochs) / display["run_total"],
                "train_loss": train_metrics["loss"],
                "val_loss": val_metrics["loss"],
                "train_mean_bce": train_metrics["mean_bce"],
                "val_mean_bce": val_metrics["mean_bce"],
                "val_hamming_rate": val_metrics["hamming_rate"],
                "best_epoch": best_epoch,
                "epoch_sec": time.perf_counter() - ep_t0,
                "elapsed_sec": elapsed,
                "eta_sec": _eta_seconds(pace, display["run_index"], display["run_total"], ep, epochs, 1.0),
                "rss_bytes": _proc_status_bytes("VmRSS"),
                "vram_peak_bytes": int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0,
            },
        )
        epoch_bar.set_postfix(train=f"{train_metrics['loss']:.2f}", val=f"{val_metrics['loss']:.2f}", best=best_epoch, refresh=False)
        line = _status_message(state, "学習中", 1, 1, train_metrics["loss"], elapsed) + f" best_epoch={best_epoch}"
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            announce(line)
        else:
            update_status(line)
        if interrupt_after is not None and ep == int(interrupt_after):
            epoch_bar.close()
            raise SimulatedInterrupt(f"epoch {ep} で中断を再現しました")
    epoch_bar.close()
    train_sec = time.perf_counter() - t0
    peak_train_vram = int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0

    eval_t0 = time.perf_counter()
    announce(_status_message(state, "評価中", 1, 1, float(logger["train_loss"][-1]), train_sec) + f" テスト {EXPECTED_ROWS['test']} 枚")
    test_metrics = evaluate_test(model, best_path, method, noise, seed, Path(target_dir), batch_size)
    eval_sec = time.perf_counter() - eval_t0
    pace["eval_sec"] = eval_sec
    epoch_secs = [float(json.loads(line)["epoch_sec"]) for line in (Path(target_dir) / "progress.jsonl").read_text().splitlines() if '"epoch_sec"' in line]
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
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    with open(os.path.join(target_dir, "timing.json"), "w") as handle:
        json.dump(timing, handle, indent=4)
    with open(os.path.join(target_dir, "resource.json"), "w") as handle:
        json.dump({"device": str(device), "peak_vram_bytes": timing["peak_vram_allocated_bytes"]}, handle, indent=4)
    with open(metrics_path, "w") as handle:
        json.dump(test_metrics, handle, indent=4)
    figure_hamming = test_metrics.get("ldpc_hamming_rate", test_metrics["hamming_rate"])
    announce(
        f"完了 モデル {display['model_no']}/{display['n_models']} {method} ε={noise:.1f} seed={seed} "
        f"test_hamming={figure_hamming:.5f} best_epoch={best_epoch} "
        f"学習 {_format_duration(train_sec)} 評価 {eval_sec:.1f}s"
    )


# ---------------------------------------------------------------------------
# テスト評価
# ---------------------------------------------------------------------------


def evaluate_test(
    model: BinaryJSCC,
    best_path: str,
    method: str,
    noise: float,
    seed: int,
    target_dir: Path,
    batch_size: int = BATCH_SIZE,
) -> dict[str, Any]:
    """最良チェックポイントを読み，テスト集合で評価し，評価乱数を変えた再測定とプレビューも保存する．

    Args:
        model (BinaryJSCC): 学習済みモデル（重みは best_path で上書きする）．
        best_path (str): 最良重みのパス．
        method (str): `NECST` または `VAE_LDPC`．
        noise (float): ε．
        seed (int): 学習シード．評価シードにも使う．
        target_dir (Path): 保存先．
        batch_size (int): バッチサイズ．

    Returns:
        dict[str, Any]: テスト指標．VAE+LDPC は `ldpc_` 接頭辞の指標を含む．
    """
    device = next(model.parameters()).device
    state = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    test_loader = load_test_dataloader(batch_size=batch_size, seed=seed)
    set_seed(seed)
    test_metrics: dict[str, Any] = epoch(model, test_loader, optimizer=None)
    test_metrics["checkpoint"] = "best_val_mean_bce"
    test_metrics["eval_seed"] = seed
    test_metrics["channel_path"] = "collapsed_bsc"
    test_metrics["n_test"] = len(test_loader.dataset)
    if method == "VAE_LDPC":
        ldpc_metrics = evaluate_vae_ldpc(model, test_loader, noise, seed, target_dir / "ldpc_eval")
        test_metrics.update(ldpc_metrics)
    set_seed(seed + 1)
    repeat = epoch(model, test_loader, optimizer=None)
    sampling = {
        "eval_seed_a": seed,
        "eval_seed_b": seed + 1,
        "hamming_a": test_metrics["hamming_rate"],
        "hamming_b": repeat["hamming_rate"],
        "mean_bce_a": test_metrics["mean_bce"],
        "mean_bce_b": repeat["mean_bce"],
    }
    if method == "VAE_LDPC":
        repeat_ldpc = evaluate_vae_ldpc(model, test_loader, noise, seed + 1, target_dir / "ldpc_eval_repeat")
        sampling["ldpc_hamming_a"] = test_metrics["ldpc_hamming_rate"]
        sampling["ldpc_hamming_b"] = repeat_ldpc["ldpc_hamming_rate"]
        sampling["ldpc_check_fail_rate_b"] = repeat_ldpc["ldpc_check_fail_rate"]
        sampling["ldpc_info_bit_error_rate_b"] = repeat_ldpc["ldpc_info_bit_error_rate"]
    with open(target_dir / "eval_sampling.json", "w") as handle:
        json.dump(sampling, handle, indent=4)
    preview = collect_preview(model, noise=noise, method=method, eval_seed=seed, work_dir=target_dir / "ldpc_preview")
    np.savez(target_dir / "preview.npz", **preview)
    return test_metrics


def _ldpc_roundtrip(
    source: np.ndarray,
    noise: float,
    eval_seed: int,
    work_dir: Path,
) -> tuple[np.ndarray, dict[str, Any]]:
    """100 bit の情報を LDPC で 200 bit にし，BSC と BP 復号を経て情報ビットへ戻す．

    検査方程式が成立しないブロックも，復号器が出力したビットをそのまま使う．
    ε = 0 では Neal の `decode` が誤り率 0 を受け付けないため，受信語（= 送信符号語）から抽出する．

    Args:
        source (np.ndarray): 形状 (N, 100) の 0/1．
        noise (float): ε．
        eval_seed (int): BSC のシード．
        work_dir (Path): 中間ファイルの置き場．

    Returns:
        tuple[np.ndarray, dict[str, Any]]: 復号後の情報ビット (N, 100) と，
            ブロックごとの valid (N,)，反復回数 (N,)，反転率などの統計．
    """
    code = prepare_code()
    if int(source.shape[1]) != N_SOURCE:
        raise RuntimeError(f"VAE の符号長が {source.shape[1]} です")
    encoded = encode_messages(source, code, work_dir)
    if encoded.shape[1] != N_TRANSMITTED:
        raise RuntimeError(f"送信長が {encoded.shape[1]} です")
    received = apply_bsc(encoded, noise, seed=eval_seed)
    _decoded, stats = decode_codewords(received, code, eps=noise, work_dir=work_dir, max_iterations=DEFAULT_ITERATIONS)
    decoded_path = work_dir / ("received.txt" if noise <= 0.0 else "decoded.txt")
    recovered = _ex003_ldpc.extract_messages(decoded_path, code, work_dir)
    if recovered.shape != source.shape:
        raise RuntimeError(f"抽出ブロックの形状が一致しません: {recovered.shape} / {source.shape}")
    info = {
        "valid": np.asarray(stats["valid"], dtype=np.uint8),
        "iterations": np.asarray(stats["iterations"], dtype=np.float64),
        "flip_rate": float(np.mean(received != encoded)),
        "codeword_error_rate": float(np.mean(_decoded != encoded)),
    }
    return recovered, info


def evaluate_vae_ldpc(
    model: BinaryJSCC,
    dataloader: torch.utils.data.DataLoader,
    noise: float,
    eval_seed: int,
    work_dir: Path,
) -> dict[str, float]:
    """チャネルを掛ける前の 100 bit を 1 標本引き，LDPC で 200 bit 送信してハミング率を測る．

    学習中の検証はチャネルを周辺化した 100 bit 復号である．LDPC は最終テストだけで通す．

    Args:
        model (BinaryJSCC): 学習済み VAE．
        dataloader (DataLoader): テストローダー．各要素は (B, 784) の組．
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
    images = torch.cat(originals, dim=0)
    recovered, info = _ldpc_roundtrip(source, noise, eval_seed, work_dir)
    with torch.no_grad():
        logits = model.decoder(torch.from_numpy(recovered.astype(np.float32)).to(device)).cpu()
    hard = _hard_from_logits(logits)
    diff = hard - images
    per_image = diff.abs().mean(dim=-1).numpy()
    bce = F.binary_cross_entropy_with_logits(logits, images, reduction="none")
    valid = info["valid"].astype(bool)
    np.savez_compressed(
        work_dir / "blocks.npz",
        valid=info["valid"],
        iterations=info["iterations"],
        per_image_hamming=per_image,
        info_bit_errors=(recovered != source).sum(axis=1),
    )
    n_blocks = int(source.shape[0])
    return {
        "ldpc_hamming_rate": float(per_image.mean()),
        "ldpc_mean_bce": float(bce.mean().item()),
        "ldpc_bce_sum": float(bce.sum(dim=-1).mean().item()),
        "ldpc_hard_l2_sum": float((diff ** 2).sum(dim=-1).mean().item()),
        "ldpc_prob_mse": float(((torch.sigmoid(logits) - images) ** 2).mean().item()),
        "ldpc_n_blocks": float(n_blocks),
        "ldpc_n_invalid": float(n_blocks - int(valid.sum())),
        "ldpc_check_fail_rate": float(1.0 - valid.mean()),
        "ldpc_info_bit_error_rate": float(np.mean(recovered != source)),
        "ldpc_codeword_bit_error_rate": info["codeword_error_rate"],
        "ldpc_mean_iterations": float(info["iterations"].mean()),
        "ldpc_flip_rate": info["flip_rate"],
        "ldpc_hamming_rate_valid_blocks": float(per_image[valid].mean()) if valid.any() else float("nan"),
        "ldpc_hamming_rate_invalid_blocks": float(per_image[~valid].mean()) if (~valid).any() else float("nan"),
        "ldpc_transmitted_bits": float(N_TRANSMITTED),
        "ldpc_source_bit_one_rate": float(source.mean()),
        "channel_path": "ldpc",
    }


def collect_preview(
    model: BinaryJSCC,
    noise: float,
    method: str,
    eval_seed: int,
    work_dir: Path,
    n_images: int = N_PREVIEW,
) -> dict[str, np.ndarray]:
    """固定規則で選んだテスト画像の原画像と硬判定再構成を返す．

    Args:
        model (BinaryJSCC): モデル．
        noise (float): ε．VAE は LDPC 経由で復号する．
        method (str): `NECST` または `VAE_LDPC`．
        eval_seed (int): 評価シード．
        work_dir (Path): VAE の LDPC 中間ファイル．
        n_images (int): 枚数．

    Returns:
        dict[str, np.ndarray]: indices (n,)，alphabet (n,)，char (n,)，
            original (n, 784)，recon (n, 784)．画素は公式の並び．
    """
    splits = load_splits()
    indices = preview_indices(n_images)
    images = torch.from_numpy(splits["test"][indices])
    device = next(model.parameters()).device
    model.eval()
    set_seed(eval_seed)
    with torch.no_grad():
        if method == "VAE_LDPC":
            logits = model.encoder(images.to(device))
            bits = torch.distributions.Bernoulli(logits=logits).sample().cpu().numpy().astype(np.uint8)
            recovered, _ = _ldpc_roundtrip(bits, noise, eval_seed, work_dir)
            recon = model.decoder(torch.from_numpy(recovered.astype(np.float32)).to(device))
        else:
            out = model(images.to(device), n_samples=1, apply_channel=True)
            recon = out["recon"][0]
        hard = _hard_from_logits(recon).cpu().numpy()
    return {
        "indices": indices,
        "alphabet": splits["test_alphabet"][indices],
        "char": splits["test_char"][indices],
        "original": images.numpy(),
        "recon": hard,
    }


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
        return [
            job
            for job in all_jobs()
            if job["hyperparams"]["noise"] == PHASE2_NOISE and job["seed"] == PHASE2_SEED
        ]
    if mode == "smoke":
        return [
            job
            for job in all_jobs(root=SMOKE_ROOT, epochs=SMOKE_EPOCHS)
            if job["hyperparams"]["noise"] == PHASE2_NOISE and job["seed"] == PHASE2_SEED
        ]
    raise ValueError(f"未知の学習モード: {mode}")


def _record_error(job: dict[str, Any], exc: BaseException) -> None:
    """失敗したモデルと例外を JSONL とターミナルへ残す．

    Args:
        job (dict[str, Any]): `build_jobs` の 1 件．
        exc (BaseException): 捕捉した例外．

    Returns:
        None
    """
    method = job["hyperparams"]["method"]
    noise = float(job["hyperparams"]["noise"])
    announce(
        f"エラー モデル {job['model_no']}/36 {method} ε={noise:.1f} seed={job['seed']} "
        f"{type(exc).__name__}: {exc}"
    )
    _PATHS["error"].parent.mkdir(parents=True, exist_ok=True)
    record = {
        "status": "エラー",
        "phase": _PHASE["name"],
        "model_no": job["model_no"],
        "method": method,
        "noise": noise,
        "seed": job["seed"],
        "target_dir": job["target_dir"],
        "error_type": type(exc).__name__,
        "error": str(exc),
        "traceback": traceback.format_exc(),
        "time": datetime.now().isoformat(timespec="seconds"),
    }
    with _PATHS["error"].open("a") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_jobs(jobs: list[dict[str, Any]], n_models: int) -> int:
    """ジョブを順番に 1 つずつ学習する．完了済みはスキップする．

    Args:
        jobs (list[dict[str, Any]]): 学習するジョブ．
        n_models (int): 表示に使う全モデル数．

    Returns:
        int: 失敗したモデル数．
    """
    pending = [job for job in jobs if not run_already_done(Path(job["target_dir"]))]
    for job in jobs:
        if job not in pending:
            method = job["hyperparams"]["method"]
            announce(
                f"スキップ モデル {job['model_no']}/{n_models} {method} "
                f"ε={float(job['hyperparams']['noise']):.1f} seed={job['seed']} 完了済み"
            )
    pace: dict[str, float | None] = {"sec_per_epoch": None, "eval_sec": None}
    failures = 0
    for run_index, job in enumerate(pending, start=1):
        display = {"model_no": job["model_no"], "n_models": n_models, "run_index": run_index, "run_total": len(pending)}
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
        except Exception as exc:
            failures += 1
            _record_error(job, exc)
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
    max_weight_diff = max(
        float((ref_ckpt["model"][key] - res_ckpt["model"][key]).abs().max()) for key in ref_ckpt["model"]
    )
    adam_equal = all(
        torch.equal(ref_ckpt[name]["state"][index]["exp_avg"], res_ckpt[name]["state"][index]["exp_avg"])
        for name in ("optimizer_theta", "optimizer_phi")
        for index in ref_ckpt[name]["state"]
    )
    ref_log = json.loads((reference / "log.json").read_text())
    res_log = json.loads((resumed / "log.json").read_text())
    ref_test = json.loads((reference / "test_metrics.json").read_text())
    res_test = json.loads((resumed / "test_metrics.json").read_text())
    key = "ldpc_hamming_rate" if "ldpc_hamming_rate" in ref_test else "hamming_rate"
    return {
        "max_abs_weight_diff": max_weight_diff,
        "adam_exp_avg_equal": bool(adam_equal),
        "log_equal": ref_log == res_log,
        "test_metric_key": key,
        "test_reference": ref_test[key],
        "test_resumed": res_test[key],
        "test_equal": ref_test[key] == res_test[key],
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
    failures = run_jobs(jobs, n_models=36)
    results: dict[str, Any] = {}
    for job in jobs:
        method = job["hyperparams"]["method"]
        resume_dir = SMOKE_ROOT / "resume_check" / method / "eps0.1" / "0"
        interrupted = {**job["hyperparams"], "interrupt_after_epoch": SMOKE_INTERRUPT_EPOCH}
        display = {"model_no": job["model_no"], "n_models": 36, "run_index": 1, "run_total": 1}
        if not run_already_done(resume_dir):
            try:
                train(str(resume_dir), seed=job["seed"], epochs=SMOKE_EPOCHS, hyperparams=interrupted, display=display)
            except SimulatedInterrupt as exc:
                announce(f"中断再現 {method} {exc}")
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
    for job in tqdm(all_jobs(), desc="再評価", leave=False, file=sys.stdout):
        target = Path(job["target_dir"])
        if not run_already_done(target):
            continue
        method = job["hyperparams"]["method"]
        noise = float(job["hyperparams"]["noise"])
        objective, n_bits = _method_bits(method)
        model = load_model(n_bits=n_bits, noise=noise, vimco_samples=VIMCO_K, reg_param=REG_PARAM, objective=objective)
        model = model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        work = target / "reeval"
        work.mkdir(exist_ok=True)
        metrics = evaluate_test(model, str(target / "best_model.pth"), method, noise, job["seed"], work)
        stored = json.loads((target / "test_metrics.json").read_text())
        key = "ldpc_hamming_rate" if method == "VAE_LDPC" else "hamming_rate"
        same = float(metrics[key]) == float(stored[key])
        mismatches += 0 if same else 1
        rows.append({"model_no": job["model_no"], "method": method, "noise": noise, "seed": job["seed"], "stored": stored[key], "reeval": metrics[key], "equal": same})
        with (work / "reeval_metrics.json").open("w") as handle:
            json.dump(metrics, handle, indent=4)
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
    parser.add_argument("--phase2", action="store_true", help="Phase 2: ε = 0.1，seed 0 の 2 モデルを 500 epoch")
    parser.add_argument("--full", action="store_true", help="Phase 3: 全 36 モデルを 500 epoch（完了済みはスキップ）")
    parser.add_argument("--reeval", action="store_true", help="Phase 4: 完了済み全モデルの再評価と照合")
    args = parser.parse_args()
    chosen = [name for name, flag in vars(args).items() if flag]
    if len(chosen) != 1:
        raise SystemExit("--smoke，--phase2，--full，--reeval のいずれか 1 つを指定してください")
    mode = chosen[0]
    if mode == "smoke":
        _PATHS.update(
            status=SMOKE_ROOT / "train_status.txt",
            log=SMOKE_ROOT / "train_progress.log",
            error=SMOKE_ROOT / "errors.jsonl",
        )
    _PHASE["name"] = {"smoke": "Phase 1", "phase2": "Phase 2", "full": "Phase 3", "reeval": "Phase 4"}[mode]
    announce(f"開始 mode={mode} device={'cuda' if torch.cuda.is_available() else 'cpu'}")
    t0 = time.perf_counter()
    if mode == "smoke":
        failures = run_smoke()
    elif mode == "reeval":
        failures = reevaluate_all()
    else:
        failures = run_jobs(build_jobs(mode), n_models=36)
    if failures:
        announce(f"エラー 実行を終了しました．mode={mode} 失敗={failures} 経過 {_format_duration(time.perf_counter() - t0)}")
        raise SystemExit(1)
    announce(f"完了 すべての処理が正常に終了しました．mode={mode} 経過 {_format_duration(time.perf_counter() - t0)}")


if __name__ == "__main__":
    main()
