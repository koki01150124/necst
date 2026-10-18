"""Binary MNIST の NECST と VAE を学習する．

既定の実行は Phase 1 だけである．ε = 0.1，seed = 0，2 epoch．
`--eps01` は ε = 0.1，seed 0，1，2，200 epoch の 6 モデルだけを回す．
`--rest` は ε = 0.0，0.2，0.3，0.4，0.5 の 30 モデルを 200 epoch 学習する．
全条件は `--full` を付けたときだけ回す．
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import traceback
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

from data import load_dataloader, load_test_dataloader  # noqa: E402
from ldpc import (  # noqa: E402
    DEFAULT_ITERATIONS,
    apply_bsc,
    decode_received,
    encode_messages,
    prepare_rate_half_code,
)
from model import BinaryJSCC, load_model  # noqa: E402

# ---------------------------------------------------------------------------
# Order 020 の実験条件
# - Static Binarized MNIST: train 50000 / valid 10000 / test 10000
# - NECST: m = 100，VAE: m = 50，LDPC 後の送信長 = 100
# - ε ∈ {0.0, 0.1, 0.2, 0.3, 0.4, 0.5}，学習時と評価時を一致させる
# - epoch 200，batch 100，Adam lr 0.001，VIMCO K = 5，seed 0, 1, 2
# - 既定の `__main__` は Phase 1（ε = 0.1，seed = 0，2 epoch）だけを実行する
# Order 022
# - ε = 0.1 だけ，seed 0，1，2，200 epoch，NECST と VAE+LDPC
# - Phase 1 のディレクトリは使わない．LDPC の符号は seed 間で共通
# Order 024
# - 残り ε = 0.0，0.2，0.3，0.4，0.5．seed 0，1，2．200 epoch．合計 30 モデル
# - ε = 0.1 の重みと評価は再学習しない
# ---------------------------------------------------------------------------

OUTPUT_ROOT = ROOT / "outputs" / "ex003_binary_mnist_figure3"
FULL_NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
FULL_SEEDS = [0, 1, 2]
FULL_EPOCHS = 200
PHASE1_EPOCHS = 2
BATCH_SIZE = 100
LR = 0.001
VIMCO_K = 5
REG_PARAM = 0.001
TRANSMITTED_BITS = 100
VAE_BITS = 50
NECST_BITS = 100
STATUS_PATH = OUTPUT_ROOT / "train_status.txt"
ERROR_PATH = OUTPUT_ROOT / "errors.jsonl"
REST_NOISE_LEVELS = [0.0, 0.2, 0.3, 0.4, 0.5]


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
        outputs (dict[str, torch.Tensor]): recon，log_q，probs，model を含む．
        teacher_signals (torch.Tensor): 形状 (B, 784) の二値画像．

    Returns:
        dict[str, torch.Tensor]: theta_loss，phi_loss，reconstr_bound，mean_bce．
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
    二乗和や画素平均二乗誤差は別キーで残し，混同しない．

    Args:
        outputs (dict[str, torch.Tensor]): recon を含む．形状 (K, B, 784) または (B, 784)．
        teacher_signals (torch.Tensor): 形状 (B, 784)．

    Returns:
        dict[str, float]: hamming_rate，mean_bce，bce_sum，prob_mse，hard_l2_sum．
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
            `theta` と `phi` の Adam．None なら評価．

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


def _format_duration(seconds: float) -> str:
    """秒を時:分:秒にする．

    Args:
        seconds (float): 経過秒．

    Returns:
        str: ゼロ埋めの時:分:秒．
    """
    total = max(0, int(seconds))
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def _process_rss_bytes() -> int:
    """このプロセスの常駐メモリをバイトで返す．

    Returns:
        int: VmRSS．読めないときは 0．
    """
    status = Path("/proc/self/status")
    if not status.is_file():
        return 0
    for line in status.read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    return 0


def announce(message: str) -> None:
    """統合ターミナルと状態ファイルへ，同じ 1 行を即時に出す．

    Args:
        message (str): 学習中かどうかが分かる文．

    Returns:
        None
    """
    tqdm.write(message, file=sys.stdout)
    sys.stdout.flush()
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text(message + "\n")


def _eta_seconds(
    pace: dict[str, float | None],
    job_index: int,
    n_jobs: int,
    epoch: int,
    epochs: int,
    batch_fraction: float,
) -> float | None:
    """観測した 1 epoch の時間から，残りの学習全体の秒数を見積もる．

    Args:
        pace (dict[str, float | None]): `sec_per_epoch` と `eval_sec`．
        job_index (int): 現在のモデル番号．1 始まり．
        n_jobs (int): モデル数．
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
    later_jobs = int(n_jobs) - int(job_index)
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
        state (dict[str, Any]): 手法，ε，seed，epoch，ペース．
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
    overall = ((int(state["job_index"]) - 1) + within) / float(state["n_jobs"])
    eta = _eta_seconds(
        state.get("pace") or {},
        int(state["job_index"]),
        int(state["n_jobs"]),
        int(state["epoch"]),
        int(state["epochs"]),
        batch_index / n_batches,
    )
    eta_text = _format_duration(eta) if eta is not None else "計測中"
    val_loss = state.get("val_loss")
    val_text = f"{float(val_loss):.4f}" if val_loss is not None else "なし"
    return (
        f"{status} {state['job_index']}/{state['n_jobs']} "
        f"{state['method']} ε={float(state['noise']):.1f} seed={state['seed']} "
        f"epoch {state['epoch']}/{state['epochs']} "
        f"batch {batch_index}/{n_batches} "
        f"進捗 {overall * 100:.1f}% "
        f"loss={loss:.4f} val_loss={val_text} "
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
        handle.write(json.dumps(record) + "\n")


def epoch(
    model: BinaryJSCC,
    dataloader: torch.utils.data.DataLoader,
    optimizer: dict[str, torch.optim.Optimizer] | None = None,
    progress_state: dict[str, Any] | None = None,
) -> dict[str, float]:
    """1 エポックの平均指標を返す．

    Args:
        model (BinaryJSCC): モデル．
        dataloader (torch.utils.data.DataLoader): 入力と教師のローダー．
        optimizer (dict | None): 学習時の Adam．None なら評価．
        progress_state (dict | None): 学習エポックのとき，ターミナル表示に使う情報．

    Returns:
        dict[str, float]: 1 データあたりの平均．
    """
    device = next(model.parameters()).device
    totals: dict[str, float] = {}
    n_total = 0
    progress = tqdm(dataloader, leave=False, mininterval=0.5, dynamic_ncols=True, file=sys.stdout)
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
                int(progress_state["job_index"]),
                int(progress_state["n_jobs"]),
                int(progress_state["epoch"]),
                int(progress_state["epochs"]),
                batch_index / n_batches,
            )
            eta_text = _format_duration(eta) if eta is not None else "計測中"
            progress.set_postfix(status="学習中", loss=f"{loss_now:.4f}", ETA=eta_text, refresh=False)
            if batch_index % 100 == 0 or batch_index == n_batches:
                announce(_status_message(progress_state, "学習中", batch_index, n_batches, loss_now, elapsed))
        else:
            progress.set_postfix(loss=f"{loss_now:.4f}")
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


def train(
    target_dir: str,
    ModelClass: type = BinaryJSCC,
    load_dataloader_fn: Callable = load_dataloader,
    epochs: int = FULL_EPOCHS,
    batch_size: int = BATCH_SIZE,
    seed: int = 0,
    hyperparams: dict[str, Any] | None = None,
    job_index: int = 1,
    n_jobs: int = 1,
    pace: dict[str, float | None] | None = None,
) -> None:
    """1 条件を学習し，最良重みとログを保存する．

    最後のチェックポイントがありテストが未完了なら，そのエポックの続きから再開する．

    Args:
        target_dir (str): 保存先．
        ModelClass (type): モデルクラス．
        load_dataloader_fn (Callable): 学習と検証のローダーを返す関数．
        epochs (int): エポック数．
        batch_size (int): バッチサイズ．
        seed (int): 学習シード．
        hyperparams (dict[str, Any] | None): method，noise，epochs など．
        job_index (int): この実行での通し番号．1 始まり．
        n_jobs (int): この実行の条件数．
        pace (dict[str, float | None] | None): モデル間で共有する 1 epoch の秒数．

    Returns:
        None
    """
    if hyperparams is None:
        hyperparams = {}
    if pace is None:
        pace = {"sec_per_epoch": None, "eval_sec": None}
    method = str(hyperparams.get("method", "NECST"))
    objective, n_bits = _method_bits(method)
    noise = float(hyperparams.get("noise", 0.1))
    epochs = int(hyperparams.get("epochs", epochs))
    best_path = os.path.join(target_dir, "best_model.pth")
    last_path = os.path.join(target_dir, "last_checkpoint.pth")
    metrics_path = os.path.join(target_dir, "test_metrics.json")
    if os.path.isfile(metrics_path) and os.path.isfile(best_path) and os.path.isfile(last_path):
        return
    os.makedirs(target_dir, exist_ok=True)
    meta = {
        "method": method,
        "objective": objective,
        "noise": noise,
        "n_bits": n_bits,
        "transmitted_bits": TRANSMITTED_BITS if method == "VAE_LDPC" else n_bits,
        "lr": LR,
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
    }
    with open(os.path.join(target_dir, "config.json"), "w") as handle:
        json.dump(meta, handle, indent=4)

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
    best_val = float("inf")
    log_path = os.path.join(target_dir, "log.json")
    t0 = time.perf_counter()
    start_epoch = 1
    resumed = False
    last_val_loss: float | None = None
    if os.path.isfile(last_path) and os.path.isfile(log_path) and not os.path.isfile(metrics_path):
        logger = ResultLogger(log_path)
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer["theta"].load_state_dict(checkpoint["optimizer_theta"])
        optimizer["phi"].load_state_dict(checkpoint["optimizer_phi"])
        best_val = float(checkpoint["best_val_mean_bce"])
        completed = int(checkpoint["epoch"])
        for name in logger.names:
            logger.history[name] = list(logger.history[name])[: completed + 1]
        start_epoch = completed + 1
        t0 -= float(checkpoint.get("elapsed_sec", 0.0))
        if logger["val_loss"]:
            last_val_loss = float(logger["val_loss"][-1])
        if "rng" in checkpoint:
            _restore_rng(checkpoint["rng"], train_loader)
        else:
            announce(f"再開 {job_index}/{n_jobs} {method} ε={noise:.1f} seed={seed} 乱数状態はチェックポイントに無い")
        resumed = True
        elapsed_so_far = time.perf_counter() - t0
        if completed > 0:
            pace["sec_per_epoch"] = elapsed_so_far / completed
        announce(
            f"学習中 {job_index}/{n_jobs} {method} ε={noise:.1f} seed={seed} "
            f"epoch {start_epoch}/{epochs} 再開 経過 {_format_duration(elapsed_so_far)}"
        )
    else:
        logger = ResultLogger()
        logger.set_names(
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
        progress_path = Path(target_dir) / "progress.jsonl"
        if progress_path.exists():
            progress_path.unlink()
        announce(
            f"評価中 {job_index}/{n_jobs} {method} ε={noise:.1f} seed={seed} "
            f"epoch 0/{epochs} 初期評価"
        )

    def _log(train_metrics: dict[str, float], val_metrics: dict[str, float]) -> None:
        logger(
            train_metrics["loss"],
            train_metrics["hamming_rate"],
            train_metrics["mean_bce"],
            train_metrics["bce_sum"],
            train_metrics["prob_mse"],
            train_metrics["hard_l2_sum"],
            val_metrics["loss"],
            val_metrics["hamming_rate"],
            val_metrics["mean_bce"],
            val_metrics["bce_sum"],
            val_metrics["prob_mse"],
            val_metrics["hard_l2_sum"],
        )

    if not resumed:
        train_metrics0 = epoch(model, train_loader, optimizer=None)
        val_metrics0 = epoch(model, valid_loader, optimizer=None)
        _log(train_metrics0, val_metrics0)
        last_val_loss = float(val_metrics0["loss"])
        logger.save(log_path)
        _append_progress(
            target_dir,
            {
                "status": "評価中",
                "method": method,
                "noise": noise,
                "seed": seed,
                "epoch": 0,
                "epochs": epochs,
                "progress": 0.0,
                "train_loss": train_metrics0["loss"],
                "val_loss": val_metrics0["loss"],
                "val_mean_bce": val_metrics0["mean_bce"],
                "val_hamming_rate": val_metrics0["hamming_rate"],
                "elapsed_sec": time.perf_counter() - t0,
            },
        )
        state0 = {
            "method": method,
            "noise": noise,
            "seed": seed,
            "epoch": 1,
            "epochs": epochs,
            "job_index": job_index,
            "n_jobs": n_jobs,
            "pace": pace,
            "val_loss": last_val_loss,
        }
        announce(_status_message(state0, "評価中", 0, 1, train_metrics0["loss"], time.perf_counter() - t0))

    for ep in range(start_epoch, epochs + 1):
        progress_state = {
            "method": method,
            "noise": noise,
            "seed": seed,
            "epoch": ep,
            "epochs": epochs,
            "job_index": job_index,
            "n_jobs": n_jobs,
            "t0": t0,
            "pace": pace,
            "val_loss": last_val_loss,
        }
        train_metrics = epoch(
            model,
            train_loader,
            optimizer=optimizer,
            progress_state=progress_state,
        )
        announce(
            _status_message(
                progress_state,
                "評価中",
                0,
                1,
                train_metrics["loss"],
                time.perf_counter() - t0,
            )
        )
        val_metrics = epoch(model, valid_loader, optimizer=None)
        _log(train_metrics, val_metrics)
        last_val_loss = float(val_metrics["loss"])
        progress_state["val_loss"] = last_val_loss
        elapsed = time.perf_counter() - t0
        pace["sec_per_epoch"] = elapsed / ep
        if val_metrics["mean_bce"] < best_val:
            best_val = val_metrics["mean_bce"]
            torch.save(model.state_dict(), best_path)
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer_theta": optimizer["theta"].state_dict(),
                "optimizer_phi": optimizer["phi"].state_dict(),
                "epoch": ep,
                "best_val_mean_bce": best_val,
                "elapsed_sec": elapsed,
                "rng": _capture_rng(train_loader),
            },
            last_path,
        )
        logger.save(log_path)
        _append_progress(
            target_dir,
            {
                "status": "学習中",
                "method": method,
                "noise": noise,
                "seed": seed,
                "epoch": ep,
                "epochs": epochs,
                "job_index": job_index,
                "n_jobs": n_jobs,
                "progress": ((job_index - 1) + ep / epochs) / n_jobs,
                "train_loss": train_metrics["loss"],
                "val_loss": val_metrics["loss"],
                "val_mean_bce": val_metrics["mean_bce"],
                "val_hamming_rate": val_metrics["hamming_rate"],
                "elapsed_sec": elapsed,
                "eta_sec": _eta_seconds(pace, job_index, n_jobs, ep, epochs, 1.0),
                "rss_bytes": _process_rss_bytes(),
                "vram_bytes": int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0,
            },
        )
        announce(_status_message(progress_state, "学習中", 1, 1, train_metrics["loss"], elapsed))

    eval_t0 = time.perf_counter()
    announce(
        f"評価中 {job_index}/{n_jobs} {method} ε={noise:.1f} seed={seed} "
        f"テスト 10000 枚"
    )
    if os.path.exists(best_path):
        state = torch.load(best_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
    test_loader = load_test_dataloader(batch_size=batch_size, seed=seed)
    set_seed(seed)
    test_metrics = epoch(model, test_loader, optimizer=None)
    test_metrics["checkpoint"] = "best_val_mean_bce"
    test_metrics["eval_seed"] = seed
    test_metrics["channel_path"] = "collapsed_bsc"
    if method == "VAE_LDPC":
        ldpc_metrics = evaluate_vae_ldpc(
            model,
            test_loader,
            noise=noise,
            eval_seed=seed,
            work_dir=Path(target_dir) / "ldpc_eval",
        )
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
        repeat_ldpc = evaluate_vae_ldpc(
            model,
            test_loader,
            noise=noise,
            eval_seed=seed + 1,
            work_dir=Path(target_dir) / "ldpc_eval_repeat",
        )
        sampling["ldpc_hamming_a"] = test_metrics["ldpc_hamming_rate"]
        sampling["ldpc_hamming_b"] = repeat_ldpc["ldpc_hamming_rate"]
        sampling["ldpc_n_invalid_b"] = repeat_ldpc["ldpc_n_invalid"]
    with open(os.path.join(target_dir, "eval_sampling.json"), "w") as handle:
        json.dump(sampling, handle, indent=4)
    preview = collect_preview(model, test_loader, noise=noise, method=method, eval_seed=seed)
    np.savez(os.path.join(target_dir, "preview.npz"), **preview)
    with open(os.path.join(target_dir, "test_metrics.json"), "w") as handle:
        json.dump(test_metrics, handle, indent=4)
    peak = None
    if device.type == "cuda":
        peak = int(torch.cuda.max_memory_allocated())
    with open(os.path.join(target_dir, "resource.json"), "w") as handle:
        json.dump({"device": str(device), "peak_vram_bytes": peak}, handle, indent=4)
    pace["eval_sec"] = time.perf_counter() - eval_t0
    figure_hamming = test_metrics.get("ldpc_hamming_rate", test_metrics["hamming_rate"])
    announce(
        f"完了 {job_index}/{n_jobs} {method} ε={noise:.1f} seed={seed} "
        f"hamming={figure_hamming:.4f} "
        f"経過 {_format_duration(time.perf_counter() - t0)}"
    )


def evaluate_vae_ldpc(
    model: BinaryJSCC,
    dataloader: torch.utils.data.DataLoader,
    noise: float,
    eval_seed: int,
    work_dir: Path,
) -> dict[str, float]:
    """クリーンな 50 ビットを LDPC で 100 ビット送信し，ハミング率を測る．

    学習中の検証はチャネルを周辺化した 50 ビット復号である．
    この関数は最終テストだけで LDPC を通す．

    Args:
        model (BinaryJSCC): 学習済み VAE．
        dataloader (DataLoader): テストローダー．
        noise (float): 送信語に掛ける ε．
        eval_seed (int): 潜在サンプルと BSC のシード．
        work_dir (Path): LDPC の中間ファイル．

    Returns:
        dict[str, float]: `ldpc_` 接頭辞の指標と復号失敗数．
    """
    device = next(model.parameters()).device
    model.eval()
    set_seed(eval_seed)
    originals = []
    messages = []
    with torch.no_grad():
        for inputs, teacher in dataloader:
            inputs = inputs.to(device)
            logits = model.encoder(inputs)
            dist = torch.distributions.Bernoulli(logits=logits)
            bits = dist.sample()
            originals.append(teacher.cpu())
            messages.append(bits.cpu())
    source = torch.cat(messages, dim=0).numpy().astype(np.uint8)
    images = torch.cat(originals, dim=0)
    code = prepare_rate_half_code(n_transmitted=TRANSMITTED_BITS, n_source=VAE_BITS)
    if int(source.shape[1]) != VAE_BITS:
        raise RuntimeError(f"VAE の符号長が {source.shape[1]} です")
    encoded = encode_messages(source, code, work_dir)
    if encoded.shape[1] != TRANSMITTED_BITS:
        raise RuntimeError(f"送信長が {encoded.shape[1]} です")
    received = apply_bsc(encoded, noise, seed=eval_seed)
    flip_rate = float(np.mean(received != encoded)) if noise > 0 else 0.0
    recovered, stats = decode_received(received, code, eps=noise, work_dir=work_dir, max_iterations=DEFAULT_ITERATIONS)
    with torch.no_grad():
        logits = model.decoder(torch.from_numpy(recovered.astype(np.float32)).to(device))
        hard = _hard_from_logits(logits).cpu()
    diff = hard - images
    bce = F.binary_cross_entropy_with_logits(logits.cpu(), images, reduction="none")
    return {
        "ldpc_hamming_rate": float(diff.abs().mean().item()),
        "ldpc_mean_bce": float(bce.mean().item()),
        "ldpc_bce_sum": float(bce.sum(dim=-1).mean().item()),
        "ldpc_hard_l2_sum": float((diff ** 2).sum(dim=-1).mean().item()),
        "ldpc_prob_mse": float(((torch.sigmoid(logits.cpu()) - images) ** 2).mean().item()),
        "ldpc_n_blocks": stats["n_blocks"],
        "ldpc_n_invalid": stats["n_invalid"],
        "ldpc_check_fail_rate": float(stats["n_invalid"] / stats["n_blocks"]) if stats["n_blocks"] else 0.0,
        "ldpc_info_bit_error_rate": float(np.mean(recovered != source)),
        "ldpc_mean_iterations": stats["mean_iterations"],
        "ldpc_flip_rate": flip_rate,
        "ldpc_transmitted_bits": float(TRANSMITTED_BITS),
        "channel_path": "ldpc",
    }


def collect_preview(
    model: BinaryJSCC,
    dataloader: torch.utils.data.DataLoader,
    noise: float,
    method: str,
    eval_seed: int,
    n_images: int = 8,
) -> dict[str, np.ndarray]:
    """先頭数枚の原画像と硬判定再構成を返す．

    Args:
        model (BinaryJSCC): モデル．
        dataloader (DataLoader): テストローダー．
        noise (float): ε．VAE のプレビューは LDPC 経由．
        method (str): `NECST` または `VAE_LDPC`．
        eval_seed (int): 評価シード．
        n_images (int): 枚数．既定は 8．

    Returns:
        dict[str, np.ndarray]: original と recon，形状 (n, 28, 28)．
    """
    device = next(model.parameters()).device
    images, _ = next(iter(dataloader))
    images = images[:n_images]
    model.eval()
    set_seed(eval_seed)
    with torch.no_grad():
        if method == "VAE_LDPC":
            logits = model.encoder(images.to(device))
            bits = torch.distributions.Bernoulli(logits=logits).sample().cpu().numpy().astype(np.uint8)
            code = prepare_rate_half_code()
            work = Path(os.environ.get("TMPDIR", "/tmp")) / f"necst_preview_{eval_seed}"
            encoded = encode_messages(bits, code, work)
            received = apply_bsc(encoded, noise, seed=eval_seed)
            recovered, _ = decode_received(received, code, eps=noise, work_dir=work)
            recon = model.decoder(torch.from_numpy(recovered.astype(np.float32)).to(device))
        else:
            out = model(images.to(device), n_samples=1, apply_channel=True)
            recon = out["recon"][0]
        hard = _hard_from_logits(recon).cpu().numpy()
    original = images.numpy().reshape(-1, 28, 28)
    return {"original": original, "recon": hard.reshape(-1, 28, 28)}


def run_already_done(target_dir: Path) -> bool:
    """必須ファイルが揃っていれば学習を飛ばす．

    Args:
        target_dir (Path): 結果ディレクトリ．

    Returns:
        bool: 完了していれば True．
    """
    required = ["log.json", "best_model.pth", "last_checkpoint.pth", "test_metrics.json", "config.json"]
    return all((target_dir / name).is_file() for name in required)


def build_jobs(mode: str) -> list[dict[str, Any]]:
    """実行する条件の一覧を返す．

    Args:
        mode (str): `phase1`，`eps01`，`rest`，`full` のいずれか．

    Returns:
        list[dict[str, Any]]: `train` へ渡すジョブ．
    """
    if mode == "full":
        noises = FULL_NOISE_LEVELS
        seeds = FULL_SEEDS
        epochs = FULL_EPOCHS
        root = OUTPUT_ROOT
    elif mode == "eps01":
        noises = [0.1]
        seeds = [0, 1, 2]
        epochs = FULL_EPOCHS
        root = OUTPUT_ROOT
    elif mode == "rest":
        noises = REST_NOISE_LEVELS
        seeds = [0, 1, 2]
        epochs = FULL_EPOCHS
        root = OUTPUT_ROOT
    elif mode == "phase1":
        noises = [0.1]
        seeds = [0]
        epochs = PHASE1_EPOCHS
        root = OUTPUT_ROOT / "phase1"
    else:
        raise ValueError(f"未知の学習モード: {mode}")
    jobs = []
    for method in ("NECST", "VAE_LDPC"):
        for noise in noises:
            for seed in seeds:
                tag = f"eps{noise:.1f}"
                target = root / method / tag / str(seed)
                jobs.append(
                    {
                        "target_dir": str(target),
                        "seed": seed,
                        "epochs": epochs,
                        "batch_size": BATCH_SIZE,
                        "hyperparams": {"method": method, "noise": noise, "epochs": epochs},
                    }
                )
    return jobs


def _record_error(job_index: int, n_jobs: int, job: dict[str, Any], exc: BaseException) -> None:
    """失敗したモデルと例外を JSONL とターミナルへ残す．

    Args:
        job_index (int): モデル番号．1 始まり．
        n_jobs (int): モデル数．
        job (dict[str, Any]): `build_jobs` の 1 件．
        exc (BaseException): 捕捉した例外．

    Returns:
        None
    """
    method = job["hyperparams"]["method"]
    noise = float(job["hyperparams"]["noise"])
    message = (
        f"エラー {job_index}/{n_jobs} {method} ε={noise:.1f} seed={job['seed']} "
        f"{type(exc).__name__}: {exc}"
    )
    announce(message)
    ERROR_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "status": "エラー",
        "job_index": job_index,
        "n_jobs": n_jobs,
        "method": method,
        "noise": noise,
        "seed": job["seed"],
        "target_dir": job["target_dir"],
        "error_type": type(exc).__name__,
        "error": str(exc),
        "traceback": traceback.format_exc(),
    }
    with ERROR_PATH.open("a") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    """Phase 1，ε = 0.1，残り 5 条件，または明示された全条件を順に学習する．

    Returns:
        None
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="ε 6 点 × seed 3 × NECST/VAE を 200 epoch 学習する")
    parser.add_argument("--eps01", action="store_true", help="ε = 0.1，seed 0，1，2，NECST と VAE+LDPC を 200 epoch 学習する")
    parser.add_argument("--rest", action="store_true", help="ε = 0.0，0.2，0.3，0.4，0.5 の 30 モデルを 200 epoch 学習する")
    args = parser.parse_args()
    chosen = [name for name, enabled in (("--full", args.full), ("--eps01", args.eps01), ("--rest", args.rest)) if enabled]
    if len(chosen) > 1:
        raise SystemExit(" ".join(chosen) + " は同時に指定できません")
    if args.full:
        mode = "full"
        announce("全条件の学習を開始します")
    elif args.eps01:
        mode = "eps01"
        announce("ε = 0.1 の 6 モデルを 200 epoch 学習します．seed は 0，1，2 です")
    elif args.rest:
        mode = "rest"
        announce("残り 30 モデルを 200 epoch 学習します．ε = 0.0，0.2，0.3，0.4，0.5，seed は 0，1，2 です")
    else:
        mode = "phase1"
        announce("Phase 1 のみ実行します．ε = 0.1 の本学習は --eps01 です")
    jobs = build_jobs(mode)
    pace: dict[str, float | None] = {"sec_per_epoch": None, "eval_sec": None}
    failures = 0
    for index, job in enumerate(jobs, start=1):
        target = Path(job["target_dir"])
        method = job["hyperparams"]["method"]
        noise = float(job["hyperparams"]["noise"])
        if run_already_done(target):
            announce(f"完了 {index}/{len(jobs)} {method} ε={noise:.1f} seed={job['seed']} スキップ")
            continue
        try:
            train(
                target_dir=job["target_dir"],
                epochs=job["epochs"],
                batch_size=job["batch_size"],
                seed=job["seed"],
                hyperparams=job["hyperparams"],
                job_index=index,
                n_jobs=len(jobs),
                pace=pace,
            )
        except Exception as exc:
            failures += 1
            _record_error(index, len(jobs), job, exc)
    if failures:
        announce(f"エラー 学習のループを終了しました．mode={mode} 失敗={failures}")
        raise SystemExit(1)
    announce(f"完了 学習のループが終了しました．mode={mode} 条件数={len(jobs)}")


if __name__ == "__main__":
    main()
