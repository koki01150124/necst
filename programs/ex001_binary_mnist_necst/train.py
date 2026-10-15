"""NECSTの学習・評価ループ（Binary MNIST，BSC，VIMCO）．"""

from __future__ import annotations

import itertools
import json
import os
import sys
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
from model import NECST, load_model  # noqa: E402

# ---------------------------------------------------------------------------
# Order 001 実験条件メモ
# - 論文 Figure 3 (Binary MNIST, 100-bit NECST) の再構成誤差を再現
# - 学習ノイズ ε = test ノイズ ∈ {0.0, 0.1, 0.2, 0.3, 0.4, 0.5}
# - 公式実装既定: epochs=200, batch=100, lr=0.001, Adam, VIMCO K=5
# - enc_arch=500, dec_arch=500,500, reg_param=1e-4
# ---------------------------------------------------------------------------

OUTPUT_ROOT = ROOT / "outputs" / "ex001_binary_mnist_necst"


def build_vimco_loss(nll: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """VIMCOの制御変量と重要度重みを構築する（公式TF実装に準拠）．

    Args:
        nll (torch.Tensor): 形状 (K, B) のサンプル毎負の対数尤度．

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            - local_l: 形状 (K, B) の stop-gradient 付き学習信号
            - w: 形状 (K, B) の重要度重み（stop-gradient）
            - L_hat: 形状 (B,) のマルチサンプルバウンド
    """
    k, _ = nll.shape
    kf = float(k)
    l_logsumexp = torch.logsumexp(nll, dim=0, keepdim=True)  # (1, B)
    L_hat = l_logsumexp - np.log(kf)

    s = torch.sum(nll, dim=0, keepdim=True)  # (1, B)
    # leave-one-out: 対角は他サンプル平均，非対角は元の値
    # l_i[j, i, b] = (s - nll[i]) / (K-1) if j==i else nll[i]
    diff = (s - nll).unsqueeze(0)  # (1, K, B)
    diag_mask = torch.eye(k, device=nll.device, dtype=nll.dtype).unsqueeze(-1)  # (K, K, 1)
    off_diag_mask = 1.0 - diag_mask
    l_i_diag = (1.0 / (kf - 1.0)) * diff * diag_mask  # broadcast (1,K,B)*(K,K,1)
    l_stack = nll.unsqueeze(0).expand(k, -1, -1)  # (K, K, B)
    l_i = l_i_diag + off_diag_mask * l_stack
    L_hat_minus_i = torch.logsumexp(l_i, dim=1) - np.log(kf)  # (K, B)

    w = torch.exp(nll - l_logsumexp).detach()
    local_l = (L_hat - L_hat_minus_i).detach()
    return local_l, w, L_hat.squeeze(0)


def loss_func(
    outputs: dict[str, torch.Tensor],
    teacher_signals: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """VIMCO目的に基づくエンコーダ／デコーダ損失を計算する．

    Args:
        outputs (dict[str, torch.Tensor]): モデル出力（recon_logits, log_q, model参照用）．
        teacher_signals (torch.Tensor): 形状 (B, D) の教師画像．

    Returns:
        dict[str, torch.Tensor]:
            theta_loss, phi_loss, reconstr_bound, per_sample_nll を含む辞書．
    """
    recon_logits = outputs["recon_logits"]  # (K, B, D)
    log_q = outputs["log_q"]  # (K, B)
    k = recon_logits.size(0)
    x = teacher_signals.unsqueeze(0).expand(k, -1, -1)
    # サンプル毎に次元和をとった BCE = -log Bern(x | sigmoid(logits))
    per_dim_bce = F.binary_cross_entropy_with_logits(
        recon_logits, x, reduction="none"
    )
    nll = per_dim_bce.sum(dim=-1)  # (K, B)

    local_l, w, L_hat = build_vimco_loss(nll)
    theta_loss = (w * nll).sum(dim=0).mean()
    phi_loss = (local_l * log_q + w * nll).sum(dim=0).mean()

    model = outputs.get("model")
    if model is not None:
        phi_loss = phi_loss + model.encoder_l2_penalty()

    return {
        "loss": theta_loss.detach(),  # ログ用代表値
        "theta_loss": theta_loss,
        "phi_loss": phi_loss,
        "reconstr_bound": L_hat.mean(),
        "per_sample_nll": nll.mean(),
    }


def metrics_func(
    outputs: dict[str, torch.Tensor],
    teacher_signals: torch.Tensor,
) -> dict[str, float]:
    """再構成品質の評価指標を計算する．

    Args:
        outputs (dict[str, torch.Tensor]): recon_logits を含む出力．
        teacher_signals (torch.Tensor): 形状 (B, D) の教師画像．

    Returns:
        dict[str, float]: mean_bce, mean_l1, ber（1データあたり平均）の辞書．
            ber は sigmoid 後に 0.5 で二値化した画素のハミング距離率．
    """
    recon_logits = outputs["recon_logits"]
    # 評価時は先頭サンプル，または単一サンプルを使用
    if recon_logits.dim() == 3:
        logits = recon_logits[0]
    else:
        logits = recon_logits
    bce = F.binary_cross_entropy_with_logits(logits, teacher_signals, reduction="none")
    mean_bce = bce.mean().item()
    probs = torch.sigmoid(logits)
    mean_l1 = (probs - teacher_signals).abs().mean().item()
    hard = (probs >= 0.5).float()
    ber = (hard != teacher_signals).float().mean().item()
    return {"mean_bce": mean_bce, "mean_l1": mean_l1, "ber": ber}


def iteration(
    model: NECST,
    inputs: torch.Tensor,
    teacher_signals: torch.Tensor,
    optimizer: dict[str, torch.optim.Optimizer] | None = None,
) -> dict[str, float]:
    """1ミニバッチの学習または評価を行う．

    Args:
        model (NECST): NECSTモデル．
        inputs (torch.Tensor): 形状 (B, D) の入力．
        teacher_signals (torch.Tensor): 形状 (B, D) の教師信号．
        optimizer (dict[str, torch.optim.Optimizer] | None):
            {'theta': decoder用, 'phi': encoder用}．Noneなら評価のみ．

    Returns:
        dict[str, float]: 損失と評価指標の辞書．
    """
    if optimizer is not None:
        model.train()
        out = model(inputs, n_samples=model.vimco_samples, deterministic=False)
        out["model"] = model
        losses = loss_func(out, teacher_signals)

        if isinstance(optimizer, dict):
            # 公式TF実装と同様，theta損失はdecoderのみ，phi損失はencoderのみ更新する
            optimizer["theta"].zero_grad(set_to_none=True)
            optimizer["phi"].zero_grad(set_to_none=True)
            dec_params = list(model.decoder.parameters())
            enc_params = list(model.encoder.parameters())
            grads_theta = torch.autograd.grad(
                losses["theta_loss"], dec_params, retain_graph=True, allow_unused=True
            )
            grads_phi = torch.autograd.grad(
                losses["phi_loss"], enc_params, allow_unused=True
            )
            for param, grad in zip(dec_params, grads_theta):
                if grad is not None:
                    param.grad = grad
            for param, grad in zip(enc_params, grads_phi):
                if grad is not None:
                    param.grad = grad
            optimizer["theta"].step()
            optimizer["phi"].step()
        else:
            raise TypeError("NECSTではoptimizerはdict型である必要がある")

        metrics = metrics_func(out, teacher_signals)
        return {
            "loss": float(losses["reconstr_bound"].detach().item()),
            "theta_loss": float(losses["theta_loss"].detach().item()),
            "phi_loss": float(losses["phi_loss"].detach().item()),
            **metrics,
        }

    model.eval()
    with torch.no_grad():
        out = model(inputs, n_samples=1, deterministic=False)
        metrics = metrics_func(out, teacher_signals)
        return {
            "loss": metrics["mean_bce"],
            "mean_bce": metrics["mean_bce"],
            "mean_l1": metrics["mean_l1"],
            "ber": metrics["ber"],
        }


def epoch(
    model: NECST,
    dataloader: torch.utils.data.DataLoader,
    optimizer: dict[str, torch.optim.Optimizer] | None = None,
) -> dict[str, float]:
    """1エポック分の学習または評価を行う．

    Args:
        model (NECST): モデル．
        dataloader (DataLoader): データローダー．
        optimizer (dict | None): 最適化器辞書．Noneなら評価．

    Returns:
        dict[str, float]: 1データあたりの平均指標．
    """
    device = next(model.parameters()).device
    totals: dict[str, float] = {}
    n_total = 0

    pbar = tqdm(dataloader, leave=False)
    for inputs, teacher_signals in pbar:
        inputs = inputs.to(device)
        teacher_signals = teacher_signals.to(device)
        batch_size = inputs.size(0)
        metrics = iteration(model, inputs, teacher_signals, optimizer=optimizer)

        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value) * batch_size
        n_total += batch_size

        avg_now = {k: totals[k] / n_total for k in totals}
        pbar.set_postfix({k: f"{v:.4f}" for k, v in avg_now.items() if k in ("loss", "mean_l1")})

    return {k: totals[k] / max(n_total, 1) for k in totals}


def train(
    target_dir: str,
    ModelClass: type = NECST,
    load_dataloader_fn: Callable = load_dataloader,
    epochs: int = 200,
    batch_size: int = 100,
    seed: int = 0,
    hyperparams: dict[str, Any] | None = None,
) -> None:
    """NECSTを学習し，結果を target_dir に保存する．

    Args:
        target_dir (str): 結果保存ディレクトリ．
        ModelClass (type): モデルクラス．
        load_dataloader_fn (Callable): DataLoader生成関数．
        epochs (int): エポック数．
        batch_size (int): バッチサイズ．
        seed (int): 乱数シード．
        hyperparams (dict[str, Any] | None): モデル・最適化のハイパーパラメータ．

    Returns:
        None
    """
    if hyperparams is None:
        hyperparams = {}

    noise = float(hyperparams.get("noise", 0.1))
    lr = float(hyperparams.get("lr", 0.001))
    n_bits = int(hyperparams.get("n_bits", 100))
    vimco_samples = int(hyperparams.get("vimco_samples", 5))
    reg_param = float(hyperparams.get("reg_param", 1e-4))
    enc_hidden = hyperparams.get("enc_hidden", [500])
    dec_hidden = hyperparams.get("dec_hidden", [500, 500])

    os.makedirs(target_dir, exist_ok=True)
    meta = {
        "noise": noise,
        "lr": lr,
        "n_bits": n_bits,
        "vimco_samples": vimco_samples,
        "reg_param": reg_param,
        "enc_hidden": enc_hidden,
        "dec_hidden": dec_hidden,
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "channel": "bsc",
        "dataset": "BinaryMNIST",
    }
    with open(os.path.join(target_dir, "config.json"), "w") as f:
        json.dump(meta, f, indent=4)

    set_seed(seed)
    train_loader, valid_loader = load_dataloader_fn(seed=seed, batch_size=batch_size)

    model = load_model(
        ModelClass=ModelClass,
        seed=seed,
        n_bits=n_bits,
        enc_hidden=enc_hidden,
        dec_hidden=dec_hidden,
        noise=noise,
        vimco_samples=vimco_samples,
        reg_param=reg_param,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    optimizer = {
        "theta": torch.optim.Adam(model.decoder.parameters(), lr=lr),
        "phi": torch.optim.Adam(model.encoder.parameters(), lr=lr),
    }

    logger = ResultLogger()
    logger.set_names(
        "train_loss",
        "train_mean_bce",
        "train_mean_l1",
        "train_ber",
        "val_loss",
        "val_mean_bce",
        "val_mean_l1",
        "val_ber",
    )

    best_val = float("inf")
    best_path = os.path.join(target_dir, "best_model.pth")
    last_path = os.path.join(target_dir, "last_checkpoint.pth")

    # 0エポック目（初期状態）の評価
    train_metrics0 = epoch(model, train_loader, optimizer=None)
    val_metrics0 = epoch(model, valid_loader, optimizer=None)
    logger(
        train_metrics0["loss"],
        train_metrics0["mean_bce"],
        train_metrics0["mean_l1"],
        train_metrics0["ber"],
        val_metrics0["loss"],
        val_metrics0["mean_bce"],
        val_metrics0["mean_l1"],
        val_metrics0["ber"],
    )
    print(
        f"[epoch 0] train_bce={train_metrics0['mean_bce']:.4f} "
        f"val_bce={val_metrics0['mean_bce']:.4f} val_ber={val_metrics0['ber']:.4f}"
    )

    for ep in range(1, epochs + 1):
        train_metrics = epoch(model, train_loader, optimizer=optimizer)
        val_metrics = epoch(model, valid_loader, optimizer=None)
        logger(
            train_metrics["loss"],
            train_metrics["mean_bce"],
            train_metrics["mean_l1"],
            train_metrics["ber"],
            val_metrics["loss"],
            val_metrics["mean_bce"],
            val_metrics["mean_l1"],
            val_metrics["ber"],
        )
        print(
            f"[epoch {ep}/{epochs}] "
            f"train_loss={train_metrics['loss']:.4f} "
            f"train_bce={train_metrics['mean_bce']:.4f} "
            f"val_bce={val_metrics['mean_bce']:.4f} "
            f"val_ber={val_metrics['ber']:.4f} "
            f"val_l1={val_metrics['mean_l1']:.4f}"
        )

        # 検証BCEが最良なら重みを保存
        if val_metrics["mean_bce"] < best_val:
            best_val = val_metrics["mean_bce"]
            torch.save(model.state_dict(), best_path)

        torch.save(
            {
                "model": model.state_dict(),
                "optimizer_theta": optimizer["theta"].state_dict(),
                "optimizer_phi": optimizer["phi"].state_dict(),
                "epoch": ep,
                "best_val": best_val,
            },
            last_path,
        )
        logger.save(os.path.join(target_dir, "log.json"))

    # 最良モデルでテストセット評価
    if os.path.exists(best_path):
        state = torch.load(best_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
    test_loader = load_test_dataloader(batch_size=batch_size)
    test_metrics = epoch(model, test_loader, optimizer=None)
    with open(os.path.join(target_dir, "test_metrics.json"), "w") as f:
        json.dump(test_metrics, f, indent=4)
    print(f"[test] bce={test_metrics['mean_bce']:.4f} l1={test_metrics['mean_l1']:.4f}")


def run_already_done(target_dir: Path) -> bool:
    """正常終了済みかどうかを判定する．

    Args:
        target_dir (Path): 結果ディレクトリ．

    Returns:
        bool: log.json と best_model.pth と test_metrics.json があればTrue．
    """
    return (
        (target_dir / "log.json").exists()
        and (target_dir / "best_model.pth").exists()
        and (target_dir / "test_metrics.json").exists()
    )


def _train_one(job: dict[str, Any]) -> str:
    """1条件の学習を実行する（マルチプロセス用ワーカー）．

    Args:
        job (dict[str, Any]): target_dir, seed, epochs, batch_size, hyperparams を含む辞書．

    Returns:
        str: 完了した target_dir のパス文字列．
    """
    target_dir = Path(job["target_dir"])
    if run_already_done(target_dir):
        return f"skip:{target_dir}"
    train(
        target_dir=str(target_dir),
        epochs=int(job["epochs"]),
        batch_size=int(job["batch_size"]),
        seed=int(job["seed"]),
        hyperparams=job["hyperparams"],
    )
    return f"done:{target_dir}"


def estimate_parallel_workers(peak_vram_gb: float = 0.1, safety: float = 0.4) -> int:
    """計測したVRAM使用量から並列ワーカー数を推定する．

    Args:
        peak_vram_gb (float): 1ジョブあたりのピークVRAM（GB）．
        safety (float): 空きメモリに対する安全率．

    Returns:
        int: 推奨ワーカー数（下限1，上限8）．
    """
    if not torch.cuda.is_available():
        return max(1, min(4, (os.cpu_count() or 4) // 4))
    total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    reserved = torch.cuda.memory_reserved(0) / (1024 ** 3)
    usable = max(total - reserved, 0.0) * safety
    workers = int(usable // max(peak_vram_gb, 0.05))
    return max(1, min(workers, 8))


def main() -> None:
    """ハイパーパラメータ×シードのグリッドで学習を実行する．"""
    import multiprocessing as mp

    # 論文 Figure 3 に対応するノイズレベル
    noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    seeds = [0, 1, 2]
    epochs = 200
    batch_size = 100
    lr = 0.001
    n_bits = 100

    jobs: list[dict[str, Any]] = []
    for noise, seed in itertools.product(noise_levels, seeds):
        method = "NECST"
        hp_name = f"noise{noise}_bits{n_bits}_lr{lr}_bs{batch_size}"
        target_dir = OUTPUT_ROOT / method / hp_name / str(seed)
        jobs.append(
            {
                "target_dir": str(target_dir),
                "epochs": epochs,
                "batch_size": batch_size,
                "seed": seed,
                "hyperparams": {
                    "noise": noise,
                    "lr": lr,
                    "n_bits": n_bits,
                    "vimco_samples": 5,
                    "reg_param": 1e-4,
                    "enc_hidden": [500],
                    "dec_hidden": [500, 500],
                },
            }
        )

    # スモーク計測に基づくVRAM ≈ 0.09GB → 安全側で0.15GBとして並列数を決定
    n_workers = estimate_parallel_workers(peak_vram_gb=0.15, safety=0.35)
    print(f"Launching {len(jobs)} jobs with {n_workers} workers")

    # CUDA + fork は不安定なため spawn を使用
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers) as pool:
        for result in pool.imap_unordered(_train_one, jobs):
            print(result)


if __name__ == "__main__":
    main()
