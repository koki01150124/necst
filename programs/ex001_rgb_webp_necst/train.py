"""NECSTの学習・評価ループ（CIFAR-10 / SVHN / CelebA，BSC，VIMCO，Figure 2）．"""

from __future__ import annotations

import itertools
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".ai" / "ai-dev-kit" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from machine_learning_utils import ResultLogger, set_seed  # noqa: E402

from data import load_dataloader, load_test_dataloader  # noqa: E402
from model import NECST, load_model  # noqa: E402

# ---------------------------------------------------------------------------
# Order 001 実験条件メモ（論文 Figure 2 / Appendix A.4–A.6）
# - CIFAR-10: m=500, epochs=500, lr=0.001, reg=0.001
# - SVHN:     m=500, epochs=500, lr=0.001, reg=0.001
# - CelebA:   m=1000, epochs=500, lr=0.0001, reg=0.001
# - VIMCO K=5，Adam，BSC ε ∈ {0.0,...,0.4}（学習=テスト；Figure 2）
# - 歪み: 画素和の二乗誤差（Gaussian decoder / 公式実装の squared_difference）
#
# Order 005: CIFAR-10 のみ，seed={0,1,2}，SVHN/CelebA は実施しない
# Order 007: 学習ノイズから ε=0.5 を除外（Figure 2 対象は ε≤0.4）
# Order 016: Experiment B は hyperparams['bn_mode']='frozen' のときだけ正規化を固定する
# Order 017: Experiment C は hyperparams['l2_mode']='kernel_half' のときだけ
#            エンコーダの畳み込み・全結合 weight に 0.5 * reg_param * ||W||^2 を掛ける
# Order 019: Experiment B+C は bn_mode='frozen' と l2_mode='kernel_half' を同時に指定する．
#            既定の学習は batch と all のまま．B または C の重みでは初期化しない．
# ---------------------------------------------------------------------------

OUTPUT_ROOT = ROOT / "outputs" / "ex001_rgb_webp_necst"

# Figure 2 学習・評価で用いる BSC ビット反転確率（ε=0.5 は容量0のため除外）
FIGURE2_NOISE_LEVELS: list[float] = [0.0, 0.1, 0.2, 0.3, 0.4]

DATASET_DEFAULTS: dict[str, dict[str, Any]] = {
    "cifar10": {"n_bits": 500, "lr": 1e-3, "epochs": 500, "reg_param": 1e-3},
    "svhn": {"n_bits": 500, "lr": 1e-3, "epochs": 500, "reg_param": 1e-3},
    "celeba": {"n_bits": 1000, "lr": 1e-4, "epochs": 500, "reg_param": 1e-3},
}


def build_vimco_loss(nll: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """VIMCOの制御変量と重要度重みを構築する（公式TF実装に準拠）．

    Args:
        nll (torch.Tensor): 形状 (K, B) のサンプル毎再構成誤差．

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            local_l (K, B)，w (K, B)，L_hat (B,)．
    """
    k, _ = nll.shape
    kf = float(k)
    l_logsumexp = torch.logsumexp(nll, dim=0, keepdim=True)
    L_hat = l_logsumexp - np.log(kf)
    s = torch.sum(nll, dim=0, keepdim=True)
    diff = (s - nll).unsqueeze(0)
    diag_mask = torch.eye(k, device=nll.device, dtype=nll.dtype).unsqueeze(-1)
    off_diag_mask = 1.0 - diag_mask
    l_i_diag = (1.0 / (kf - 1.0)) * diff * diag_mask
    l_stack = nll.unsqueeze(0).expand(k, -1, -1)
    l_i = l_i_diag + off_diag_mask * l_stack
    L_hat_minus_i = torch.logsumexp(l_i, dim=1) - np.log(kf)
    w = torch.exp(nll - l_logsumexp).detach()
    local_l = (L_hat - L_hat_minus_i).detach()
    return local_l, w, L_hat.squeeze(0)


def loss_func(
    outputs: dict[str, torch.Tensor],
    teacher_signals: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """VIMCO目的に基づくエンコーダ／デコーダ損失を計算する．

    Args:
        outputs (dict[str, torch.Tensor]): recon, log_q, model を含む出力．
        teacher_signals (torch.Tensor): 形状 (B, C, H, W) の教師画像．

    Returns:
        dict[str, torch.Tensor]: theta_loss, phi_loss, reconstr_bound 等．
    """
    recon = outputs["recon"]  # (K, B, C, H, W)
    log_q = outputs["log_q"]  # (K, B)
    k = recon.size(0)
    x = teacher_signals.unsqueeze(0).expand(k, -1, -1, -1, -1)
    # 公式実装: reduce_sum(squared_difference) over spatial+channel → (K, B)
    nll = ((recon - x) ** 2).sum(dim=(2, 3, 4))

    local_l, w, L_hat = build_vimco_loss(nll)
    theta_loss = (w * nll).sum(dim=0).mean()
    phi_loss = (local_l * log_q + w * nll).sum(dim=0).mean()

    model = outputs.get("model")
    if model is not None:
        phi_loss = phi_loss + model.encoder_l2_penalty()

    return {
        "loss": theta_loss.detach(),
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
        outputs (dict[str, torch.Tensor]): recon を含む出力．
        teacher_signals (torch.Tensor): 形状 (B, C, H, W) の教師画像．

    Returns:
        dict[str, float]: mean_l2_sum（画像あたり），mean_mse（画素あたり），mean_l1．
    """
    recon = outputs["recon"]
    if recon.dim() == 5:
        recon = recon[0]
    diff = recon - teacher_signals
    per_image_l2 = (diff ** 2).sum(dim=(1, 2, 3))
    mean_l2_sum = per_image_l2.mean().item()
    mean_mse = (diff ** 2).mean().item()
    mean_l1 = diff.abs().mean().item()
    return {
        "mean_l2_sum": mean_l2_sum,
        "mean_mse": mean_mse,
        "mean_l1": mean_l1,
    }


def iteration(
    model: NECST,
    inputs: torch.Tensor,
    teacher_signals: torch.Tensor,
    optimizer: dict[str, torch.optim.Optimizer] | None = None,
) -> dict[str, float]:
    """1ミニバッチの学習または評価を行う．

    Args:
        model (NECST): NECSTモデル．
        inputs (torch.Tensor): 形状 (B, C, H, W) の入力．
        teacher_signals (torch.Tensor): 形状 (B, C, H, W) の教師信号．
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

        if not isinstance(optimizer, dict):
            raise TypeError("NECSTではoptimizerはdict型である必要がある")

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
        return {"loss": metrics["mean_l2_sum"], **metrics}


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
        pbar.set_postfix(
            {k: f"{v:.4f}" for k, v in avg_now.items() if k in ("loss", "mean_l2_sum")}
        )
    return {k: totals[k] / max(n_total, 1) for k in totals}


def train(
    target_dir: str,
    ModelClass: type = NECST,
    load_dataloader_fn: Callable = load_dataloader,
    epochs: int = 500,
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

    dataset = str(hyperparams.get("dataset", "cifar10")).lower()
    defaults = DATASET_DEFAULTS[dataset]
    noise = float(hyperparams.get("noise", 0.1))
    lr = float(hyperparams.get("lr", defaults["lr"]))
    n_bits = int(hyperparams.get("n_bits", defaults["n_bits"]))
    vimco_samples = int(hyperparams.get("vimco_samples", 5))
    reg_param = float(hyperparams.get("reg_param", defaults["reg_param"]))
    bn_mode = str(hyperparams.get("bn_mode", "batch"))
    l2_mode = str(hyperparams.get("l2_mode", "all"))
    epochs = int(hyperparams.get("epochs", epochs))

    os.makedirs(target_dir, exist_ok=True)
    meta = {
        "dataset": dataset,
        "noise": noise,
        "lr": lr,
        "n_bits": n_bits,
        "vimco_samples": vimco_samples,
        "reg_param": reg_param,
        "bn_mode": bn_mode,
        "l2_mode": l2_mode,
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "channel": "bsc",
        "figure": "Figure2_WebP_ideal_channel",
    }
    with open(os.path.join(target_dir, "config.json"), "w") as f:
        json.dump(meta, f, indent=4)

    set_seed(seed)
    train_loader, valid_loader = load_dataloader_fn(
        seed=seed, batch_size=batch_size, dataset=dataset
    )

    model = load_model(
        ModelClass=ModelClass,
        seed=seed,
        dataset=dataset,
        n_bits=n_bits,
        noise=noise,
        vimco_samples=vimco_samples,
        reg_param=reg_param,
        bn_mode=bn_mode,
        l2_mode=l2_mode,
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
        "train_mean_l2_sum",
        "train_mean_mse",
        "train_mean_l1",
        "val_loss",
        "val_mean_l2_sum",
        "val_mean_mse",
        "val_mean_l1",
    )

    best_val = float("inf")
    best_path = os.path.join(target_dir, "best_model.pth")
    last_path = os.path.join(target_dir, "last_checkpoint.pth")

    train_metrics0 = epoch(model, train_loader, optimizer=None)
    val_metrics0 = epoch(model, valid_loader, optimizer=None)
    logger(
        train_metrics0["loss"],
        train_metrics0["mean_l2_sum"],
        train_metrics0["mean_mse"],
        train_metrics0["mean_l1"],
        val_metrics0["loss"],
        val_metrics0["mean_l2_sum"],
        val_metrics0["mean_mse"],
        val_metrics0["mean_l1"],
    )
    print(
        f"[epoch 0] train_l2={train_metrics0['mean_l2_sum']:.4f} "
        f"val_l2={val_metrics0['mean_l2_sum']:.4f}"
    )

    for ep in range(1, epochs + 1):
        train_metrics = epoch(model, train_loader, optimizer=optimizer)
        val_metrics = epoch(model, valid_loader, optimizer=None)
        logger(
            train_metrics["loss"],
            train_metrics["mean_l2_sum"],
            train_metrics["mean_mse"],
            train_metrics["mean_l1"],
            val_metrics["loss"],
            val_metrics["mean_l2_sum"],
            val_metrics["mean_mse"],
            val_metrics["mean_l1"],
        )
        print(
            f"[epoch {ep}/{epochs}] "
            f"train_loss={train_metrics['loss']:.4f} "
            f"train_l2={train_metrics['mean_l2_sum']:.4f} "
            f"val_l2={val_metrics['mean_l2_sum']:.4f} "
            f"val_mse={val_metrics['mean_mse']:.6f}"
        )

        if val_metrics["mean_l2_sum"] < best_val:
            best_val = val_metrics["mean_l2_sum"]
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

    if os.path.exists(best_path):
        state = torch.load(best_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
    test_loader = load_test_dataloader(
        batch_size=batch_size, dataset=dataset, seed=seed
    )
    test_metrics = epoch(model, test_loader, optimizer=None)
    with open(os.path.join(target_dir, "test_metrics.json"), "w") as f:
        json.dump(test_metrics, f, indent=4)
    print(
        f"[test] l2_sum={test_metrics['mean_l2_sum']:.4f} "
        f"mse={test_metrics['mean_mse']:.6f}"
    )


def run_already_done(target_dir: Path) -> bool:
    """正常終了済みかどうかを判定する．

    Args:
        target_dir (Path): 結果ディレクトリ．

    Returns:
        bool: 必須成果物が揃っていれば True．
    """
    return (
        (target_dir / "log.json").exists()
        and (target_dir / "best_model.pth").exists()
        and (target_dir / "test_metrics.json").exists()
    )


def _train_one(job: dict[str, Any]) -> str:
    """1条件の学習を実行する（マルチプロセス用ワーカー）．

    Args:
        job (dict[str, Any]): target_dir, seed, epochs, batch_size, hyperparams．

    Returns:
        str: 完了した target_dir のパス文字列．
    """
    target_dir = Path(job["target_dir"])
    if run_already_done(target_dir):
        return f"skip:{target_dir}"
    # 1プロセス1GPUを共有する場合のメモリ断片化対策
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    train(
        target_dir=str(target_dir),
        epochs=int(job["epochs"]),
        batch_size=int(job["batch_size"]),
        seed=int(job["seed"]),
        hyperparams=job["hyperparams"],
    )
    return f"done:{target_dir}"


def estimate_parallel_workers(peak_vram_gb: float = 2.0, safety: float = 0.4) -> int:
    """計測したVRAM使用量から並列ワーカー数を推定する．

    Args:
        peak_vram_gb (float): 1ジョブあたりのピークVRAM（GB）．
        safety (float): 空きメモリに対する安全率．

    Returns:
        int: 推奨ワーカー数（下限1，上限4）．
    """
    if not torch.cuda.is_available():
        return 1
    total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    reserved = torch.cuda.memory_reserved(0) / (1024 ** 3)
    usable = max(total - reserved, 0.0) * safety
    workers = int(usable // max(peak_vram_gb, 0.5))
    return max(1, min(workers, 4))


def measure_vram_gb(dataset: str = "cifar10") -> float:
    """1ジョブのピークVRAMを概算する．

    Args:
        dataset (str): 計測に用いるデータセット．

    Returns:
        float: ピークVRAM（GB）．
    """
    if not torch.cuda.is_available():
        return 2.0
    defaults = DATASET_DEFAULTS[dataset]
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    model = load_model(
        seed=0,
        dataset=dataset,
        n_bits=defaults["n_bits"],
        noise=0.1,
        vimco_samples=5,
        reg_param=defaults["reg_param"],
    ).to(device)
    h = 64 if dataset == "celeba" else 32
    x = torch.rand(100, 3, h, h, device=device)
    out = model(x)
    out["model"] = model
    losses = loss_func(out, x)
    losses["theta_loss"].backward(retain_graph=True)
    losses["phi_loss"].backward()
    peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
    del model, x, out, losses
    torch.cuda.empty_cache()
    return float(max(peak, 0.5))


def build_jobs(
    datasets: list[str] | None = None,
    noise_levels: list[float] | None = None,
    seeds: list[int] | None = None,
    batch_size: int = 100,
) -> list[dict[str, Any]]:
    """実験ジョブ一覧を構築する．

    Args:
        datasets (list[str] | None): 対象データセット．
        noise_levels (list[float] | None): BSCノイズ．
        seeds (list[int] | None): シード．
        batch_size (int): バッチサイズ．

    Returns:
        list[dict[str, Any]]: ジョブ辞書のリスト．
    """
    if datasets is None:
        datasets = ["cifar10", "svhn", "celeba"]
    if noise_levels is None:
        noise_levels = list(FIGURE2_NOISE_LEVELS)
    if seeds is None:
        seeds = [0]

    # Order 007: Figure 2 では ε=0.5 を学習対象に含めない
    filtered = [float(n) for n in noise_levels if abs(float(n) - 0.5) > 1e-12]
    dropped = [float(n) for n in noise_levels if abs(float(n) - 0.5) <= 1e-12]
    if dropped:
        print(f"Figure 2: excluding ε=0.5 from training jobs (dropped {dropped})")
    noise_levels = filtered

    jobs: list[dict[str, Any]] = []
    for dataset, noise, seed in itertools.product(datasets, noise_levels, seeds):
        defaults = DATASET_DEFAULTS[dataset]
        method = dataset
        hp_name = (
            f"noise{noise}_bits{defaults['n_bits']}_lr{defaults['lr']}_bs{batch_size}"
        )
        target_dir = OUTPUT_ROOT / method / hp_name / str(seed)
        jobs.append(
            {
                "target_dir": str(target_dir),
                "epochs": defaults["epochs"],
                "batch_size": batch_size,
                "seed": seed,
                "hyperparams": {
                    "dataset": dataset,
                    "noise": noise,
                    "lr": defaults["lr"],
                    "n_bits": defaults["n_bits"],
                    "vimco_samples": 5,
                    "reg_param": defaults["reg_param"],
                    "epochs": defaults["epochs"],
                },
            }
        )
    return jobs


def main(argv: list[str] | None = None) -> None:
    """ハイパーパラメータ×シードのグリッドで学習を実行する．

    Args:
        argv (list[str] | None): CLI引数．Noneなら sys.argv[1:]．
    """
    import argparse
    import multiprocessing as mp

    parser = argparse.ArgumentParser(description="NECST Figure 2 training")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["cifar10", "svhn", "celeba"],
        choices=["cifar10", "svhn", "celeba"],
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2],
        help="再現の mean±std 用に複数 seed（既定: 0 1 2）",
    )
    parser.add_argument(
        "--noises",
        nargs="+",
        type=float,
        default=list(FIGURE2_NOISE_LEVELS),
        help="BSC ε（既定: 0.0 0.1 0.2 0.3 0.4．ε=0.5 は Figure 2 対象外）",
    )
    parser.add_argument("--workers", type=int, default=0, help="0ならVRAMから自動推定")
    parser.add_argument("--sequential", action="store_true", help="並列せず逐次実行")
    args = parser.parse_args(argv)

    jobs = build_jobs(datasets=args.datasets, noise_levels=args.noises, seeds=args.seeds)
    if args.sequential or args.workers == 1:
        print(f"Launching {len(jobs)} jobs sequentially")
        for job in jobs:
            print(_train_one(job), flush=True)
        return

    peak = measure_vram_gb(args.datasets[0])
    n_workers = (
        args.workers
        if args.workers > 0
        else estimate_parallel_workers(peak_vram_gb=peak * 1.2, safety=0.35)
    )
    print(f"Measured peak VRAM ≈ {peak:.2f} GB → workers={n_workers}")
    print(f"Launching {len(jobs)} jobs with {n_workers} workers")

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers) as pool:
        for result in pool.imap_unordered(_train_one, jobs):
            print(result, flush=True)


if __name__ == "__main__":
    main()
