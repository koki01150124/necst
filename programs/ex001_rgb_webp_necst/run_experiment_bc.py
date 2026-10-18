"""Experiment B+C: 凍結正規化とカーネル L2 を同時に使い，新規初期化で学習する．"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".ai" / "ai-dev-kit" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from machine_learning_utils import set_seed  # noqa: E402
from data import load_splits  # noqa: E402
from model import load_model  # noqa: E402
from train import OUTPUT_ROOT, train  # noqa: E402
from webp_baseline import l2_sum_uint8, tensor_to_uint8_hwc, webp_encode_payload_bits  # noqa: E402

TARGET = OUTPUT_ROOT / "compare_eps0_seed0" / "bn_frozen_l2_kernel_half"
BASELINE_DIR = OUTPUT_ROOT / "cifar10" / "noise0.0_bits500_lr0.001_bs100" / "0"
BN_DIR = OUTPUT_ROOT / "compare_eps0_seed0" / "bn_frozen"
C_DIR = OUTPUT_ROOT / "compare_eps0_seed0" / "l2_kernel_half"
INDICES = [1543, 9254, 2666, 9957, 4132]
RUNS = (
    ("Baseline", BASELINE_DIR, "batch", "all"),
    ("Experiment B", BN_DIR, "frozen", "all"),
    ("Experiment C", C_DIR, "batch", "kernel_half"),
    ("Experiment B+C", TARGET, "frozen", "kernel_half"),
)


def _to_uint8(img: torch.Tensor) -> np.ndarray:
    """[0,1] CHW を uint8 HWC にする．

    Args:
        img (torch.Tensor): 形状 (3, 32, 32)．

    Returns:
        np.ndarray: 形状 (32, 32, 3)．
    """
    arr = img.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return (arr * 255.0 + 0.5).astype(np.uint8)


def jump_stats(val: np.ndarray) -> dict:
    """前 epoch から検証 L2 が 10 を超えて増えた回数を返す．

    Args:
        val (np.ndarray): 形状 (T,)．添字 0 は epoch 0．

    Returns:
        dict: 回数，最大増加，最良 epoch．
    """
    delta = np.diff(val)
    hits = np.where(delta > 10.0)[0] + 1
    best_epoch = int(np.argmin(val[1:])) + 1
    return {
        "best_epoch": best_epoch,
        "best_val_l2": float(val[best_epoch]),
        "final_val_l2": float(val[-1]),
        "n_jumps_gt_10": int(hits.size),
        "max_jump": float(delta.max()) if delta.size else 0.0,
        "max_jump_epoch": int(np.argmax(delta) + 1) if delta.size else None,
    }


@torch.no_grad()
def evaluate_l2(weight: Path, bn_mode: str, l2_mode: str, test_x: torch.Tensor) -> np.ndarray:
    """重み読み込み後に seed 0 を再設定し，画像ごとの二乗和を返す．

    Args:
        weight (Path): state_dict のパス．
        bn_mode (str): 'batch' または 'frozen'．
        l2_mode (str): 'all' または 'kernel_half'．
        test_x (torch.Tensor): 形状 (N, 3, 32, 32)．

    Returns:
        np.ndarray: 形状 (N,) の二乗和．
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(
        weight_path=str(weight),
        seed=0,
        dataset="cifar10",
        n_bits=500,
        noise=0.0,
        vimco_samples=5,
        reg_param=0.001,
        bn_mode=bn_mode,
        l2_mode=l2_mode,
    ).to(device)
    model.eval()
    set_seed(0)
    out = np.empty(test_x.size(0), dtype=np.float64)
    for start in tqdm(range(0, test_x.size(0), 100), leave=False, desc=f"{bn_mode}-{l2_mode}"):
        batch = test_x[start : start + 100].to(device)
        recon = model(batch, n_samples=1, deterministic=False)["recon"][0]
        out[start : start + batch.size(0)] = ((recon - batch) ** 2).sum(dim=(1, 2, 3)).cpu().numpy()
    return out


def webp_q1_l2(test_x: torch.Tensor) -> np.ndarray:
    """各画像の WebP 品質 1 の二乗和を返す．

    Args:
        test_x (torch.Tensor): 形状 (N, 3, 32, 32)．

    Returns:
        np.ndarray: 形状 (N,)．
    """
    vals = np.empty(test_x.size(0), dtype=np.float64)
    for i in tqdm(range(test_x.size(0)), leave=False, desc="webp-q1"):
        img = tensor_to_uint8_hwc(test_x[i])
        _, dec = webp_encode_payload_bits(img, 1)
        vals[i] = l2_sum_uint8(img, dec)
    return vals


def fraction_above_webp(necst: np.ndarray, webp: np.ndarray) -> dict:
    """NECST が WebP 品質 1 を上回る割合を返す．

    Args:
        necst (np.ndarray): 形状 (N,)．
        webp (np.ndarray): 形状 (N,)．

    Returns:
        dict: 枚数，割合，平均．
    """
    above = int(np.sum(necst > webp))
    return {
        "n_images": int(necst.size),
        "n_above_webp_q1": above,
        "fraction_above_webp_q1": float(above / necst.size),
        "mean_necst_l2": float(necst.mean()),
        "mean_webp_q1_l2": float(webp.mean()),
        "min_gap_necst_minus_webp": float(np.min(necst - webp)),
    }


def save_own_curves(log: dict) -> dict:
    """B+C の学習曲線を保存する．

    Args:
        log (dict): log.json．

    Returns:
        dict: 最良 epoch と最終値．
    """
    train_l2 = np.asarray(log["train_mean_l2_sum"], dtype=np.float64)
    val_l2 = np.asarray(log["val_mean_l2_sum"], dtype=np.float64)
    train_loss = np.asarray(log["train_loss"], dtype=np.float64)
    epochs = np.arange(len(val_l2))
    stats = jump_stats(val_l2)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].plot(epochs, train_loss, color="C0")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Train VIMCO objective")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(epochs, train_l2, label="Train L2")
    axes[1].plot(epochs, val_l2, label="Validation L2")
    axes[1].axvline(stats["best_epoch"], color="C3", linestyle="--", label=f"Best epoch {stats['best_epoch']}")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Reconstruction error (L2)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(TARGET / "learning_curves.png", dpi=150)
    fig.savefig(TARGET / "learning_curves.pdf")
    plt.close(fig)
    stats["final_train_l2"] = float(train_l2[-1])
    stats["final_train_loss"] = float(train_loss[-1])
    stats["val_change_last_50"] = float(val_l2[-1] - val_l2[-51])
    return stats


def save_comparison(logs: dict[str, dict]) -> None:
    """4 条件の訓練損失と検証 L2 を 1 枚に保存する．

    Args:
        logs (dict[str, dict]): 条件名から log.json の内容．
    """
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for name, log in logs.items():
        train_loss = np.asarray(log["train_loss"], dtype=np.float64)
        val_l2 = np.asarray(log["val_mean_l2_sum"], dtype=np.float64)
        epochs = np.arange(val_l2.size)
        axes[0].plot(epochs, train_loss, label=name, linewidth=1.0)
        axes[1].plot(epochs, val_l2, label=name, linewidth=1.0)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Train VIMCO objective")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation L2")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(TARGET / "comparison_curves.png", dpi=150)
    fig.savefig(TARGET / "comparison_curves.pdf")
    plt.close(fig)


@torch.no_grad()
def capture(weight: Path, bn_mode: str, l2_mode: str, images: torch.Tensor) -> tuple[torch.Tensor, np.ndarray]:
    """指定画像を seed 0 で再構成する．

    Args:
        weight (Path): state_dict．
        bn_mode (str): 正規化モード．
        l2_mode (str): 正則化モード．
        images (torch.Tensor): 形状 (N, 3, 32, 32)．

    Returns:
        tuple[torch.Tensor, np.ndarray]: 再構成と画像ごとの二乗和．
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(
        weight_path=str(weight),
        seed=0,
        dataset="cifar10",
        n_bits=500,
        noise=0.0,
        vimco_samples=5,
        reg_param=0.001,
        bn_mode=bn_mode,
        l2_mode=l2_mode,
    ).to(device)
    model.eval()
    set_seed(0)
    batch = images.to(device)
    recon = model(batch, n_samples=1, deterministic=False)["recon"][0].cpu()
    l2 = ((recon - images) ** 2).sum(dim=(1, 2, 3)).numpy()
    return recon, l2


def save_grid(originals: torch.Tensor, panels: list[tuple[str, torch.Tensor, np.ndarray]]) -> None:
    """原画像と 4 モデルの再構成を保存する．

    Args:
        originals (torch.Tensor): 形状 (N, 3, 32, 32)．
        panels (list[tuple[str, torch.Tensor, np.ndarray]]): 名前，再構成，二乗和．
    """
    n_cols = 1 + len(panels)
    fig, axes = plt.subplots(len(INDICES), n_cols, figsize=(12, 10))
    for row, index in enumerate(INDICES):
        ax = axes[row, 0]
        ax.imshow(_to_uint8(originals[row]))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("L2=0.00", fontsize=8)
        ax.set_ylabel(f"test[{index}]", fontsize=8)
        if row == 0:
            ax.set_title("Original", fontsize=10)
        for col, (title, recon, l2) in enumerate(panels, start=1):
            ax = axes[row, col]
            ax.imshow(_to_uint8(recon[row]))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(f"L2={float(l2[row]):.2f}", fontsize=8)
            if row == 0:
                ax.set_title(title, fontsize=10)
    fig.suptitle("CIFAR-10 seed 0, ε=0.0, one BSC sample", fontsize=11)
    fig.tight_layout()
    fig.savefig(TARGET / "recon_comparison.png", dpi=150)
    plt.close(fig)


def main() -> None:
    """新規初期化で 500 epoch 学習し，4 条件を同じ乱数で比較する．"""
    if (TARGET / "best_model.pth").exists():
        raise FileExistsError(f"既存の結果を上書きしません: {TARGET}")
    train(
        target_dir=str(TARGET),
        epochs=500,
        batch_size=100,
        seed=0,
        hyperparams={
            "dataset": "cifar10",
            "noise": 0.0,
            "lr": 0.001,
            "n_bits": 500,
            "vimco_samples": 5,
            "reg_param": 0.001,
            "epochs": 500,
            "bn_mode": "frozen",
            "l2_mode": "kernel_half",
        },
    )
    logs = {name: json.loads((path / "log.json").read_text()) for name, path, _, _ in RUNS}
    summary = save_own_curves(logs["Experiment B+C"])
    save_comparison(logs)
    summary["runs"] = {
        name: jump_stats(np.asarray(log["val_mean_l2_sum"], dtype=np.float64))
        for name, log in logs.items()
    }
    _, _, test_x = load_splits("cifar10", seed=0)
    per_image = {}
    for name, path, bn_mode, l2_mode in RUNS:
        per_image[name] = evaluate_l2(path / "best_model.pth", bn_mode, l2_mode, test_x)
    webp = webp_q1_l2(test_x)
    summary["n_images"] = int(test_x.size(0))
    summary["test_mean_l2"] = {name: float(values.mean()) for name, values in per_image.items()}
    summary["webp_q1"] = {
        name: fraction_above_webp(values, webp) for name, values in per_image.items()
    }
    images = test_x[INDICES]
    panels = []
    image_l2: dict[str, dict[str, float]] = {str(idx): {} for idx in INDICES}
    for name, path, bn_mode, l2_mode in RUNS:
        recon, l2 = capture(path / "best_model.pth", bn_mode, l2_mode, images)
        panels.append((name, recon, l2))
        for idx, value in zip(INDICES, l2):
            image_l2[str(idx)][name] = float(value)
    save_grid(images, panels)
    summary["image_l2"] = image_l2
    (TARGET / "test_l2_seeded.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
