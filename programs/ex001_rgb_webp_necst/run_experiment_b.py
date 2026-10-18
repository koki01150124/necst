"""Experiment B: 凍結 Batch Normalization で CIFAR-10，ε=0，seed=0 を学習する．"""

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

TARGET = OUTPUT_ROOT / "compare_eps0_seed0" / "bn_frozen"
BASELINE = OUTPUT_ROOT / "cifar10" / "noise0.0_bits500_lr0.001_bs100" / "0"
INDICES = [1543, 9254, 2666, 9957, 4132]
BASELINE_TEST_L2 = 39.0142232758522


def _to_uint8(img: torch.Tensor) -> np.ndarray:
    """[0,1] CHW を uint8 HWC にする．

    Args:
        img (torch.Tensor): 形状 (3, 32, 32)．

    Returns:
        np.ndarray: 形状 (32, 32, 3)．
    """
    arr = img.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return (arr * 255.0 + 0.5).astype(np.uint8)


@torch.no_grad()
def evaluate_l2(weight: Path, bn_mode: str, test_x: torch.Tensor) -> np.ndarray:
    """重み読み込み後に seed 0 を再設定し，画像ごとの二乗和を返す．

    Args:
        weight (Path): state_dict のパス．
        bn_mode (str): 'batch' または 'frozen'．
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
    ).to(device)
    model.eval()
    set_seed(0)
    out = np.empty(test_x.size(0), dtype=np.float64)
    for start in tqdm(range(0, test_x.size(0), 100), leave=False, desc=bn_mode):
        batch = test_x[start : start + 100].to(device)
        recon = model(batch, n_samples=1, deterministic=False)["recon"][0]
        out[start : start + batch.size(0)] = ((recon - batch) ** 2).sum(dim=(1, 2, 3)).cpu().numpy()
    return out


@torch.no_grad()
def capture(weight: Path, bn_mode: str, images: torch.Tensor) -> tuple[torch.Tensor, np.ndarray]:
    """指定画像だけを seed 0 で再構成する．

    Args:
        weight (Path): state_dict．
        bn_mode (str): 'batch' または 'frozen'．
        images (torch.Tensor): 形状 (N, 3, 32, 32)．

    Returns:
        tuple[torch.Tensor, np.ndarray]: 再構成 (N, 3, 32, 32) と画像ごとの二乗和．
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
    ).to(device)
    model.eval()
    set_seed(0)
    batch = images.to(device)
    recon = model(batch, n_samples=1, deterministic=False)["recon"][0].cpu()
    l2 = ((recon - images) ** 2).sum(dim=(1, 2, 3)).numpy()
    return recon, l2


def save_curves(log: dict) -> dict:
    """学習・検証の再構成誤差を描き，最良 epoch を返す．

    Args:
        log (dict): log.json の内容．

    Returns:
        dict: best_epoch と最終値．
    """
    train_l2 = np.asarray(log["train_mean_l2_sum"], dtype=np.float64)
    val_l2 = np.asarray(log["val_mean_l2_sum"], dtype=np.float64)
    train_loss = np.asarray(log["train_loss"], dtype=np.float64)
    epochs = np.arange(len(val_l2))
    best_epoch = int(np.argmin(val_l2[1:])) + 1
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].plot(epochs, train_loss, color="C0")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Train VIMCO objective")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(epochs, train_l2, label="Train L2")
    axes[1].plot(epochs, val_l2, label="Validation L2")
    axes[1].axvline(best_epoch, color="C3", linestyle="--", label=f"Best epoch {best_epoch}")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Reconstruction error (L2)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(TARGET / "learning_curves.png", dpi=150)
    fig.savefig(TARGET / "learning_curves.pdf")
    plt.close(fig)
    return {
        "best_epoch": best_epoch,
        "best_val_l2": float(val_l2[best_epoch]),
        "final_train_l2": float(train_l2[-1]),
        "final_val_l2": float(val_l2[-1]),
        "final_train_loss": float(train_loss[-1]),
        "val_change_last_50": float(val_l2[-1] - val_l2[-51]),
    }


def save_grid(test_x: torch.Tensor, base_recon: torch.Tensor, exp_recon: torch.Tensor, base_l2: np.ndarray, exp_l2: np.ndarray) -> None:
    """原画像，Baseline，Experiment B を並べて保存する．

    Args:
        test_x (torch.Tensor): 原画像 (N, 3, 32, 32)．
        base_recon (torch.Tensor): Baseline 再構成．
        exp_recon (torch.Tensor): Experiment B 再構成．
        base_l2 (np.ndarray): Baseline の画像ごと二乗和．
        exp_l2 (np.ndarray): Experiment B の画像ごと二乗和．
    """
    fig, axes = plt.subplots(len(INDICES), 3, figsize=(6, 10))
    titles = ["Original", "Baseline", "Experiment B"]
    for row, index in enumerate(INDICES):
        panels = [test_x[row], base_recon[row], exp_recon[row]]
        labels = [0.0, float(base_l2[row]), float(exp_l2[row])]
        for col in range(3):
            ax = axes[row, col]
            ax.imshow(_to_uint8(panels[col]))
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(titles[col], fontsize=10)
            ax.set_xlabel(f"L2={labels[col]:.2f}", fontsize=8)
        axes[row, 0].set_ylabel(f"test[{index}]", fontsize=8)
    fig.suptitle("CIFAR-10 seed 0, ε=0.0, one BSC sample", fontsize=11)
    fig.tight_layout()
    fig.savefig(TARGET / "recon_comparison.png", dpi=150)
    plt.close(fig)


def main() -> None:
    """学習，シード固定のテスト評価，図の保存を行う．"""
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
        },
    )
    log = json.loads((TARGET / "log.json").read_text())
    summary = save_curves(log)
    _, _, test_x = load_splits("cifar10", seed=0)
    per_image = evaluate_l2(TARGET / "best_model.pth", "frozen", test_x)
    summary["n_images"] = int(test_x.size(0))
    summary["test_mean_l2"] = float(per_image.mean())
    summary["baseline_test_mean_l2"] = BASELINE_TEST_L2
    summary["delta_vs_baseline"] = float(per_image.mean() - BASELINE_TEST_L2)
    images = test_x[INDICES]
    base_recon, base_l2 = capture(BASELINE / "best_model.pth", "batch", images)
    exp_recon, exp_l2 = capture(TARGET / "best_model.pth", "frozen", images)
    save_grid(images, base_recon, exp_recon, base_l2, exp_l2)
    summary["image_l2"] = {
        str(idx): {"baseline": float(b), "experiment_b": float(e)}
        for idx, b, e in zip(INDICES, base_l2, exp_l2)
    }
    (TARGET / "test_l2_seeded.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
