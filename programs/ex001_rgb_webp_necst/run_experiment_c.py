"""Experiment C: エンコーダカーネルだけの L2 で CIFAR-10，ε=0，seed=0 を学習する．"""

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

TARGET = OUTPUT_ROOT / "compare_eps0_seed0" / "l2_kernel_half"
BASELINE_DIR = OUTPUT_ROOT / "cifar10" / "noise0.0_bits500_lr0.001_bs100" / "0"
BN_DIR = OUTPUT_ROOT / "compare_eps0_seed0" / "bn_frozen"
INDICES = [1543, 9254, 2666, 9957, 4132]
PUBLISHED = {"baseline": 39.0142232758522, "experiment_b": 35.822516380405425}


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
    for start in tqdm(range(0, test_x.size(0), 100), leave=False, desc=l2_mode):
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


def save_curves(log: dict) -> dict:
    """学習曲線を保存し，検証誤差最小の epoch を返す．

    Args:
        log (dict): log.json．

    Returns:
        dict: 最良 epoch と最終値．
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


def save_grid(
    originals: torch.Tensor,
    panels: list[tuple[str, torch.Tensor, np.ndarray]],
) -> None:
    """原画像と 3 モデルの再構成を保存する．

    Args:
        originals (torch.Tensor): 形状 (N, 3, 32, 32)．
        panels (list[tuple[str, torch.Tensor, np.ndarray]]): 名前，再構成，二乗和．
    """
    n_cols = 1 + len(panels)
    fig, axes = plt.subplots(len(INDICES), n_cols, figsize=(10, 10))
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


def fraction_above_webp(necst: np.ndarray, webp: np.ndarray) -> dict:
    """NECST が WebP 品質 1 を上回る割合を返す．

    Args:
        necst (np.ndarray): 形状 (N,)．
        webp (np.ndarray): 形状 (N,)．

    Returns:
        dict: 枚数と割合．
    """
    above = int(np.sum(necst > webp))
    return {
        "n_images": int(necst.size),
        "n_above_webp_q1": above,
        "fraction_above_webp_q1": float(above / necst.size),
        "mean_necst_l2": float(necst.mean()),
        "mean_webp_q1_l2": float(webp.mean()),
    }


def main() -> None:
    """学習後に Baseline，B，C と WebP 品質 1 を同じ画像で比較する．"""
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
            "bn_mode": "batch",
            "l2_mode": "kernel_half",
        },
    )
    log = json.loads((TARGET / "log.json").read_text())
    summary = save_curves(log)
    _, _, test_x = load_splits("cifar10", seed=0)
    l2_c = evaluate_l2(TARGET / "best_model.pth", "batch", "kernel_half", test_x)
    l2_b = evaluate_l2(BN_DIR / "best_model.pth", "frozen", "all", test_x)
    l2_a = evaluate_l2(BASELINE_DIR / "best_model.pth", "batch", "all", test_x)
    webp = webp_q1_l2(test_x)
    summary.update(
        {
            "n_images": int(test_x.size(0)),
            "baseline_test_mean_l2": float(l2_a.mean()),
            "experiment_b_test_mean_l2": float(l2_b.mean()),
            "experiment_c_test_mean_l2": float(l2_c.mean()),
            "published_baseline": PUBLISHED["baseline"],
            "published_experiment_b": PUBLISHED["experiment_b"],
            "webp_q1": {
                "baseline": fraction_above_webp(l2_a, webp),
                "experiment_b": fraction_above_webp(l2_b, webp),
                "experiment_c": fraction_above_webp(l2_c, webp),
            },
        }
    )
    images = test_x[INDICES]
    base_recon, base_l2 = capture(BASELINE_DIR / "best_model.pth", "batch", "all", images)
    b_recon, b_l2 = capture(BN_DIR / "best_model.pth", "frozen", "all", images)
    c_recon, c_l2 = capture(TARGET / "best_model.pth", "batch", "kernel_half", images)
    save_grid(
        images,
        [("Baseline", base_recon, base_l2), ("Experiment B", b_recon, b_l2), ("Experiment C", c_recon, c_l2)],
    )
    summary["image_l2"] = {
        str(idx): {"baseline": float(a), "experiment_b": float(b), "experiment_c": float(c)}
        for idx, a, b, c in zip(INDICES, base_l2, b_l2, c_l2)
    }
    (TARGET / "test_l2_seeded.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
