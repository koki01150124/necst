"""既存チェックポイントの再構成誤差を，テスト全件で再評価する．

学習済み重み，test_metrics.json，webp_bits.json は変更しない．
"""

from __future__ import annotations

import csv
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
from train import DATASET_DEFAULTS, OUTPUT_ROOT  # noqa: E402

NOISES = [0.0, 0.1, 0.2, 0.3, 0.4]
SEEDS = [0, 1, 2]
N_BITS = 500
BATCH_SIZE = 100
DIAG_DIR = OUTPUT_ROOT / "diagnostics" / "reconstruction"


def run_dir(noise: float, seed: int) -> Path:
    """学習結果ディレクトリを返す．

    Args:
        noise (float): ビット反転確率 ε．
        seed (int): 学習シード．

    Returns:
        Path: best_model.pth を含むディレクトリ．
    """
    hp = DATASET_DEFAULTS["cifar10"]
    return (
        OUTPUT_ROOT
        / "cifar10"
        / f"noise{noise}_bits{hp['n_bits']}_lr{hp['lr']}_bs{BATCH_SIZE}"
        / str(seed)
    )


@torch.no_grad()
def evaluate_test_l2(
    noise: float,
    seed: int,
    test_x: torch.Tensor,
    capture_indices: set[int] | None = None,
) -> dict:
    """テスト全件の画像あたり二乗和を，固定シードで計算する．

    Args:
        noise (float): 学習時と同じビット反転確率 ε．
        seed (int): 評価乱数のシード．重み読み込み後に再設定する．
        test_x (torch.Tensor): 形状 (N, 3, 32, 32) のテスト画像．
        capture_indices (set[int] | None): 再構成を残す画像添字．

    Returns:
        dict: mean_l2_sum，画像ごとの L2，指定画像の再構成．
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight = run_dir(noise, seed) / "best_model.pth"
    model = load_model(
        weight_path=str(weight),
        seed=seed,
        dataset="cifar10",
        n_bits=N_BITS,
        noise=noise,
        vimco_samples=5,
        reg_param=DATASET_DEFAULTS["cifar10"]["reg_param"],
    ).to(device)
    model.eval()
    # load_model 内の初期化で乱数が進むため，評価直前に固定する．
    set_seed(seed)

    per_image = np.empty(test_x.size(0), dtype=np.float64)
    captured: dict[int, torch.Tensor] = {}
    for start in tqdm(
        range(0, test_x.size(0), BATCH_SIZE),
        leave=False,
        desc=f"eval ε={noise} seed={seed}",
    ):
        batch = test_x[start : start + BATCH_SIZE].to(device)
        recon = model(batch, n_samples=1, deterministic=False)["recon"][0]
        per = ((recon - batch) ** 2).sum(dim=(1, 2, 3))
        per_image[start : start + batch.size(0)] = per.detach().cpu().numpy()
        if capture_indices is not None:
            for local, index in enumerate(range(start, start + batch.size(0))):
                if index in capture_indices:
                    captured[index] = recon[local].detach().cpu()
    return {
        "per_image": per_image,
        "mean_l2_sum": float(per_image.mean()),
        "image_l2_std_ddof1": float(np.std(per_image, ddof=1)),
        "captured": captured,
        "n_images": int(test_x.size(0)),
        "eval_seed": int(seed),
    }


def convergence_rows() -> list[dict]:
    """log.json から最良エポックと最終エポックの検証誤差を読む．

    Returns:
        list[dict]: ε，seed，best_epoch，best_val_l2，final_val_l2．
    """
    rows = []
    for noise in NOISES:
        for seed in SEEDS:
            log = json.loads((run_dir(noise, seed) / "log.json").read_text())
            val = np.asarray(log["val_mean_l2_sum"], dtype=np.float64)
            train = np.asarray(log["train_mean_l2_sum"], dtype=np.float64)
            # index 0 は学習前．ベストはエポック 1..500 の検証誤差最小．
            best_offset = int(np.argmin(val[1:]))
            best_epoch = best_offset + 1
            rows.append(
                {
                    "noise": noise,
                    "seed": seed,
                    "n_logged_epochs": int(len(val) - 1),
                    "best_epoch": best_epoch,
                    "best_val_l2": float(val[best_epoch]),
                    "final_val_l2": float(val[-1]),
                    "final_train_l2": float(train[-1]),
                    "val_l2_epoch_450": float(val[450]),
                    "val_change_last_50": float(val[-1] - val[450]),
                }
            )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    """辞書のリストを CSV で保存する．

    Args:
        path (Path): 出力パス．
        rows (list[dict]): 同一キーを持つ行．
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_mean_std(summary: list[dict], out_stem: Path) -> None:
    """ε に対する seed 平均と seed 間 SD を描く．

    Args:
        summary (list[dict]): noise，mean_l2_sum，seed_l2_std_ddof1．
        out_stem (Path): 拡張子を除いた出力パス．
    """
    x = np.asarray([r["noise"] for r in summary], dtype=np.float64)
    y = np.asarray([r["mean_l2_sum"] for r in summary], dtype=np.float64)
    sd = np.asarray([r["seed_l2_std_ddof1"] for r in summary], dtype=np.float64)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.fill_between(x, y - sd, y + sd, color="C0", alpha=0.22, linewidth=0, label="Seed SD")
    ax.plot(x, y, color="C0", linestyle="-", marker="o", label="Mean of 3 seeds")
    ax.set_xlabel("Bit-flip probability (ε)")
    ax.set_ylabel("Reconstruction error (L2)")
    ax.set_title("CIFAR-10 test (N=10000)")
    ax.set_xlim(-0.02, 0.42)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=150)
    fig.savefig(out_stem.with_suffix(".pdf"))
    plt.close(fig)


def to_uint8_hwc(img: torch.Tensor) -> np.ndarray:
    """[0,1] CHW を表示用 uint8 HWC にする．

    Args:
        img (torch.Tensor): 形状 (3, 32, 32)．

    Returns:
        np.ndarray: 形状 (32, 32, 3) の uint8．
    """
    arr = img.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return (arr * 255.0 + 0.5).astype(np.uint8)


def plot_recon_grid(
    test_x: torch.Tensor,
    indices: list[int],
    captured: dict[float, dict[int, torch.Tensor]],
    per_image: dict[float, np.ndarray],
    out_path: Path,
) -> None:
    """原画像と ε ごとの再構成を格子状に保存する．

    Args:
        test_x (torch.Tensor): テスト画像 (N, 3, 32, 32)．
        indices (list[int]): 表示する添字．
        captured (dict[float, dict[int, torch.Tensor]]): ε から添字への再構成．
        per_image (dict[float, np.ndarray]): ε ごとの画像別 L2．
        out_path (Path): PNG の保存先．
    """
    cols = ["Original", * [f"ε={n:.1f}" for n in NOISES]]
    fig, axes = plt.subplots(len(indices), len(cols), figsize=(12, 10))
    for row, index in enumerate(indices):
        panels = [test_x[index], *[captured[n][index] for n in NOISES]]
        titles_l2 = [0.0, *[float(per_image[n][index]) for n in NOISES]]
        for col, (img, l2) in enumerate(zip(panels, titles_l2)):
            ax = axes[row, col]
            ax.imshow(to_uint8_hwc(img))
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(cols[col], fontsize=10)
            ax.set_xlabel(f"L2={l2:.2f}", fontsize=8)
        axes[row, 0].set_ylabel(f"test[{index}]", fontsize=9)
    fig.suptitle("CIFAR-10 reconstructions, seed 0, one BSC sample", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """15モデルをテスト全件で評価し，CSV と図を書く．"""
    _, _, test_x = load_splits("cifar10", seed=0)
    per_run: list[dict] = []
    seed0_l2: dict[float, np.ndarray] = {}
    for noise in NOISES:
        for seed in SEEDS:
            result = evaluate_test_l2(noise, seed, test_x)
            per_run.append(
                {
                    "noise": noise,
                    "seed": seed,
                    "n_images": result["n_images"],
                    "eval_seed": result["eval_seed"],
                    "mean_l2_sum": result["mean_l2_sum"],
                    "image_l2_std_ddof1": result["image_l2_std_ddof1"],
                    "checkpoint": str(run_dir(noise, seed) / "best_model.pth"),
                }
            )
            if seed == 0:
                seed0_l2[noise] = result["per_image"]
            print(
                f"ε={noise} seed={seed} N={result['n_images']} "
                f"mean_l2={result['mean_l2_sum']:.6f} "
                f"image_sd={result['image_l2_std_ddof1']:.6f}"
            )

    summary = []
    for noise in NOISES:
        vals = np.asarray(
            [r["mean_l2_sum"] for r in per_run if r["noise"] == noise],
            dtype=np.float64,
        )
        summary.append(
            {
                "noise": noise,
                "n_seeds": int(vals.size),
                "n_images": 10000,
                "mean_l2_sum": float(vals.mean()),
                "seed_l2_std_ddof1": float(np.std(vals, ddof=1)),
            }
        )

    # ε=0，seed 0 の画像別 L2 の 10,30,50,70,90 パーセンタイル．
    base = seed0_l2[0.0]
    indices = []
    for pct in (10, 30, 50, 70, 90):
        target = np.percentile(base, pct)
        indices.append(int(np.argmin(np.abs(base - target))))
    capture = set(indices)
    captured: dict[float, dict[int, torch.Tensor]] = {}
    for noise in NOISES:
        again = evaluate_test_l2(noise, seed=0, test_x=test_x, capture_indices=capture)
        captured[noise] = again["captured"]
        # 同じシードと走査順なので，画像別 L2 は最初の測定と一致する．
        max_abs = float(np.max(np.abs(again["per_image"] - seed0_l2[noise])))
        print(f"replay ε={noise} max_abs_l2_diff={max_abs:.3e}")

    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(DIAG_DIR / "cifar10_test_l2_by_seed.csv", per_run)
    write_csv(DIAG_DIR / "cifar10_test_l2_mean_std.csv", summary)
    write_csv(DIAG_DIR / "cifar10_convergence.csv", convergence_rows())
    plot_mean_std(summary, DIAG_DIR / "cifar10_test_l2_mean_std")
    plot_recon_grid(
        test_x,
        indices,
        captured,
        seed0_l2,
        DIAG_DIR / "cifar10_recon_grid_seed0.png",
    )
    meta = {
        "indices": indices,
        "percentiles": [10, 30, 50, 70, 90],
        "selection": "ε=0 seed=0 の画像別 L2 が各パーセンタイルに最も近いテスト添字",
        "displayed_l2": {
            str(idx): {str(n): float(seed0_l2[n][idx]) for n in NOISES} for idx in indices
        },
    }
    (DIAG_DIR / "cifar10_recon_indices.json").write_text(json.dumps(meta, indent=2))
    for row in summary:
        print(
            f"summary ε={row['noise']} mean={row['mean_l2_sum']:.6f} "
            f"seed_sd={row['seed_l2_std_ddof1']:.6f}"
        )
    print("indices", indices)


if __name__ == "__main__":
    main()
