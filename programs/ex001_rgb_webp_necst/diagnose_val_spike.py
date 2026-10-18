"""Experiment C の検証誤差の変動を，既存チェックポイントを変えずに調べる．"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".ai" / "ai-dev-kit" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from machine_learning_utils import set_seed  # noqa: E402
from data import load_splits  # noqa: E402
from model import NECST  # noqa: E402

OUT = ROOT / "outputs" / "ex001_rgb_webp_necst" / "diagnostics" / "val_spike"
C_DIR = ROOT / "outputs" / "ex001_rgb_webp_necst" / "compare_eps0_seed0" / "l2_kernel_half"
B_DIR = ROOT / "outputs" / "ex001_rgb_webp_necst" / "compare_eps0_seed0" / "bn_frozen"
BASE_DIR = ROOT / "outputs" / "ex001_rgb_webp_necst" / "cifar10" / "noise0.0_bits500_lr0.001_bs100" / "0"
N_REPEATS = 10


def _stat(values: np.ndarray) -> dict:
    """一次元系列の要約を返す．

    Args:
        values (np.ndarray): 形状 (T,)．

    Returns:
        dict: 平均，標準偏差，最小，最大．
    """
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "std_ddof1": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "min": float(values.min()),
        "max": float(values.max()),
    }


def summarize_curve(name: str, val: np.ndarray, split_epoch: int) -> dict:
    """検証曲線を指定 epoch の前後に分けて要約する．

    Args:
        name (str): 系列名．
        val (np.ndarray): 形状 (T,)．添字 0 は epoch 0．
        split_epoch (int): この epoch までを前半とする．

    Returns:
        dict: 前後の要約と急増の位置．
    """
    after = val[split_epoch + 1 :]
    jump = np.diff(val)
    jump_at = np.where(jump > 10.0)[0] + 1
    return {
        "name": name,
        "n_epochs_logged": int(val.size - 1),
        "best_epoch": int(np.argmin(val[1:])) + 1,
        "best_val": float(np.min(val[1:])),
        "final_val": float(val[-1]),
        "before_inclusive": _stat(val[1 : split_epoch + 1]),
        "after": _stat(after) if after.size else None,
        "n_after_gt_50": int(np.sum(after > 50)),
        "n_after_gt_60": int(np.sum(after > 60)),
        "n_after_gt_80": int(np.sum(after > 80)),
        "first_epoch_jump_gt_10": int(jump_at[0]) if jump_at.size else None,
        "n_jumps_gt_10": int(jump_at.size),
        "max_jump": float(jump.max()) if jump.size else 0.0,
        "max_jump_epoch": int(np.argmax(jump) + 1) if jump.size else None,
    }


def load_weights(path: Path) -> tuple[dict, int | None]:
    """チェックポイントを読み，state_dict と epoch を返す．

    Args:
        path (Path): `best_model.pth` または `last_checkpoint.pth`．

    Returns:
        tuple[dict, int | None]: 重みと，記録があれば epoch．
    """
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and "model" in obj:
        epoch = obj.get("epoch")
        return obj["model"], None if epoch is None else int(epoch)
    return obj, None


def build_model(state: dict, bn_mode: str, l2_mode: str) -> NECST:
    """重みを読み込んだモデルを返す．ファイルへは書き戻さない．

    Args:
        state (dict): state_dict．
        bn_mode (str): 'batch' または 'frozen'．
        l2_mode (str): 'all' または 'kernel_half'．

    Returns:
        NECST: 評価用モデル．
    """
    model = NECST(
        dataset="cifar10",
        n_bits=500,
        noise=0.0,
        vimco_samples=5,
        reg_param=0.001,
        bn_mode=bn_mode,
        l2_mode=l2_mode,
    )
    model.load_state_dict(state)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device)


def bn_summary(model: NECST) -> list[dict]:
    """BatchNorm の移動統計と affine の範囲を返す．

    Args:
        model (NECST): 読み込み済みモデル．

    Returns:
        list[dict]: 層ごとの最小，最大，非有限値の有無．
    """
    rows = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.BatchNorm2d):
            continue
        mean = module.running_mean.detach().float().cpu()
        var = module.running_var.detach().float().cpu()
        gamma = module.weight.detach().float().cpu()
        beta = module.bias.detach().float().cpu()
        rows.append(
            {
                "name": name,
                "num_batches_tracked": int(module.num_batches_tracked.item()),
                "running_mean_min": float(mean.min()),
                "running_mean_max": float(mean.max()),
                "running_mean_abs_max": float(mean.abs().max()),
                "running_var_min": float(var.min()),
                "running_var_max": float(var.max()),
                "running_var_mean": float(var.mean()),
                "gamma_min": float(gamma.min()),
                "gamma_max": float(gamma.max()),
                "beta_min": float(beta.min()),
                "beta_max": float(beta.max()),
                "nonfinite": bool(
                    (not torch.isfinite(mean).all())
                    or (not torch.isfinite(var).all())
                    or (not torch.isfinite(gamma).all())
                    or (not torch.isfinite(beta).all())
                ),
                "negative_var": bool((var < 0).any()),
            }
        )
    return rows


@torch.no_grad()
def per_image_l2(
    model: NECST,
    images: torch.Tensor,
    seed: int,
    train_mode: bool,
    deterministic: bool,
) -> np.ndarray:
    """画像ごとの二乗和を返す．

    Args:
        model (NECST): 評価するモデル．
        images (torch.Tensor): 形状 (N, 3, 32, 32)．
        seed (int): 評価直前に設定する乱数 seed．
        train_mode (bool): True なら `train()`，False なら `eval()`．
        deterministic (bool): True ならビットを確率 0.5 で丸める．

    Returns:
        np.ndarray: 形状 (N,) の二乗和．
    """
    if train_mode:
        model.train()
    else:
        model.eval()
    set_seed(seed)
    device = next(model.parameters()).device
    out = np.empty(images.size(0), dtype=np.float64)
    for start in range(0, images.size(0), 100):
        batch = images[start : start + 100].to(device)
        recon = model(batch, n_samples=1, deterministic=deterministic)["recon"][0]
        out[start : start + batch.size(0)] = (
            (recon - batch) ** 2
        ).sum(dim=(1, 2, 3)).cpu().numpy()
    return out


def repeat_eval(model: NECST, images: torch.Tensor, seeds: list[int]) -> dict:
    """同じ重みを複数 seed で評価し，平均二乗和の平均と標準偏差を返す．

    Args:
        model (NECST): `eval()` で評価するモデル．
        images (torch.Tensor): 形状 (N, 3, 32, 32)．
        seeds (list[int]): 各回の seed．同一値の繰り返しを許す．

    Returns:
        dict: 10 回の平均二乗和と，その平均・標準偏差．
    """
    means = []
    per_image = []
    for seed in tqdm(seeds, leave=False, desc="repeat-eval"):
        values = per_image_l2(model, images, seed=seed, train_mode=False, deterministic=False)
        means.append(float(values.mean()))
        per_image.append(values)
    arr = np.asarray(means, dtype=np.float64)
    stacked = np.stack(per_image, axis=0)
    return {
        "seeds": seeds,
        "mean_l2_each_run": [float(v) for v in arr],
        "mean_of_runs": float(arr.mean()),
        "std_of_runs_ddof1": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "max_abs_diff_between_runs": float(np.max(arr) - np.min(arr)),
        "mean_per_image_std_ddof1": float(stacked.std(axis=0, ddof=1).mean()),
    }


def mode_gap(model: NECST, images: torch.Tensor) -> dict:
    """同じビット列で学習モードと評価モードの二乗和を比べる．

    学習モードは移動統計を更新するため，複製したモデルだけで実行する．

    Args:
        model (NECST): 元のモデル．この関数の後も評価モードの統計を保つ．
        images (torch.Tensor): 形状 (N, 3, 32, 32)．

    Returns:
        dict: 両モードの平均二乗和と，再構成の平均絶対差．
    """
    eval_model = build_model(model.state_dict(), model.bn_mode, model.l2_mode)
    train_model = build_model(model.state_dict(), model.bn_mode, model.l2_mode)
    eval_l2 = per_image_l2(eval_model, images, seed=0, train_mode=False, deterministic=True)
    train_l2 = per_image_l2(train_model, images, seed=0, train_mode=True, deterministic=True)
    eval_model.eval()
    train_model.train()
    set_seed(0)
    device = next(eval_model.parameters()).device
    abs_sum = 0.0
    n_pix = 0
    for start in range(0, images.size(0), 100):
        batch = images[start : start + 100].to(device)
        set_seed(0)
        recon_eval = eval_model(batch, n_samples=1, deterministic=True)["recon"][0]
        set_seed(0)
        recon_train = train_model(batch, n_samples=1, deterministic=True)["recon"][0]
        abs_sum += float((recon_eval - recon_train).abs().sum().item())
        n_pix += int(recon_eval.numel())
    return {
        "deterministic_eval_mean_l2": float(eval_l2.mean()),
        "deterministic_train_mean_l2": float(train_l2.mean()),
        "l2_gap_eval_minus_train": float(eval_l2.mean() - train_l2.mean()),
        "mean_abs_recon_diff": float(abs_sum / max(n_pix, 1)),
    }


def plot_curves(series: dict[str, np.ndarray], split_epoch: int) -> None:
    """検証曲線を 1 枚に保存する．

    Args:
        series (dict[str, np.ndarray]): 名前から形状 (T,) の検証 L2．
        split_epoch (int): 縦線を引く epoch．
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    for name, values in series.items():
        ax.plot(np.arange(values.size), values, label=name, linewidth=1.0)
    ax.axvline(split_epoch, color="C3", linestyle="--", linewidth=1.0, label=f"epoch {split_epoch}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation L2")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "val_curves.png", dpi=150)
    fig.savefig(OUT / "val_curves.pdf")
    plt.close(fig)


def main() -> None:
    """ログ要約と，保存済み重みの再評価を JSON と図へ書く．"""
    OUT.mkdir(parents=True, exist_ok=True)
    logs = {
        "experiment_c": np.asarray(json.loads((C_DIR / "log.json").read_text())["val_mean_l2_sum"], dtype=np.float64),
        "experiment_b": np.asarray(json.loads((B_DIR / "log.json").read_text())["val_mean_l2_sum"], dtype=np.float64),
        "baseline": np.asarray(json.loads((BASE_DIR / "log.json").read_text())["val_mean_l2_sum"], dtype=np.float64),
    }
    curves = {name: summarize_curve(name, values, 123) for name, values in logs.items()}
    plot_curves(logs, 123)

    _, valid_x, _ = load_splits("cifar10", seed=0)
    checkpoints = {
        "best": C_DIR / "best_model.pth",
        "last": C_DIR / "last_checkpoint.pth",
    }
    results = {"curves": curves, "checkpoints": {}}
    for label, path in checkpoints.items():
        state, epoch = load_weights(path)
        model = build_model(state, bn_mode="batch", l2_mode="kernel_half")
        fixed = repeat_eval(model, valid_x, seeds=[0] * N_REPEATS)
        varied = repeat_eval(model, valid_x, seeds=list(range(N_REPEATS)))
        results["checkpoints"][label] = {
            "path": str(path),
            "recorded_epoch": epoch,
            "bn": bn_summary(model),
            "fixed_seed": fixed,
            "varied_seed": varied,
            "mode_gap": mode_gap(model, valid_x),
        }
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    (OUT / "summary.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(curves, indent=2))
    for label, row in results["checkpoints"].items():
        print(label, "epoch", row["recorded_epoch"])
        print(" fixed", row["fixed_seed"]["mean_of_runs"], row["fixed_seed"]["std_of_runs_ddof1"])
        print(" varied", row["varied_seed"]["mean_of_runs"], row["varied_seed"]["std_of_runs_ddof1"])
        print(" gap", row["mode_gap"])


if __name__ == "__main__":
    main()
