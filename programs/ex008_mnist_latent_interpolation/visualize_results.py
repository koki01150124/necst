"""Figure 4 の再現画像，反転順序 seed の比較，潜在ビット列の図と集計 CSV を保存する．

`PAIRS`，`ORDER_SEEDS`，`MAIN_ORDER_SEED`，`IMAGES_PER_ROW` を書き換えると描く条件を選べる．
画像は復号した画素確率をそのままグレースケール（0 = 白，1 = 黒）で表示する．
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "outputs" / "ex008_mnist_latent_interpolation"
FIG_DIR = OUTPUT_ROOT / "figures"
PAIRS = [(6, 3), (8, 4)]
ORDER_SEEDS = [0, 1, 2]
MAIN_ORDER_SEED = 0
MODEL_TAG = "eps0.1_seed0"
IMAGES_PER_ROW = 15
PANEL = {(6, 3): "a", (8, 4): "b"}


def load_result(pair: tuple[int, int], order_seed: int) -> tuple[dict[str, np.ndarray], dict]:
    """1 つのペアと順序 seed の補間結果を読む．

    Args:
        pair (tuple[int, int]): （開始の数字，終了の数字）．
        order_seed (int): 反転順序の seed．

    Returns:
        tuple[dict[str, np.ndarray], dict]: `interpolation.npz` の配列と `summary.json`．
    """
    target = OUTPUT_ROOT / f"{pair[0]}to{pair[1]}" / MODEL_TAG / f"order{order_seed}"
    with np.load(target / "interpolation.npz") as handle:
        arrays = {key: handle[key] for key in handle.files}
    return arrays, json.loads((target / "summary.json").read_text())


def _image_grid(axes: np.ndarray, images: np.ndarray, start_row: int = 0) -> None:
    """28 × 28 の画像を行優先で並べ，使わない枠は消す．

    Args:
        axes (np.ndarray): 形状 (rows, cols) の Axes．
        images (np.ndarray): 形状 (S, 784) の 0〜1．
        start_row (int): 描き始める行．

    Returns:
        None
    """
    cols = axes.shape[1]
    for index in range(images.shape[0]):
        ax = axes[start_row + index // cols, index % cols]
        ax.imshow(images[index].reshape(28, 28), cmap="gray_r", vmin=0.0, vmax=1.0)
        ax.set_xticks([])
        ax.set_yticks([])


def _blank(axes: np.ndarray) -> None:
    """画像のない枠を消す．

    Args:
        axes (np.ndarray): Axes の配列．

    Returns:
        None
    """
    for ax in axes.ravel():
        if not ax.images:
            ax.axis("off")


def plot_figure4(pair: tuple[int, int], order_seed: int, out_path: Path) -> None:
    """Figure 4 と同じく，全ステップの復号画像を 1 行 15 枚で順に並べる．

    Args:
        pair (tuple[int, int]): （開始の数字，終了の数字）．
        order_seed (int): 反転順序の seed．
        out_path (Path): 保存先．

    Returns:
        None
    """
    arrays, summary = load_result(pair, order_seed)
    probs = arrays["decoded_probs"]
    rows = int(np.ceil(probs.shape[0] / IMAGES_PER_ROW))
    fig, axes = plt.subplots(rows, IMAGES_PER_ROW, figsize=(IMAGES_PER_ROW * 0.6, rows * 0.6 + 0.45), squeeze=False)
    _image_grid(axes, probs)
    _blank(axes)
    fig.suptitle(
        f"({PANEL[pair]}) MNIST: {pair[0]} → {pair[1]}  start = test #{summary['start_index']} (MNIST #{summary['start_mnist_index']}), "
        f"end = test #{summary['end_index']} (MNIST #{summary['end_mnist_index']})\n"
        f"NECST 100 bits, ε = {summary['model_eps']}, model seed {summary['model_seed']}, flip-order seed {order_seed}, "
        f"{summary['hamming_distance']} flips, {summary['n_images']} images (row-major, 15 per row)",
        fontsize=7,
    )
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=1 - 0.4 / (rows * 0.6 + 0.45), wspace=0.05, hspace=0.05)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_order_seed_comparison(pair: tuple[int, int], out_path: Path) -> None:
    """順序 seed 0，1，2 の補間を上下に並べる．

    Args:
        pair (tuple[int, int]): （開始の数字，終了の数字）．
        out_path (Path): 保存先．

    Returns:
        None
    """
    results = [load_result(pair, seed) for seed in ORDER_SEEDS]
    n_images = results[0][0]["decoded_probs"].shape[0]
    rows_per = int(np.ceil(n_images / IMAGES_PER_ROW))
    fig, axes = plt.subplots(rows_per * len(ORDER_SEEDS), IMAGES_PER_ROW, figsize=(IMAGES_PER_ROW * 0.55, rows_per * len(ORDER_SEEDS) * 0.55 + 0.3), squeeze=False)
    for block, (arrays, _) in enumerate(results):
        _image_grid(axes, arrays["decoded_probs"], start_row=block * rows_per)
        axes[block * rows_per, 0].set_ylabel(f"order {ORDER_SEEDS[block]}", fontsize=6)
    _blank(axes)
    summary = results[0][1]
    fig.suptitle(f"{pair[0]} → {pair[1]}: flip-order seeds {ORDER_SEEDS} (blocks top to bottom), ε = {summary['model_eps']}, model seed {summary['model_seed']}", fontsize=7)
    fig.subplots_adjust(left=0.03, right=0.99, bottom=0.01, top=1 - 0.25 / (rows_per * len(ORDER_SEEDS) * 0.55 + 0.3), wspace=0.05, hspace=0.05)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_inputs_and_bits(out_path: Path) -> None:
    """開始・終了の入力画像，その再構成，100 bit の潜在表現，主図の潜在ビット列の推移を描く．

    Args:
        out_path (Path): 保存先．

    Returns:
        None
    """
    fig, axes = plt.subplots(len(PAIRS), 5, figsize=(13, 3.2 * len(PAIRS)), gridspec_kw={"width_ratios": [1, 1, 1, 1, 4]})
    for row, pair in enumerate(PAIRS):
        arrays, summary = load_result(pair, MAIN_ORDER_SEED)
        panels = [
            (arrays["start_image"], f"input {pair[0]} (test #{summary['start_index']})"),
            (arrays["decoded_probs"][0], f"decoded start"),
            (arrays["end_image"], f"input {pair[1]} (test #{summary['end_index']})"),
            (arrays["decoded_probs"][-1], f"decoded end"),
        ]
        for col, (image, title) in enumerate(panels):
            axes[row, col].imshow(image.reshape(28, 28), cmap="gray_r", vmin=0, vmax=1)
            axes[row, col].set_title(title, fontsize=7)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
        path = arrays["bits_path"].astype(float)
        changed = np.zeros_like(path)
        for step, bit in enumerate(arrays["order"], start=1):
            changed[step, bit] = 1
        rgb = np.stack([1 - path] * 3, axis=-1)
        rgb[changed == 1] = (0.85, 0.1, 0.1)
        axes[row, 4].imshow(rgb, aspect="auto", interpolation="nearest")
        axes[row, 4].set_xlabel("latent bit index (0–99)", fontsize=7)
        axes[row, 4].set_ylabel("step", fontsize=7)
        axes[row, 4].set_title(f"{pair[0]} → {pair[1]} latent bits per step (black = 1, red = bit flipped at that step), order seed {MAIN_ORDER_SEED}", fontsize=7)
        axes[row, 4].tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def step_metrics() -> pd.DataFrame:
    """全ペアと順序 seed の `steps.csv` を 1 つの表にする．

    Returns:
        pd.DataFrame: ペア，順序 seed，ステップごとの指標．
    """
    frames = []
    for pair in PAIRS:
        for seed in ORDER_SEEDS:
            frame = pd.read_csv(OUTPUT_ROOT / f"{pair[0]}to{pair[1]}" / MODEL_TAG / f"order{seed}" / "steps.csv", dtype={"bits": str})
            frame.insert(0, "order_seed", seed)
            frame.insert(0, "pair", f"{pair[0]}to{pair[1]}")
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def order_seed_differences() -> pd.DataFrame:
    """同じステップ数での，順序 seed 間の復号画像の差を求める．

    Returns:
        pd.DataFrame: ペア，ステップ，seed の組ごとの画素確率の平均絶対差と，硬判定画素の不一致数．
    """
    records = []
    for pair in PAIRS:
        probs = {seed: load_result(pair, seed)[0]["decoded_probs"] for seed in ORDER_SEEDS}
        for step in range(probs[ORDER_SEEDS[0]].shape[0]):
            for a, b in ((0, 1), (0, 2), (1, 2)):
                diff = np.abs(probs[a][step] - probs[b][step])
                hard = int(np.sum((probs[a][step] >= 0.5) != (probs[b][step] >= 0.5)))
                records.append({"pair": f"{pair[0]}to{pair[1]}", "step": step, "seeds": f"{a}-{b}", "mean_abs_prob_diff": float(diff.mean()), "hard_pixel_mismatch": hard})
    return pd.DataFrame(records)


def plot_step_metrics(metrics: pd.DataFrame, out_path: Path) -> None:
    """ステップごとに，硬判定した復号画像と開始・終了の入力画像の画素不一致数を順序 seed ごとに描く．

    Args:
        metrics (pd.DataFrame): `step_metrics` の結果．
        out_path (Path): 保存先．

    Returns:
        None
    """
    fig, axes = plt.subplots(1, len(PAIRS), figsize=(10, 4.5))
    for ax, pair in zip(np.atleast_1d(axes), PAIRS):
        part = metrics[metrics["pair"] == f"{pair[0]}to{pair[1]}"]
        for seed in ORDER_SEEDS:
            rows = part[part["order_seed"] == seed]
            ax.plot(rows["step"], rows["pixel_hamming_to_start_image"], color=f"C{seed}", linestyle="-", label=f"to start image, order {seed}")
            ax.plot(rows["step"], rows["pixel_hamming_to_end_image"], color=f"C{seed}", linestyle="--", label=f"to end image, order {seed}")
        ax.set_xlabel("Number of flipped latent bits")
        ax.set_ylabel("Pixel mismatches (decoded ≥ 0.5 vs. input)")
        ax.set_title(f"{pair[0]} → {pair[1]}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """図と CSV を保存する．

    Returns:
        None
    """
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for pair in PAIRS:
        plot_figure4(pair, MAIN_ORDER_SEED, FIG_DIR / f"figure4{PANEL[pair]}_{pair[0]}to{pair[1]}.png")
        plot_order_seed_comparison(pair, FIG_DIR / f"order_seed_comparison_{pair[0]}to{pair[1]}.png")
    plot_inputs_and_bits(FIG_DIR / "inputs_and_latent_bits.png")
    metrics = step_metrics()
    metrics.to_csv(FIG_DIR / "steps_all.csv", index=False)
    plot_step_metrics(metrics, FIG_DIR / "pixel_distance_by_step.png")
    diffs = order_seed_differences()
    diffs.to_csv(FIG_DIR / "order_seed_differences.csv", index=False)
    print(diffs.groupby("pair")[["mean_abs_prob_diff", "hard_pixel_mismatch"]].agg(["mean", "max"]))


if __name__ == "__main__":
    main()
