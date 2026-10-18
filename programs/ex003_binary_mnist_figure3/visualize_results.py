"""Phase 1 と全条件の結果を集計し，PNG だけを保存する．"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "outputs" / "ex003_binary_mnist_figure3"

PAPER_EPS = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
PAPER_NECST = np.array([0.039, 0.052, 0.066, 0.091, 0.125, 0.131])
PAPER_VAE = np.array([0.047, 0.064, 0.094, 0.120, 0.144, 0.150])


def paper_value(method: str, eps: float) -> float:
    """Figure 3 左の表から再構成誤差を引く．

    Args:
        method (str): `NECST` または `VAE_LDPC`．
        eps (float): ビット反転確率．

    Returns:
        float: 論文の値．該当が無ければ nan．
    """
    table = PAPER_NECST if method == "NECST" else PAPER_VAE
    index = np.where(np.isclose(PAPER_EPS, eps))[0]
    if index.size == 0:
        return float("nan")
    return float(table[int(index[0])])


def _ldpc_fail_rate(metrics: dict) -> float:
    """検査方程式が満たされなかったブロックの割合を返す．

    Args:
        metrics (dict): `test_metrics.json` の内容．

    Returns:
        float: 未成立率．LDPC を使わない手法は nan．
    """
    if "ldpc_check_fail_rate" in metrics:
        return float(metrics["ldpc_check_fail_rate"])
    blocks = float(metrics.get("ldpc_n_blocks", 0.0))
    if blocks <= 0.0:
        return float("nan")
    return float(metrics.get("ldpc_n_invalid", 0.0)) / blocks


def figure_metric(method: str, metrics: dict) -> float:
    """Figure 3 と比較するハミング率を選ぶ．

    Args:
        method (str): 手法名．
        metrics (dict): `test_metrics.json` の内容．

    Returns:
        float: 画素平均ハミング率．
    """
    if method == "VAE_LDPC":
        return float(metrics["ldpc_hamming_rate"])
    return float(metrics["hamming_rate"])


def collect_rows(root: Path = OUTPUT_ROOT) -> pd.DataFrame:
    """完了した run のテスト指標を集める．

    Args:
        root (Path): `outputs/ex003_binary_mnist_figure3`．

    Returns:
        pd.DataFrame: 1 行が 1 run．
    """
    rows = []
    for path in sorted(root.rglob("test_metrics.json")):
        run = path.parent
        config = json.loads((run / "config.json").read_text())
        metrics = json.loads(path.read_text())
        sampling = {}
        sampling_path = run / "eval_sampling.json"
        if sampling_path.is_file():
            sampling = json.loads(sampling_path.read_text())
        method = config["method"]
        eps = float(config["noise"])
        hamming = figure_metric(method, metrics)
        phase = "phase1" if "phase1" in run.parts else "full"
        rows.append(
            {
                "phase": phase,
                "method": method,
                "eps": eps,
                "seed": int(config["seed"]),
                "epochs": int(config["epochs"]),
                "hamming_rate": hamming,
                "collapsed_hamming_rate": float(metrics["hamming_rate"]),
                "mean_bce": float(metrics["mean_bce"]),
                "bce_sum": float(metrics["bce_sum"]),
                "prob_mse": float(metrics["prob_mse"]),
                "hard_l2_sum": float(metrics["hard_l2_sum"]),
                "ldpc_n_invalid": float(metrics.get("ldpc_n_invalid", 0.0)),
                "ldpc_n_blocks": float(metrics.get("ldpc_n_blocks", 0.0)),
                "ldpc_check_fail_rate": _ldpc_fail_rate(metrics),
                "ldpc_info_bit_error_rate": metrics.get("ldpc_info_bit_error_rate"),
                "eval_seed_a": sampling.get("eval_seed_a"),
                "eval_seed_b": sampling.get("eval_seed_b"),
                "sampling_hamming_b": sampling.get("ldpc_hamming_b", sampling.get("hamming_b")),
                "paper": paper_value(method, eps),
                "paper_difference": hamming - paper_value(method, eps),
                "run_dir": str(run),
            }
        )
    return pd.DataFrame(rows)


def aggregate_mean_std(frame: pd.DataFrame) -> pd.DataFrame:
    """seed 間の平均と標本標準偏差を計算する．

    画像間のばらつきではなく，学習 seed 間のばらつきである．
    seed が 1 つのときは標準偏差を空にする．

    Args:
        frame (pd.DataFrame): `collect_rows` の結果．

    Returns:
        pd.DataFrame: method，eps，平均，標準偏差．
    """
    if frame.empty:
        return frame
    records = []
    for (phase, method, eps), group in frame.groupby(["phase", "method", "eps"], sort=True):
        values = group["hamming_rate"].to_numpy(dtype=float)
        std = float(np.std(values, ddof=1)) if values.size >= 2 else float("nan")
        records.append(
            {
                "phase": phase,
                "method": method,
                "eps": float(eps),
                "n_seeds": int(values.size),
                "hamming_mean": float(values.mean()),
                "hamming_std": std,
                "paper": paper_value(str(method), float(eps)),
                "paper_difference": float(values.mean() - paper_value(str(method), float(eps))),
            }
        )
    return pd.DataFrame(records)


def plot_figure3(summary: pd.DataFrame, out_path: Path) -> None:
    """論文の点と再現結果を同じ軸に描く．

    Args:
        summary (pd.DataFrame): 平均と標準偏差．
        out_path (Path): PNG の保存先．

    Returns:
        None
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(PAPER_EPS, PAPER_NECST, linestyle="--", marker="x", color="C0", label="Paper NECST")
    ax.plot(PAPER_EPS, PAPER_VAE, linestyle="--", marker="x", color="C1", label="Paper VAE+LDPC")
    styles = {"NECST": ("C0", "o"), "VAE_LDPC": ("C1", "s")}
    for method, (color, marker) in styles.items():
        part = summary[summary["method"] == method].sort_values("eps")
        if part.empty:
            continue
        x = part["eps"].to_numpy()
        y = part["hamming_mean"].to_numpy()
        ax.plot(x, y, linestyle="-", marker=marker, color=color, label="Reproduced " + ("VAE+LDPC" if method == "VAE_LDPC" else method))
        std = part["hamming_std"].to_numpy()
        if np.isfinite(std).any():
            band = np.where(np.isfinite(std), std, 0.0)
            ax.fill_between(x, y - band, y + band, color=color, alpha=0.2)
    ax.set_xlim(-0.02, 0.52)
    ax.set_xticks(PAPER_EPS)
    ax.set_xlabel("Channel noise level (ε)")
    ax.set_ylabel("Reconstruction error")
    if not summary.empty and set(summary["phase"]) == {"phase1"}:
        ax.set_title("Phase 1, 2 epochs")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_learning_curves(root: Path, out_path: Path) -> None:
    """学習損失と検証 BCE を描く．

    Args:
        root (Path): run を探す起点．
        out_path (Path): PNG の保存先．

    Returns:
        None
    """
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    found = False
    for path in sorted(root.rglob("log.json")):
        history = json.loads(path.read_text())
        config = json.loads((path.parent / "config.json").read_text())
        label = config["method"]
        epochs = np.arange(len(history["train_mean_bce"]))
        axes[0].plot(epochs, history["train_mean_bce"], label=label)
        axes[1].plot(epochs, history["val_mean_bce"], label=label)
        found = True
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Train mean BCE")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation mean BCE")
    if found:
        axes[0].legend(fontsize=8)
        axes[1].legend(fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_reconstructions(root: Path, out_path: Path) -> None:
    """原画像，NECST，VAE+LDPC を並べる．

    Args:
        root (Path): `preview.npz` を探す起点．
        out_path (Path): PNG の保存先．

    Returns:
        None
    """
    previews = {}
    original = None
    for path in sorted(root.rglob("preview.npz")):
        config = json.loads((path.parent / "config.json").read_text())
        data = np.load(path)
        previews[config["method"]] = data["recon"]
        original = data["original"]
    if original is None:
        return
    rows = [("Original", original)]
    if "NECST" in previews:
        rows.append(("NECST", previews["NECST"]))
    if "VAE_LDPC" in previews:
        rows.append(("VAE+LDPC", previews["VAE_LDPC"]))
    n_show = min(8, original.shape[0])
    fig, axes = plt.subplots(len(rows), n_show, figsize=(n_show, len(rows)))
    if len(rows) == 1:
        axes = np.expand_dims(axes, 0)
    for row, (name, images) in enumerate(rows):
        for col in range(n_show):
            axes[row, col].imshow(images[col], cmap="gray", vmin=0, vmax=1)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            for spine in axes[row, col].spines.values():
                spine.set_visible(False)
        axes[row, 0].set_ylabel(name, fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_eps01_learning(run_dirs: list[Path], out_path: Path) -> None:
    """ε = 0.1 の 3 seed について，BCE の平均と標準偏差を描く．

    Args:
        run_dirs (list[Path]): 完了した run のディレクトリ．
        out_path (Path): PNG の保存先．

    Returns:
        None
    """
    grouped: dict[str, list[np.ndarray]] = {
        "NECST": [],
        "NECST_val": [],
        "VAE_LDPC": [],
        "VAE_LDPC_val": [],
    }
    for run in run_dirs:
        config = json.loads((run / "config.json").read_text())
        history = json.loads((run / "log.json").read_text())
        method = str(config["method"])
        grouped[method].append(np.asarray(history["train_mean_bce"], dtype=float))
        grouped[method + "_val"].append(np.asarray(history["val_mean_bce"], dtype=float))
    fig, ax = plt.subplots(figsize=(5, 5))
    styles = {
        "NECST": ("C0", "NECST train", "NECST val"),
        "VAE_LDPC": ("C1", "VAE+LDPC train", "VAE+LDPC val"),
    }
    for method, (color, train_label, val_label) in styles.items():
        train_curves = grouped[method]
        val_curves = grouped.get(method + "_val", [])
        if not train_curves:
            continue
        length = min(curve.size for curve in train_curves + val_curves)
        epochs = np.arange(length)
        train_stack = np.stack([curve[:length] for curve in train_curves])
        val_stack = np.stack([curve[:length] for curve in val_curves])
        train_std = np.std(train_stack, axis=0, ddof=1) if train_stack.shape[0] >= 2 else np.zeros(length)
        val_std = np.std(val_stack, axis=0, ddof=1) if val_stack.shape[0] >= 2 else np.zeros(length)
        ax.plot(epochs, train_stack.mean(axis=0), color=color, linestyle="--", label=train_label)
        ax.fill_between(epochs, train_stack.mean(axis=0) - train_std, train_stack.mean(axis=0) + train_std, color=color, alpha=0.15)
        ax.plot(epochs, val_stack.mean(axis=0), color=color, linestyle="-", label=val_label)
        ax.fill_between(epochs, val_stack.mean(axis=0) - val_std, val_stack.mean(axis=0) + val_std, color=color, alpha=0.15)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean BCE")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_eps01_vs_paper(summary: pd.DataFrame, out_path: Path) -> None:
    """ε = 0.1 の 3 seed と論文の値を並べる．

    Args:
        summary (pd.DataFrame): method ごとの平均と標準偏差．
        out_path (Path): PNG の保存先．

    Returns:
        None
    """
    methods = ["NECST", "VAE_LDPC"]
    labels = ["NECST", "VAE+LDPC"]
    means = []
    stds = []
    papers = []
    for method in methods:
        part = summary[summary["method"] == method]
        means.append(float(part["hamming_mean"].iloc[0]) if not part.empty else float("nan"))
        stds.append(float(part["hamming_std"].iloc[0]) if not part.empty else float("nan"))
        papers.append(paper_value(method, 0.1))
    fig, ax = plt.subplots(figsize=(5, 5))
    positions = np.arange(len(methods))
    ax.bar(positions, means, yerr=np.nan_to_num(stds), capsize=4, color=["C0", "C1"], width=0.6)
    ax.scatter(positions, papers, marker="x", s=60, color="black", label="Paper", zorder=3)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Reconstruction error")
    ax.set_xlabel("Method at ε = 0.1")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_eps01(frame: pd.DataFrame) -> None:
    """200 epoch，ε = 0.1 の結果だけを集計して保存する．

    Args:
        frame (pd.DataFrame): 全 run．

    Returns:
        None
    """
    part = frame[(frame["phase"] != "phase1") & np.isclose(frame["eps"], 0.1) & (frame["epochs"] == 200)].copy()
    if part.empty:
        return
    out = OUTPUT_ROOT / "eps01"
    out.mkdir(parents=True, exist_ok=True)
    part.to_csv(out / "eval_by_seed.csv", index=False)
    summary = aggregate_mean_std(part)
    summary.to_csv(out / "eval_mean_std.csv", index=False)
    run_dirs = [Path(path) for path in part["run_dir"]]
    plot_eps01_learning(run_dirs, out / "learning_curves.png")
    plot_eps01_seed0(run_dirs, out / "reconstructions.png")
    plot_eps01_vs_paper(summary[np.isclose(summary["eps"], 0.1)], out / "paper_comparison.png")


def plot_eps01_seed0(run_dirs: list[Path], out_path: Path) -> None:
    """seed 0 の原画像と再構成を並べる．

    Args:
        run_dirs (list[Path]): 完了した run のディレクトリ．
        out_path (Path): PNG の保存先．

    Returns:
        None
    """
    previews = {}
    original = None
    for run in run_dirs:
        config = json.loads((run / "config.json").read_text())
        if int(config["seed"]) != 0 or not (run / "preview.npz").is_file():
            continue
        data = np.load(run / "preview.npz")
        previews[str(config["method"])] = data["recon"]
        original = data["original"]
    if original is None:
        return
    rows = [("Original", original)]
    if "NECST" in previews:
        rows.append(("NECST", previews["NECST"]))
    if "VAE_LDPC" in previews:
        rows.append(("VAE+LDPC", previews["VAE_LDPC"]))
    n_show = min(8, original.shape[0])
    fig, axes = plt.subplots(len(rows), n_show, figsize=(n_show, len(rows)))
    if len(rows) == 1:
        axes = np.expand_dims(axes, 0)
    for row, (name, images) in enumerate(rows):
        for col in range(n_show):
            axes[row, col].imshow(images[col], cmap="gray", vmin=0, vmax=1)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            for spine in axes[row, col].spines.values():
                spine.set_visible(False)
        axes[row, 0].set_ylabel(name, fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _full_runs(frame: pd.DataFrame) -> pd.DataFrame:
    """200 epoch の本学習だけを残す．

    Args:
        frame (pd.DataFrame): `collect_rows` の結果．

    Returns:
        pd.DataFrame: Phase 1 を除いた行．
    """
    if frame.empty:
        return frame
    return frame[(frame["phase"] != "phase1") & (frame["epochs"] == 200)].copy()


def plot_all_learning(run_dirs: list[Path], out_path: Path) -> None:
    """ε ごとの検証 BCE を，3 seed の平均と標準偏差で描く．

    Args:
        run_dirs (list[Path]): 完了した run のディレクトリ．
        out_path (Path): PNG の保存先．

    Returns:
        None
    """
    grouped: dict[tuple[str, float], list[np.ndarray]] = {}
    for run in run_dirs:
        config = json.loads((run / "config.json").read_text())
        history = json.loads((run / "log.json").read_text())
        key = (str(config["method"]), float(config["noise"]))
        grouped.setdefault(key, []).append(np.asarray(history["val_mean_bce"], dtype=float))
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    panels = (("NECST", axes[0]), ("VAE_LDPC", axes[1]))
    for method, ax in panels:
        for eps in PAPER_EPS:
            curves = grouped.get((method, float(eps)), [])
            if not curves:
                continue
            length = min(curve.size for curve in curves)
            stack = np.stack([curve[:length] for curve in curves])
            mean = stack.mean(axis=0)
            std = np.std(stack, axis=0, ddof=1) if stack.shape[0] >= 2 else np.zeros(length)
            epochs = np.arange(length)
            line = ax.plot(epochs, mean, label=f"ε={eps:.1f}")
            ax.fill_between(epochs, mean - std, mean + std, color=line[0].get_color(), alpha=0.15)
        ax.set_title(method if method == "NECST" else "VAE+LDPC")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation mean BCE")
        ax.legend(fontsize=7)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_all_reconstructions(run_dirs: list[Path], out_path: Path) -> None:
    """seed 0 の原画像と，各 ε の再構成を並べる．

    Args:
        run_dirs (list[Path]): 完了した run のディレクトリ．
        out_path (Path): PNG の保存先．

    Returns:
        None
    """
    images: dict[tuple[str, float], np.ndarray] = {}
    original = None
    for run in run_dirs:
        config = json.loads((run / "config.json").read_text())
        if int(config["seed"]) != 0 or not (run / "preview.npz").is_file():
            continue
        data = np.load(run / "preview.npz")
        images[(str(config["method"]), float(config["noise"]))] = data["recon"]
        original = data["original"]
    if original is None:
        return
    rows: list[tuple[str, np.ndarray]] = [("Original", original)]
    for method, label in (("NECST", "NECST"), ("VAE_LDPC", "VAE+LDPC")):
        for eps in PAPER_EPS:
            recon = images.get((method, float(eps)))
            if recon is not None:
                rows.append((f"{label} ε={eps:.1f}", recon))
    n_show = min(8, original.shape[0])
    fig, axes = plt.subplots(len(rows), n_show, figsize=(n_show, len(rows) * 0.9))
    if len(rows) == 1:
        axes = np.expand_dims(axes, 0)
    for row, (name, pictures) in enumerate(rows):
        for col in range(n_show):
            axes[row, col].imshow(pictures[col], cmap="gray", vmin=0, vmax=1)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            for spine in axes[row, col].spines.values():
                spine.set_visible(False)
        axes[row, 0].set_ylabel(name, fontsize=7)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_ldpc_table(frame: pd.DataFrame, out_dir: Path) -> None:
    """VAE+LDPC の検査失敗率と情報ビット誤り率を CSV にする．

    Args:
        frame (pd.DataFrame): 200 epoch の run．
        out_dir (Path): 保存先ディレクトリ．

    Returns:
        None
    """
    vae = frame[frame["method"] == "VAE_LDPC"].copy()
    columns = [
        "eps",
        "seed",
        "ldpc_n_invalid",
        "ldpc_n_blocks",
        "ldpc_check_fail_rate",
        "ldpc_info_bit_error_rate",
        "hamming_rate",
    ]
    vae[columns].sort_values(["eps", "seed"]).to_csv(out_dir / "ldpc_by_seed.csv", index=False)
    records = []
    for eps, group in vae.groupby("eps", sort=True):
        fail = group["ldpc_check_fail_rate"].to_numpy(dtype=float)
        info = group["ldpc_info_bit_error_rate"].to_numpy(dtype=float)
        records.append(
            {
                "eps": float(eps),
                "n_seeds": int(fail.size),
                "check_fail_mean": float(np.mean(fail)),
                "check_fail_std": float(np.std(fail, ddof=1)) if fail.size >= 2 else float("nan"),
                "info_ber_mean": float(np.mean(info)),
                "info_ber_std": float(np.std(info, ddof=1)) if info.size >= 2 else float("nan"),
            }
        )
    pd.DataFrame(records).to_csv(out_dir / "ldpc_mean_std.csv", index=False)


def save_figure3(frame: pd.DataFrame) -> None:
    """ε = 0.0 から 0.5 の 200 epoch 結果を Figure 3（左）として保存する．

    Args:
        frame (pd.DataFrame): `collect_rows` の結果．

    Returns:
        None
    """
    part = _full_runs(frame)
    if part.empty:
        return
    out = OUTPUT_ROOT / "figure3"
    out.mkdir(parents=True, exist_ok=True)
    part.to_csv(out / "eval_by_seed.csv", index=False)
    summary = aggregate_mean_std(part)
    summary.to_csv(out / "eval_mean_std.csv", index=False)
    plot_figure3(summary, out / "figure3_left.png")
    run_dirs = [Path(path) for path in part["run_dir"]]
    plot_all_learning(run_dirs, out / "learning_curves.png")
    plot_all_reconstructions(run_dirs, out / "reconstructions.png")
    if (part["method"] == "VAE_LDPC").any():
        save_ldpc_table(part, out)


def main() -> None:
    """CSV と PNG を `outputs/ex003_binary_mnist_figure3` に書く．

    Returns:
        None
    """
    frame = collect_rows()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    if frame.empty:
        print("結果がまだありません")
        return
    by_seed = OUTPUT_ROOT / "eval_by_seed.csv"
    frame.to_csv(by_seed, index=False)
    summary = aggregate_mean_std(frame)
    summary_path = OUTPUT_ROOT / "eval_mean_std.csv"
    summary.to_csv(summary_path, index=False)
    phase1 = summary[summary["phase"] == "phase1"]
    target = phase1 if not phase1.empty else summary
    plot_figure3(target, OUTPUT_ROOT / "figure3_left_hamming.png")
    curve_root = OUTPUT_ROOT / "phase1" if (OUTPUT_ROOT / "phase1").is_dir() else OUTPUT_ROOT
    plot_learning_curves(curve_root, OUTPUT_ROOT / "learning_curves.png")
    plot_reconstructions(curve_root, OUTPUT_ROOT / "reconstructions.png")
    save_eps01(frame)
    save_figure3(frame)
    print(f"saved {by_seed}")
    print(f"saved {summary_path}")


if __name__ == "__main__":
    main()
