"""Binary Omniglot の全 run を集計し，CSV と PNG を保存する．

出力先は `outputs/ex005_binary_omniglot_figure3/figure3/`（全条件）と
`outputs/ex005_binary_omniglot_figure3/phase2/`（ε = 0.1，seed 0 の予備本学習）である．
Phase 1 のスモークテストの run は集計に含めない．

`METHODS`，`NOISES`，`SEEDS` を書き換えると，描く条件を選べる．
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _load_to_display():
    """同じディレクトリの `data.py` から表示用の転置関数を読み込む．

    ノートブックは先に別実験の `data` を `sys.modules` へ載せている．
    名前 `data` ではそちらを掴むため，ファイルパスから読み込む．

    Returns:
        Callable: 画像を表示向きへ転置する関数．
    """
    path = Path(__file__).resolve().parent / "data.py"
    spec = importlib.util.spec_from_file_location("ex005_omniglot_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.to_display


to_display = _load_to_display()

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "outputs" / "ex005_binary_omniglot_figure3"
FIG_DIR = OUTPUT_ROOT / "figure3"
PHASE2_DIR = OUTPUT_ROOT / "phase2"

METHODS = ["NECST", "VAE_LDPC"]
NOISES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
SEEDS = [0, 1, 2]
LABELS = {"NECST": "NECST", "VAE_LDPC": "VAE+LDPC"}
COLORS = {"NECST": "C0", "VAE_LDPC": "C1"}
MARKERS = {"NECST": "o", "VAE_LDPC": "s"}

PAPER_EPS = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
PAPER = {
    "NECST": np.array([0.035, 0.045, 0.057, 0.070, 0.080, 0.080]),
    "VAE_LDPC": np.array([0.048, 0.058, 0.076, 0.092, 0.106, 0.100]),
}


def paper_value(method: str, eps: float) -> float:
    """原論文 Figure 3（左）の Binary Omniglot の値を返す．

    Args:
        method (str): `NECST` または `VAE_LDPC`．
        eps (float): ε．

    Returns:
        float: 論文の再構成誤差．該当が無ければ nan．
    """
    index = np.where(np.isclose(PAPER_EPS, eps))[0]
    if index.size == 0:
        return float("nan")
    return float(PAPER[method][int(index[0])])


def _read_json(path: Path) -> dict:
    """JSON を読む．無ければ空の辞書を返す．

    Args:
        path (Path): JSON ファイル．

    Returns:
        dict: 内容．
    """
    return json.loads(path.read_text()) if path.is_file() else {}


def run_dir(method: str, eps: float, seed: int) -> Path:
    """本学習の run ディレクトリを返す．

    Args:
        method (str): 手法名．
        eps (float): ε．
        seed (int): 学習シード．

    Returns:
        Path: run ディレクトリ．
    """
    return OUTPUT_ROOT / method / f"eps{eps:.1f}" / str(seed)


def collect_rows() -> pd.DataFrame:
    """完了した run のテスト指標，評価乱数の再測定，時間と資源を 1 行ずつ集める．

    Returns:
        pd.DataFrame: 1 行が 1 run．
    """
    rows = []
    for method, eps, seed in itertools.product(METHODS, NOISES, SEEDS):
        run = run_dir(method, eps, seed)
        metrics = _read_json(run / "test_metrics.json")
        if not metrics:
            continue
        sampling = _read_json(run / "eval_sampling.json")
        timing = _read_json(run / "timing.json")
        hamming = float(metrics["ldpc_hamming_rate"] if method == "VAE_LDPC" else metrics["hamming_rate"])
        repeat = sampling.get("ldpc_hamming_b", sampling.get("hamming_b"))
        rows.append(
            {
                "method": method,
                "eps": eps,
                "seed": seed,
                "hamming_rate": hamming,
                "paper": paper_value(method, eps),
                "paper_difference": hamming - paper_value(method, eps),
                "collapsed_bsc_hamming_rate": float(metrics["hamming_rate"]),
                "mean_bce": float(metrics.get("ldpc_mean_bce", metrics["mean_bce"])),
                "bce_sum": float(metrics.get("ldpc_bce_sum", metrics["bce_sum"])),
                "prob_mse": float(metrics.get("ldpc_prob_mse", metrics["prob_mse"])),
                "hard_l2_sum": float(metrics.get("ldpc_hard_l2_sum", metrics["hard_l2_sum"])),
                "eval_seed_b_hamming_rate": float(repeat) if repeat is not None else float("nan"),
                "eval_seed_difference": float(repeat) - hamming if repeat is not None else float("nan"),
                "ldpc_n_blocks": metrics.get("ldpc_n_blocks", np.nan),
                "ldpc_n_invalid": metrics.get("ldpc_n_invalid", np.nan),
                "ldpc_check_fail_rate": metrics.get("ldpc_check_fail_rate", np.nan),
                "ldpc_info_bit_error_rate": metrics.get("ldpc_info_bit_error_rate", np.nan),
                "ldpc_codeword_bit_error_rate": metrics.get("ldpc_codeword_bit_error_rate", np.nan),
                "ldpc_mean_iterations": metrics.get("ldpc_mean_iterations", np.nan),
                "ldpc_flip_rate": metrics.get("ldpc_flip_rate", np.nan),
                "ldpc_hamming_rate_valid_blocks": metrics.get("ldpc_hamming_rate_valid_blocks", np.nan),
                "ldpc_hamming_rate_invalid_blocks": metrics.get("ldpc_hamming_rate_invalid_blocks", np.nan),
                "ldpc_check_fail_rate_eval_seed_b": sampling.get("ldpc_check_fail_rate_b", np.nan),
                "best_epoch": timing.get("best_epoch"),
                "best_val_mean_bce": timing.get("best_val_mean_bce"),
                "train_sec_total": timing.get("train_sec_total"),
                "sec_per_epoch_mean": timing.get("sec_per_epoch_mean"),
                "epoch_sec_mean_recorded": timing.get("epoch_sec_mean_recorded"),
                "test_eval_sec": timing.get("test_eval_sec"),
                "peak_vram_allocated_bytes": timing.get("peak_vram_allocated_bytes"),
                "peak_vram_reserved_bytes": timing.get("peak_vram_reserved_bytes"),
                "process_peak_rss_bytes": timing.get("process_peak_rss_bytes"),
                "n_resumes": timing.get("n_resumes"),
                "finished_at": timing.get("finished_at"),
                "run_dir": str(run.relative_to(ROOT)),
            }
        )
    return pd.DataFrame(rows)


def _std(values: np.ndarray) -> float:
    """標本標準偏差（ddof = 1）を返す．要素が 1 つなら nan．

    Args:
        values (np.ndarray): 形状 (n,)．

    Returns:
        float: 標本標準偏差．
    """
    return float(np.std(values, ddof=1)) if values.size >= 2 else float("nan")


def aggregate_mean_std(frame: pd.DataFrame) -> pd.DataFrame:
    """学習 seed 間の平均と標本標準偏差を求め，論文値との差を付ける．

    Args:
        frame (pd.DataFrame): `collect_rows` の結果．

    Returns:
        pd.DataFrame: method，eps ごとの平均，標準偏差，論文値，差．
    """
    records = []
    for (method, eps), group in frame.groupby(["method", "eps"], sort=True):
        values = group["hamming_rate"].to_numpy(dtype=float)
        repeat = group["eval_seed_difference"].to_numpy(dtype=float)
        records.append(
            {
                "method": method,
                "eps": float(eps),
                "n_seeds": int(values.size),
                "hamming_mean": float(values.mean()),
                "hamming_std": _std(values),
                "paper": paper_value(str(method), float(eps)),
                "paper_difference": float(values.mean()) - paper_value(str(method), float(eps)),
                "relative_difference": (float(values.mean()) - paper_value(str(method), float(eps)))
                / paper_value(str(method), float(eps)),
                "collapsed_bsc_hamming_mean": float(group["collapsed_bsc_hamming_rate"].mean()),
                "eval_seed_abs_difference_max": float(np.nanmax(np.abs(repeat))) if np.isfinite(repeat).any() else float("nan"),
            }
        )
    return pd.DataFrame(records)


def method_gap(summary: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """NECST と VAE+LDPC の差を，再現実装と論文の両方で並べる．

    Args:
        summary (pd.DataFrame): `aggregate_mean_std` の結果．
        frame (pd.DataFrame): `collect_rows` の結果．

    Returns:
        pd.DataFrame: ε ごとの差（NECST − VAE+LDPC）と seed 対ごとの差の標準偏差．
    """
    records = []
    for eps in NOISES:
        necst = summary[(summary["method"] == "NECST") & np.isclose(summary["eps"], eps)]
        vae = summary[(summary["method"] == "VAE_LDPC") & np.isclose(summary["eps"], eps)]
        if necst.empty or vae.empty:
            continue
        per_seed = []
        for seed in SEEDS:
            a = frame[(frame["method"] == "NECST") & np.isclose(frame["eps"], eps) & (frame["seed"] == seed)]
            b = frame[(frame["method"] == "VAE_LDPC") & np.isclose(frame["eps"], eps) & (frame["seed"] == seed)]
            if not a.empty and not b.empty:
                per_seed.append(float(a["hamming_rate"].iloc[0]) - float(b["hamming_rate"].iloc[0]))
        gap = float(necst["hamming_mean"].iloc[0]) - float(vae["hamming_mean"].iloc[0])
        paper_gap = paper_value("NECST", eps) - paper_value("VAE_LDPC", eps)
        records.append(
            {
                "eps": eps,
                "reproduced_gap": gap,
                "reproduced_gap_seed_std": _std(np.asarray(per_seed)),
                "n_seed_pairs": len(per_seed),
                "paper_gap": paper_gap,
                "gap_difference": gap - paper_gap,
                "necst_better_all_seeds": bool(per_seed) and all(value < 0 for value in per_seed),
            }
        )
    return pd.DataFrame(records)


def ldpc_summary(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """VAE+LDPC の検査方程式未成立率，情報ビット誤り率，反復回数を集計する．

    Args:
        frame (pd.DataFrame): `collect_rows` の結果．

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: seed ごとの表と，平均と標準偏差の表．
    """
    vae = frame[frame["method"] == "VAE_LDPC"].copy()
    columns = [
        "eps",
        "seed",
        "ldpc_n_blocks",
        "ldpc_n_invalid",
        "ldpc_check_fail_rate",
        "ldpc_info_bit_error_rate",
        "ldpc_codeword_bit_error_rate",
        "ldpc_mean_iterations",
        "ldpc_flip_rate",
        "ldpc_hamming_rate_valid_blocks",
        "ldpc_hamming_rate_invalid_blocks",
        "ldpc_check_fail_rate_eval_seed_b",
        "hamming_rate",
        "collapsed_bsc_hamming_rate",
    ]
    by_seed = vae[columns].sort_values(["eps", "seed"])
    records = []
    for eps, group in vae.groupby("eps", sort=True):
        record = {"eps": float(eps), "n_seeds": int(len(group))}
        for key in ("ldpc_check_fail_rate", "ldpc_info_bit_error_rate", "ldpc_mean_iterations", "ldpc_flip_rate"):
            values = group[key].to_numpy(dtype=float)
            record[key + "_mean"] = float(values.mean())
            record[key + "_std"] = _std(values)
        record["hamming_ldpc_mean"] = float(group["hamming_rate"].mean())
        record["hamming_collapsed_bsc_mean"] = float(group["collapsed_bsc_hamming_rate"].mean())
        records.append(record)
    return by_seed, pd.DataFrame(records)


def learning_stability(frame: pd.DataFrame) -> pd.DataFrame:
    """各 run の検証 BCE の推移から，発散や大きな揺れがないかを数値で残す．

    Args:
        frame (pd.DataFrame): `collect_rows` の結果．

    Returns:
        pd.DataFrame: 最小値，最終値，最終 50 epoch の標準偏差，非有限値の有無．
    """
    records = []
    for _, row in frame.iterrows():
        history = _read_json(ROOT / row["run_dir"] / "log.json")
        val = np.asarray(history.get("val_mean_bce", []), dtype=float)
        train = np.asarray(history.get("train_mean_bce", []), dtype=float)
        if val.size == 0:
            continue
        records.append(
            {
                "method": row["method"],
                "eps": row["eps"],
                "seed": row["seed"],
                "n_logged_epochs": int(val.size - 1),
                "val_bce_epoch0": float(val[0]),
                "val_bce_min": float(val.min()),
                "val_bce_argmin": int(val.argmin()),
                "val_bce_final": float(val[-1]),
                "val_bce_final_minus_min": float(val[-1] - val.min()),
                "val_bce_last50_std": float(val[-50:].std(ddof=1)) if val.size > 50 else float("nan"),
                "train_bce_final": float(train[-1]),
                "all_finite": bool(np.isfinite(val).all() and np.isfinite(train).all()),
            }
        )
    return pd.DataFrame(records)


def timing_table(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """学習時間，評価時間，計算資源を表にし，総計を求める．

    Args:
        frame (pd.DataFrame): `collect_rows` の結果．

    Returns:
        tuple[pd.DataFrame, dict]: run ごとの表と総計の辞書．
    """
    columns = [
        "method",
        "eps",
        "seed",
        "best_epoch",
        "train_sec_total",
        "sec_per_epoch_mean",
        "epoch_sec_mean_recorded",
        "test_eval_sec",
        "peak_vram_allocated_bytes",
        "peak_vram_reserved_bytes",
        "process_peak_rss_bytes",
        "n_resumes",
        "finished_at",
    ]
    table = frame[columns].copy()
    totals = {
        "n_models_completed": int(len(frame)),
        "train_sec_sum": float(frame["train_sec_total"].sum()),
        "test_eval_sec_sum": float(frame["test_eval_sec"].sum()),
        "train_plus_eval_sec_sum": float(frame["train_sec_total"].sum() + frame["test_eval_sec"].sum()),
        "sec_per_epoch_mean_by_method": frame.groupby("method")["sec_per_epoch_mean"].mean().to_dict(),
        "test_eval_sec_mean_by_method": frame.groupby("method")["test_eval_sec"].mean().to_dict(),
        "peak_vram_allocated_bytes_max": int(frame["peak_vram_allocated_bytes"].max()),
        "peak_vram_reserved_bytes_max": int(frame["peak_vram_reserved_bytes"].max()),
        "process_peak_rss_bytes_max": int(frame["process_peak_rss_bytes"].max()),
        "n_resumes_total": int(frame["n_resumes"].fillna(0).sum()),
    }
    return table, totals


def plot_figure3(summary: pd.DataFrame, out_path: Path) -> None:
    """再現結果（実線，3 seed 平均 ± SD の帯）と原論文の値（破線）を重ねる．

    Args:
        summary (pd.DataFrame): `aggregate_mean_std` の結果．
        out_path (Path): PNG の保存先．

    Returns:
        None
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    for method in METHODS:
        ax.plot(
            PAPER_EPS,
            PAPER[method],
            linestyle="--",
            marker="x",
            color=COLORS[method],
            alpha=0.8,
            label=f"Paper {LABELS[method]}",
        )
        part = summary[summary["method"] == method].sort_values("eps")
        if part.empty:
            continue
        x = part["eps"].to_numpy()
        y = part["hamming_mean"].to_numpy()
        std = np.nan_to_num(part["hamming_std"].to_numpy(), nan=0.0)
        ax.fill_between(x, y - std, y + std, color=COLORS[method], alpha=0.2, linewidth=0)
        ax.plot(x, y, linestyle="-", marker=MARKERS[method], color=COLORS[method], label=f"Reproduced {LABELS[method]} (mean ± SD)")
    ax.set_xticks(PAPER_EPS)
    ax.set_xlim(-0.02, 0.52)
    ax.set_xlabel("Channel noise level (ε)")
    ax.set_ylabel("Reconstruction error")
    ax.set_title("Binary Omniglot, 200 bits")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _histories(frame: pd.DataFrame, key: str) -> dict[tuple[str, float], np.ndarray]:
    """method と ε ごとに，seed の学習曲線を積み重ねる．

    Args:
        frame (pd.DataFrame): `collect_rows` の結果．
        key (str): `log.json` の系列名．

    Returns:
        dict[tuple[str, float], np.ndarray]: 値は形状 (n_seeds, n_epochs + 1)．
    """
    grouped: dict[tuple[str, float], list[np.ndarray]] = {}
    for _, row in frame.iterrows():
        history = _read_json(ROOT / row["run_dir"] / "log.json")
        grouped.setdefault((row["method"], float(row["eps"])), []).append(np.asarray(history[key], dtype=float))
    out = {}
    for group_key, curves in grouped.items():
        length = min(curve.size for curve in curves)
        out[group_key] = np.stack([curve[:length] for curve in curves])
    return out


def plot_learning_curves(frame: pd.DataFrame, out_path: Path) -> None:
    """ε ごとの検証 BCE を，3 seed の平均と標準偏差で描く．

    Args:
        frame (pd.DataFrame): `collect_rows` の結果．
        out_path (Path): PNG の保存先．

    Returns:
        None
    """
    stacks = _histories(frame, "val_mean_bce")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    for ax, method in zip(axes, METHODS):
        for index, eps in enumerate(NOISES):
            stack = stacks.get((method, eps))
            if stack is None:
                continue
            epochs = np.arange(stack.shape[1])
            mean = stack.mean(axis=0)
            std = np.std(stack, axis=0, ddof=1) if stack.shape[0] >= 2 else np.zeros_like(mean)
            color = plt.cm.viridis(index / max(len(NOISES) - 1, 1))
            ax.plot(epochs, mean, color=color, label=f"ε={eps:.1f} (n={stack.shape[0]})")
            ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.2, linewidth=0)
        ax.set_title(LABELS[method])
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Validation mean BCE (per pixel)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_reconstructions(frame: pd.DataFrame, out_path: Path, seed: int = 0) -> None:
    """固定規則で選んだテスト画像について，原画像と各 ε の NECST，VAE+LDPC の再構成を並べる．

    Args:
        frame (pd.DataFrame): `collect_rows` の結果．
        out_path (Path): PNG の保存先．
        seed (int): 表示する学習 seed．

    Returns:
        None
    """
    previews = {}
    meta = None
    for method, eps in itertools.product(METHODS, NOISES):
        path = run_dir(method, eps, seed) / "preview.npz"
        if path.is_file():
            with np.load(path) as handle:
                previews[(method, eps)] = {key: handle[key] for key in handle.files}
                meta = previews[(method, eps)]
    if meta is None:
        return
    rows = [("Original", meta["original"])]
    for method, eps in itertools.product(METHODS, NOISES):
        if (method, eps) in previews:
            rows.append((f"{LABELS[method]} ε={eps:.1f}", previews[(method, eps)]["recon"]))
    n_cols = meta["original"].shape[0]
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(n_cols * 0.9, len(rows) * 0.9 + 0.4), squeeze=False)
    for row, (name, images) in enumerate(rows):
        for col in range(n_cols):
            ax = axes[row, col]
            ax.imshow(to_display(images[col]), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"a{int(meta['alphabet'][col])} c{int(meta['char'][col])}", fontsize=6)
        axes[row, 0].set_ylabel(name, fontsize=6, rotation=0, ha="right", va="center")
    fig.suptitle(f"Test images (index = linspace(0, 8069, {n_cols})), seed {seed}", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_ldpc(ldpc_mean: pd.DataFrame, out_path: Path) -> None:
    """ε ごとの検査方程式未成立率と，LDPC 復号後の情報ビット誤り率を描く．

    Args:
        ldpc_mean (pd.DataFrame): `ldpc_summary` の平均と標準偏差の表．
        out_path (Path): PNG の保存先．

    Returns:
        None
    """
    if ldpc_mean.empty:
        return
    fig, ax = plt.subplots(figsize=(5, 5))
    x = ldpc_mean["eps"].to_numpy()
    series = (
        ("ldpc_check_fail_rate", "Parity-check failure rate (blocks)", "C3", "o"),
        ("ldpc_info_bit_error_rate", "Info-bit error rate after BP", "C2", "s"),
        ("ldpc_flip_rate", "BSC flip rate (transmitted bits)", "0.5", "^"),
    )
    for key, label, color, marker in series:
        y = ldpc_mean[key + "_mean"].to_numpy()
        std = np.nan_to_num(ldpc_mean[key + "_std"].to_numpy(), nan=0.0)
        ax.plot(x, y, marker=marker, color=color, label=label)
        ax.fill_between(x, y - std, y + std, color=color, alpha=0.2, linewidth=0)
    ax.set_xticks(PAPER_EPS)
    ax.set_xlabel("Channel noise level (ε)")
    ax.set_ylabel("Rate")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("Rate-1/2 LDPC (200, 100), BP max 50 iterations")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_phase2_curves(frame: pd.DataFrame, out_path: Path) -> None:
    """ε = 0.1，seed 0 の 2 モデルの学習 BCE と検証 BCE を描く．

    Args:
        frame (pd.DataFrame): `collect_rows` の結果．
        out_path (Path): PNG の保存先．

    Returns:
        None
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    for method in METHODS:
        history = _read_json(run_dir(method, 0.1, 0) / "log.json")
        if not history:
            continue
        epochs = np.arange(len(history["val_mean_bce"]))
        ax.plot(epochs, history["train_mean_bce"], color=COLORS[method], linestyle="--", label=f"{LABELS[method]} train")
        ax.plot(epochs, history["val_mean_bce"], color=COLORS[method], linestyle="-", label=f"{LABELS[method]} validation")
        timing = _read_json(run_dir(method, 0.1, 0) / "timing.json")
        if timing.get("best_epoch"):
            ax.axvline(timing["best_epoch"], color=COLORS[method], linestyle=":", alpha=0.6)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean BCE (per pixel)")
    ax.set_title("ε = 0.1, seed 0 (dotted: best epoch)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_phase2(frame: pd.DataFrame) -> None:
    """Phase 2（ε = 0.1，seed 0）の結果と残りの学習時間の見積もりを保存する．

    Args:
        frame (pd.DataFrame): `collect_rows` の結果．

    Returns:
        None
    """
    part = frame[np.isclose(frame["eps"], 0.1) & (frame["seed"] == 0)]
    if part.empty:
        return
    PHASE2_DIR.mkdir(parents=True, exist_ok=True)
    part.to_csv(PHASE2_DIR / "phase2_results.csv", index=False)
    plot_phase2_curves(frame, PHASE2_DIR / "learning_curves_eps0.1_seed0.png")
    per_model = {row["method"]: float(row["train_sec_total"]) + float(row["test_eval_sec"]) for _, row in part.iterrows()}
    if len(per_model) == 2:
        estimate = 17 * per_model["NECST"] + 17 * per_model["VAE_LDPC"]
        with (PHASE2_DIR / "remaining_estimate.json").open("w") as handle:
            json.dump(
                {
                    "per_model_sec": per_model,
                    "remaining_models": {"NECST": 17, "VAE_LDPC": 17},
                    "remaining_sec_estimate": estimate,
                    "remaining_hours_estimate": estimate / 3600.0,
                },
                handle,
                indent=4,
            )


def save_condition_mapping(out_path: Path = OUTPUT_ROOT / "condition_mapping.csv") -> None:
    """`correspondence.md` の表を 1 つの CSV にまとめる．

    Args:
        out_path (Path): CSV の保存先．

    Returns:
        None
    """
    source = Path(__file__).resolve().parent / "correspondence.md"
    rows = []
    section = ""
    for line in source.read_text().splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
            continue
        if not line.startswith("|") or line.startswith("| :") or line.startswith("| 項目"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) == 5:
            rows.append({"区分の章": section, "項目": cells[0], "原論文": cells[1], "公式実装": cells[2], "本実装": cells[3], "区分": cells[4]})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)


def main() -> None:
    """全 run を集計し，CSV と PNG を保存する．

    Returns:
        None
    """
    save_condition_mapping()
    frame = collect_rows()
    if frame.empty:
        print("結果がまだありません")
        return
    save_phase2(frame)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(FIG_DIR / "eval_by_seed.csv", index=False)
    summary = aggregate_mean_std(frame)
    summary.to_csv(FIG_DIR / "eval_mean_std.csv", index=False)
    method_gap(summary, frame).to_csv(FIG_DIR / "method_gap.csv", index=False)
    by_seed, ldpc_mean = ldpc_summary(frame)
    by_seed.to_csv(FIG_DIR / "ldpc_by_seed.csv", index=False)
    ldpc_mean.to_csv(FIG_DIR / "ldpc_mean_std.csv", index=False)
    learning_stability(frame).to_csv(FIG_DIR / "learning_stability.csv", index=False)
    table, totals = timing_table(frame)
    table.to_csv(FIG_DIR / "timing_resources.csv", index=False)
    with (FIG_DIR / "timing_totals.json").open("w") as handle:
        json.dump(totals, handle, indent=4)
    plot_figure3(summary, FIG_DIR / "figure3_left_omniglot.png")
    plot_learning_curves(frame, FIG_DIR / "learning_curves_val_bce.png")
    plot_reconstructions(frame, FIG_DIR / "reconstructions.png")
    plot_ldpc(ldpc_mean, FIG_DIR / "ldpc_performance.png")
    print(summary.to_string(index=False))
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
