#!/usr/bin/env python3
"""outputs/ を走査して NECST 実験結果を可視化するスクリプト．"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "outputs" / "ex001_binary_mnist_necst"
METHODS = ["NECST"]
METRIC_KEYS = ["mean_bce", "mean_l1", "ber"]
PAPER_NECST = {0.0: 0.039, 0.1: 0.052, 0.2: 0.066, 0.3: 0.091, 0.4: 0.125, 0.5: 0.131}
PAPER_VAE_LDPC = {0.0: 0.047, 0.1: 0.064, 0.2: 0.094, 0.3: 0.120, 0.4: 0.144, 0.5: 0.150}


def parse_noise(hp_name: str) -> float | None:
    """ハイパーパラメータディレクトリ名からノイズ ε を抽出する．

    Args:
        hp_name (str): 例 ``noise0.1_bits100_...``．

    Returns:
        float | None: 抽出したノイズ．失敗時は None．
    """
    m = re.search(r"noise([0-9.]+)_", hp_name)
    return float(m.group(1)) if m else None


def collect_results(exp_dir: Path) -> pd.DataFrame:
    """実験結果を DataFrame にまとめる．

    Args:
        exp_dir (Path): 実験出力ルート．

    Returns:
        pd.DataFrame: method/noise/seed/指標を持つ表．
    """
    rows = []
    if not exp_dir.exists():
        return pd.DataFrame()
    for method_dir in sorted(exp_dir.iterdir()):
        if not method_dir.is_dir() or method_dir.name.startswith("_"):
            continue
        if METHODS and method_dir.name not in METHODS:
            continue
        for hp_dir in sorted(method_dir.iterdir()):
            if not hp_dir.is_dir():
                continue
            noise = parse_noise(hp_dir.name)
            for seed_dir in sorted(hp_dir.iterdir()):
                if not seed_dir.is_dir():
                    continue
                test_path = seed_dir / "test_metrics.json"
                if not test_path.exists():
                    continue
                test_metrics = json.loads(test_path.read_text())
                row = {
                    "method": method_dir.name,
                    "hp": hp_dir.name,
                    "noise": noise,
                    "seed": int(seed_dir.name),
                }
                for key in METRIC_KEYS:
                    row[f"test_{key}"] = test_metrics.get(key)
                log_path = seed_dir / "log.json"
                if log_path.exists():
                    log = json.loads(log_path.read_text())
                    for key in ["val_mean_bce", "val_mean_l1", "val_ber"]:
                        if key in log and log[key]:
                            row[f"best_{key}"] = min(log[key])
                rows.append(row)
    return pd.DataFrame(rows)


def plot_errorbar(
    df: pd.DataFrame,
    value_col: str,
    ylabel: str,
    out_name: str,
    paper_as: str | None = None,
) -> None:
    """ノイズ対指標の誤差付き折れ線を保存する．

    Args:
        df (pd.DataFrame): 結果表．
        value_col (str): プロットする列名．
        ylabel (str): y軸ラベル．
        out_name (str): 保存ファイル名．
        paper_as (str | None): 論文値を重ねる場合の系列名．
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    for method, sub in df.groupby("method"):
        stats = (
            sub.groupby("noise")[value_col]
            .agg(["mean", "std"])
            .reset_index()
            .sort_values("noise")
        )
        ax.errorbar(
            stats["noise"],
            stats["mean"],
            yerr=stats["std"].fillna(0.0),
            marker="o",
            capsize=3,
            label=f"{method} (ours)",
        )
    if paper_as is not None:
        xs = sorted(PAPER_NECST.keys())
        ax.plot(xs, [PAPER_NECST[x] for x in xs], "s--", label="NECST (paper Fig.3)")
        ax.plot(xs, [PAPER_VAE_LDPC[x] for x in xs], "^--", label="VAE+LDPC (paper)")
    ax.set_xlabel("BSC noise ε")
    ax.set_ylabel(ylabel)
    ax.set_title(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path = EXP_DIR / out_name
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved: {out_path}")


def plot_learning_curves(df: pd.DataFrame) -> None:
    """各ノイズの検証BCE学習曲線を描画する．

    Args:
        df (pd.DataFrame): 結果表．
    """
    noises = sorted(df["noise"].dropna().unique())
    fig, axes = plt.subplots(2, 3, figsize=(9, 6), sharex=True)
    for ax, noise in zip(axes.ravel(), noises):
        sub = df[(df["noise"] == noise) & (df["method"] == "NECST")]
        for _, row in sub.iterrows():
            seed_dir = EXP_DIR / row["method"] / row["hp"] / str(row["seed"])
            log = json.loads((seed_dir / "log.json").read_text())
            ax.plot(log["val_mean_bce"], label=f"seed {row['seed']}", alpha=0.85)
        ax.set_title(f"ε={noise}")
        ax.set_xlabel("epoch")
        ax.set_ylabel("val mean BCE")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    out_path = EXP_DIR / "learning_curves_val_bce.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved: {out_path}")


def main() -> None:
    """可視化のエントリポイント．"""
    df = collect_results(EXP_DIR)
    if df.empty:
        print("結果がありません．")
        return
    print(df)
    if "test_ber" in df.columns and df["test_ber"].notna().any():
        plot_errorbar(df, "test_ber", "Test BER (Hamming)", "distortion_ber_vs_noise.png", paper_as="ber")
    plot_errorbar(df, "test_mean_bce", "Test mean BCE", "distortion_bce_vs_noise.png", paper_as=None)
    plot_errorbar(df, "test_mean_l1", "Test mean L1", "distortion_l1_vs_noise.png", paper_as=None)
    plot_learning_curves(df)
    summary = (
        df.groupby(["method", "noise"])
        .agg(
            **{
                f"{c}_mean": (c, "mean")
                for c in df.columns
                if c.startswith("test_")
            },
            **{
                f"{c}_std": (c, "std")
                for c in df.columns
                if c.startswith("test_")
            },
            n=("seed", "count"),
        )
        .reset_index()
        .sort_values(["method", "noise"])
    )
    summary_path = EXP_DIR / "summary_by_noise.csv"
    summary.to_csv(summary_path, index=False)
    print(summary)
    print(f"saved: {summary_path}")


if __name__ == "__main__":
    main()
