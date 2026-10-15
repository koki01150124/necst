"""ex002 デコード時間結果の集計と可視化（論文 Figure 3 Right 形式）．"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "outputs" / "ex002_omniglot_decode_timing"

# 論文 Figure 3 (Right) の系列
SERIES = [
    ("LDPC_BP", "LDPC", "C0", "o"),
    ("NECST_CPU", "CPU", "C1", "o"),
    ("NECST_GPU", "GPU", "C2", "o"),
]

# 論文図の主条件（バッチあり）
PRIMARY_BATCH = 100


def collect_timings(output_root: Path = OUTPUT_ROOT) -> pd.DataFrame:
    """outputs 配下の timing.json を収集する．

    Args:
        output_root (Path): 実験出力ルート．

    Returns:
        pd.DataFrame: method, batch_size, noise, mean_s 等の表．
    """
    rows: list[dict] = []
    for timing_path in sorted(output_root.glob("*/*/*/timing.json")):
        with open(timing_path, encoding="utf-8") as f:
            data = json.load(f)
        config_path = timing_path.parent / "config.json"
        config: dict = {}
        if config_path.is_file():
            with open(config_path, encoding="utf-8") as f:
                config = json.load(f)
        noise = data.get("bsc_noise", config.get("bsc_noise"))
        hp_dir = timing_path.parents[1].name
        if noise is None or "noise" not in hp_dir:
            # 旧形式（noise 無し）はスキップし，ノイズスイープ結果のみ使う
            continue
        rows.append(
            {
                "method": data.get("method", timing_path.parents[2].name),
                "batch_size": int(data.get("batch_size", config.get("batch_size", -1))),
                "noise": float(noise),
                "device": data.get("device", ""),
                "mean_ms": float(data["mean_ms"]),
                "std_ms": float(data["std_ms"]),
                "mean_s": float(data["mean_s"]),
                "std_s": float(data["std_s"]),
                "n_bits": int(data.get("n_bits", config.get("n_bits", 200))),
                "path": str(timing_path),
            }
        )
    return pd.DataFrame(rows)


def plot_figure3_right(
    df: pd.DataFrame,
    save_path: Path,
    batch_size: int = PRIMARY_BATCH,
) -> None:
    """論文 Figure 3（右）と同形式の折れ線グラフを保存する．

    Args:
        df (pd.DataFrame): collect_timings の結果．
        save_path (Path): 画像保存先．
        batch_size (int): 用いるバッチサイズ．既定は100．

    Returns:
        None
    """
    sub = df[df["batch_size"] == batch_size].copy()
    if sub.empty:
        raise RuntimeError(f"batch_size={batch_size} の結果がありません．")

    fig, ax = plt.subplots(figsize=(5, 5))
    for method, label, color, marker in SERIES:
        mdf = (
            sub[sub["method"] == method]
            .groupby("noise", as_index=False)["mean_s"]
            .mean()
            .sort_values("noise")
        )
        if mdf.empty:
            continue
        # 論文 Figure 3 (Right): LDPC / CPU / GPU の折れ線（対数縦軸）
        ax.plot(
            mdf["noise"].to_numpy(),
            mdf["mean_s"].to_numpy(),
            color=color,
            marker=marker,
            linestyle="-",
            label=label,
            linewidth=1.5,
            markersize=6,
        )

    ax.set_yscale("log")
    ax.set_xlabel("Channel noise level")
    ax.set_ylabel("Time (s)")
    ax.set_xlim(-0.02, 0.52)
    ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.legend(loc="upper left", frameon=True)
    ax.grid(True, which="major", axis="both", alpha=0.3)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_decode_times_by_batch(
    df: pd.DataFrame,
    save_path: Path,
) -> None:
    """バッチ別の補助棒グラフを保存する．

    Args:
        df (pd.DataFrame): collect_timings の結果．
        save_path (Path): 保存先．

    Returns:
        None
    """
    if df.empty:
        return
    # 代表ノイズ 0.1 でバッチ比較
    sub = df[np.isclose(df["noise"], 0.1)]
    if sub.empty:
        sub = df
    methods = [m for m, _, _, _ in SERIES if m in set(sub["method"])]
    batch_sizes = sorted(sub["batch_size"].unique().tolist())
    x = np.arange(len(batch_sizes), dtype=np.float64)
    width = 0.8 / max(len(methods), 1)

    fig, ax = plt.subplots(figsize=(5, 5))
    for i, method in enumerate(methods):
        label = next(lab for m, lab, _, _ in SERIES if m == method)
        means = []
        stds = []
        for bs in batch_sizes:
            row = sub[(sub["method"] == method) & (sub["batch_size"] == bs)]
            if row.empty:
                means.append(np.nan)
                stds.append(0.0)
            else:
                means.append(float(row["mean_ms"].iloc[0]))
                stds.append(float(row["std_ms"].iloc[0]))
        ax.bar(
            x + (i - (len(methods) - 1) / 2) * width,
            means,
            width=width,
            yerr=stds,
            capsize=3,
            label=label,
        )
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"batch={b}" for b in batch_sizes])
    ax.set_ylabel("Decode time [ms]")
    ax.set_xlabel("Batch size (ε=0.1)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", axis="y", alpha=0.3)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """集計 CSV と論文形式の図を outputs に保存する．"""
    df = collect_timings()
    if df.empty:
        print("No timing results with noise levels found.")
        return
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_ROOT / "summary_decode_times.csv"
    df.sort_values(["batch_size", "method", "noise"]).to_csv(csv_path, index=False)

    # 論文 Figure 3 (Right) 本体
    plot_figure3_right(
        df,
        OUTPUT_ROOT / "figure3_right_decode_time.png",
        batch_size=PRIMARY_BATCH,
    )
    # batch=1 版も保存
    if 1 in set(df["batch_size"]):
        plot_figure3_right(
            df,
            OUTPUT_ROOT / "figure3_right_decode_time_batch1.png",
            batch_size=1,
        )
    plot_decode_times_by_batch(df, OUTPUT_ROOT / "decode_time_by_batch.png")

    print(df.sort_values(["batch_size", "method", "noise"]).to_string(index=False))
    print(f"Saved: {csv_path}")
    print(f"Saved: {OUTPUT_ROOT / 'figure3_right_decode_time.png'}")


if __name__ == "__main__":
    main()
