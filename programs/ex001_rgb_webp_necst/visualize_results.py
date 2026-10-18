"""Figure 2 形式の可視化（論文曲線 + 再現 mean±std の重ね描き）．"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from paper_figure2 import (  # noqa: E402
    PAPER_FIGURE2_YLIM,
    paper_curve,
)
from train import DATASET_DEFAULTS, OUTPUT_ROOT  # noqa: E402

plt.rcParams["font.size"] = 11

# 可視化対象（必要に応じて絞り込み可能）
DATASETS_TO_PLOT: list[str] = ["cifar10", "celeba", "svhn"]


def collect_necst_metrics() -> pd.DataFrame:
    """outputs 配下の test_metrics / config を集計する．

    Returns:
        pd.DataFrame: dataset, noise, seed, mean_l2_sum 等．
    """
    rows: list[dict] = []
    if not OUTPUT_ROOT.exists():
        return pd.DataFrame(rows)
    for metrics_path in OUTPUT_ROOT.rglob("test_metrics.json"):
        run_dir = metrics_path.parent
        config_path = run_dir / "config.json"
        if not config_path.exists():
            continue
        with open(config_path) as f:
            cfg = json.load(f)
        with open(metrics_path) as f:
            met = json.load(f)
        rows.append(
            {
                "dataset": cfg.get("dataset"),
                "noise": float(cfg.get("noise")),
                "seed": int(cfg.get("seed", run_dir.name)),
                "n_bits": int(cfg.get("n_bits")),
                "mean_l2_sum": float(met.get("mean_l2_sum", np.nan)),
                "mean_mse": float(met.get("mean_mse", np.nan)),
                "mean_l1": float(met.get("mean_l1", np.nan)),
                "path": str(run_dir),
            }
        )
    return pd.DataFrame(rows)


def collect_webp_summary() -> pd.DataFrame:
    """webp_bits.json を seed 単位で集計する．

    Returns:
        pd.DataFrame: WebP比較結果（seed ごと）．
    """
    rows: list[dict] = []
    for path in OUTPUT_ROOT.rglob("webp_bits.json"):
        with open(path) as f:
            rows.append(json.load(f))
    summary = OUTPUT_ROOT / "webp_summary.json"
    if summary.exists() and not rows:
        with open(summary) as f:
            loaded = json.load(f)
            if isinstance(loaded, list):
                rows = loaded
    return pd.DataFrame(rows)


def aggregate_webp_mean_std(df_webp: pd.DataFrame) -> pd.DataFrame:
    """同一 (dataset, noise) について seed 間の mean±std を計算する．

    Args:
        df_webp (pd.DataFrame): seed 単位の WebP 結果．

    Returns:
        pd.DataFrame: dataset, noise, mean/std of additional_bits_vs_m 等．
    """
    if df_webp.empty:
        return df_webp
    metric_cols = [
        "additional_bits_vs_m",
        "std_additional_bits_vs_m",
        "mean_ideal_channel_bits",
        "mean_necst_l2_sum",
        "mean_webp_payload_bits",
    ]
    present = [c for c in metric_cols if c in df_webp.columns]
    rows: list[dict] = []
    for (dataset, noise), g in df_webp.groupby(["dataset", "noise"]):
        row: dict = {"dataset": dataset, "noise": float(noise)}
        for col in present:
            vals = pd.to_numeric(g[col], errors="coerce")
            # ε=0.5 の inf は std 計算から除外
            finite = vals[np.isfinite(vals)]
            row[f"{col}_mean"] = float(finite.mean()) if len(finite) else float("nan")
            row[f"{col}_std"] = float(finite.std(ddof=0)) if len(finite) else 0.0
            row[f"{col}_count"] = int(len(finite))
        if "n_bits_m" in g.columns:
            row["n_bits_m"] = int(g["n_bits_m"].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["dataset", "noise"]).reset_index(drop=True)


def _overlay_ylim(dataset: str, sub: pd.DataFrame) -> float:
    """論文上限と再現値の大きい方に余白を足した縦軸上限を返す．

    Args:
        dataset (str): データセット名．
        sub (pd.DataFrame): 当該データセットの mean 集計．

    Returns:
        float: y 軸上限．
    """
    paper_top = float(PAPER_FIGURE2_YLIM.get(dataset, 0.0))
    data_top = 0.0
    if not sub.empty and "additional_bits_vs_m_mean" in sub.columns:
        vals = pd.to_numeric(sub["additional_bits_vs_m_mean"], errors="coerce").to_numpy(dtype=float)
        finite = vals[np.isfinite(vals)]
        if len(finite):
            data_top = float(np.max(finite))
    return max(paper_top, data_top, 1.0) * 1.08


def plot_figure2_overlay(df_webp: pd.DataFrame, out_dir: Path) -> None:
    """論文 Figure 2 曲線と再現 mean±std を同一グラフに重ね描きする．

    Args:
        df_webp (pd.DataFrame): seed 単位の WebP 比較結果．
        out_dir (Path): 出力ディレクトリ．
    """
    agg = aggregate_webp_mean_std(df_webp) if not df_webp.empty else pd.DataFrame()
    if df_webp.empty:
        print("WebP結果が未揃いのため論文曲線のみ描画")

    for dataset in DATASETS_TO_PLOT:
        sub = agg[agg["dataset"] == dataset].sort_values("noise") if not agg.empty else pd.DataFrame()
        fig, ax = plt.subplots(figsize=(5, 5))

        # 1) 論文参照曲線
        try:
            p_noise, p_bits = paper_curve(dataset)
            ax.plot(
                p_noise,
                p_bits,
                marker="o",
                color="C0",
                linestyle="-",
                linewidth=2,
                label="Paper (Fig. 2)",
                zorder=3,
            )
        except KeyError:
            pass

        # 2) 再現 mean ± SD（薄いエラーバンド）
        if not sub.empty and "additional_bits_vs_m_mean" in sub.columns:
            y = sub["additional_bits_vs_m_mean"].to_numpy(dtype=float)
            if "std_additional_bits_vs_m_mean" in sub.columns:
                yerr = sub["std_additional_bits_vs_m_mean"].fillna(0.0).to_numpy(dtype=float)
            else:
                yerr = sub["additional_bits_vs_m_std"].fillna(0.0).to_numpy(dtype=float)
            mask = np.isfinite(y)
            x = sub.loc[mask, "noise"].to_numpy(dtype=float)
            y = y[mask]
            yerr = np.nan_to_num(yerr[mask], nan=0.0)
            ax.fill_between(
                x,
                y - yerr,
                y + yerr,
                color="C3",
                alpha=0.22,
                linewidth=0,
                label="Reproduction (mean±SD)",
                zorder=2,
            )
            ax.plot(
                x,
                y,
                marker="s",
                color="C3",
                linestyle="--",
                linewidth=1.5,
                zorder=4,
            )

        m = DATASET_DEFAULTS.get(dataset, {}).get("n_bits", "?")
        ax.set_xlabel("Channel noise")
        ax.set_ylabel(f"# Bits > NECST (m={m})")
        ax.set_title(f"Figure 2: {dataset}")
        ax.set_ylim(0, _overlay_ylim(dataset, sub))
        ax.set_xlim(-0.02, 0.42)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
        fig.tight_layout()
        out_path = out_dir / f"figure2_overlay_{dataset}.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"saved: {out_path}")

    # 3パネル結合（論文 Figure 2 形式）
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, dataset in zip(axes, DATASETS_TO_PLOT):
        sub = agg[agg["dataset"] == dataset].sort_values("noise") if not agg.empty else pd.DataFrame()
        try:
            p_noise, p_bits = paper_curve(dataset)
            ax.plot(p_noise, p_bits, marker="o", color="C0", label="Paper")
        except KeyError:
            pass
        if not sub.empty and "additional_bits_vs_m_mean" in sub.columns:
            y = sub["additional_bits_vs_m_mean"].to_numpy(dtype=float)
            if "std_additional_bits_vs_m_mean" in sub.columns:
                yerr = sub["std_additional_bits_vs_m_mean"].fillna(0.0).to_numpy(dtype=float)
            else:
                yerr = sub["additional_bits_vs_m_std"].fillna(0.0).to_numpy(dtype=float)
            mask = np.isfinite(y)
            x = sub.loc[mask, "noise"].to_numpy(dtype=float)
            y = y[mask]
            yerr = np.nan_to_num(yerr[mask], nan=0.0)
            ax.fill_between(x, y - yerr, y + yerr, color="C3", alpha=0.22, linewidth=0, zorder=2)
            ax.plot(x, y, marker="s", color="C3", linestyle="--", label="Repro mean±SD", zorder=4)
        m = DATASET_DEFAULTS.get(dataset, {}).get("n_bits", "?")
        ax.set_xlabel("Channel noise")
        ax.set_ylabel(f"# Bits > NECST (m={m})")
        ax.set_title(f"({chr(97 + DATASETS_TO_PLOT.index(dataset))}) {dataset.upper() if dataset!='cifar10' else 'CIFAR10'}")
        ax.set_ylim(0, _overlay_ylim(dataset, sub))
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    tri_path = out_dir / "figure2_overlay_all.png"
    fig.savefig(tri_path, dpi=150)
    plt.close(fig)
    print(f"saved: {tri_path}")


def plot_necst_distortion(df: pd.DataFrame, out_dir: Path) -> None:
    """NECSTの再構成歪み vs ノイズを mean±std で描画する．

    Args:
        df (pd.DataFrame): NECSTメトリクス．
        out_dir (Path): 出力ディレクトリ．
    """
    if df.empty:
        return
    for dataset, sub in df.groupby("dataset"):
        agg = sub.groupby("noise")["mean_l2_sum"].agg(["mean", "std", "count"]).reset_index()
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.errorbar(
            agg["noise"],
            agg["mean"],
            yerr=agg["std"].fillna(0.0),
            marker="o",
            capsize=3,
            color="C3",
            label=f"Reproduction (n={int(agg['count'].max())})",
        )
        ax.set_xlabel("Channel noise level")
        ax.set_ylabel("Mean L2 sum distortion")
        ax.set_title(f"NECST distortion: {dataset}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        out_path = out_dir / f"necst_distortion_{dataset}.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"saved: {out_path}")


def plot_learning_curves(out_dir: Path, max_runs: int = 12) -> None:
    """代表的な学習曲線を描画する．

    Args:
        out_dir (Path): 出力ディレクトリ．
        max_runs (int): 描画する最大ラン数．
    """
    logs = sorted(OUTPUT_ROOT.rglob("log.json"))[:max_runs]
    if not logs:
        return
    fig, ax = plt.subplots(figsize=(5, 5))
    for log_path in logs:
        with open(log_path) as f:
            hist = json.load(f)
        val = hist.get("val_mean_l2_sum", [])
        if not val:
            continue
        cfg_path = log_path.parent / "config.json"
        label = log_path.parent.parent.name
        if cfg_path.exists():
            with open(cfg_path) as f:
                cfg = json.load(f)
            label = f"{cfg.get('dataset')}-ε{cfg.get('noise')}"
        ax.plot(val, label=label, alpha=0.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Val mean L2 sum")
    ax.set_title("Learning curves (subset)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    out_path = out_dir / "learning_curves_val_l2.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved: {out_path}")


def main() -> None:
    """可視化を実行し，outputs に保存する．"""
    out_dir = OUTPUT_ROOT
    out_dir.mkdir(parents=True, exist_ok=True)

    df_necst = collect_necst_metrics()
    if not df_necst.empty:
        csv_path = out_dir / "necst_summary.csv"
        df_necst.sort_values(["dataset", "noise", "seed"]).to_csv(csv_path, index=False)
        print(f"saved: {csv_path}")
        plot_necst_distortion(df_necst, out_dir)

    df_webp = collect_webp_summary()
    if not df_webp.empty:
        csv_path = out_dir / "webp_summary.csv"
        df_webp.sort_values(["dataset", "noise", "seed"] if "seed" in df_webp.columns else ["dataset", "noise"]).to_csv(
            csv_path, index=False
        )
        print(f"saved: {csv_path}")
        agg = aggregate_webp_mean_std(df_webp)
        agg_path = out_dir / "webp_summary_mean_std.csv"
        agg.to_csv(agg_path, index=False)
        print(f"saved: {agg_path}")

    # WebP が空でも論文曲線は描画する
    plot_figure2_overlay(df_webp, out_dir)
    plot_learning_curves(out_dir)
    print("datasets defaults:", DATASET_DEFAULTS)


if __name__ == "__main__":
    main()
