"""復号時間の計測結果を CSV と PNG にまとめる．

主図は Figure 3（右）と同じ形式で，横軸が ε，縦軸が対数の時間，系列が LDPC，CPU，GPU である．
論文図の値は PDF の画素位置から読んだ概算値であり，再現値とは別の線で描く．
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "outputs" / "ex004_omniglot_decode_time"

NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
PAPER_DIGITIZED = {
    "LDPC": [3.34e-4, 1.16e-2, 1.13e-2, 1.17e-2, 1.18e-2, 7.95e-3],
    "CPU": [2.18e-4, 2.15e-4, 2.18e-4, 2.11e-4, 2.18e-4, 2.18e-4],
    "GPU": [1.33e-5, 2.79e-5, 2.03e-5, 2.81e-5, 2.77e-5, 2.73e-5],
}
MAIN_SERIES = {"LDPC": "LDPC_EARLY50", "CPU": "NECST_CPU", "GPU": "NECST_GPU"}
COLORS = {"LDPC": "C0", "CPU": "C1", "GPU": "C2"}

# 比較したい手法をここで選ぶ．名前は timing.json の method と同じ
SELECTED_METHODS = [
    "LDPC_EARLY50",
    "LDPC_FIXED50",
    "NECST_CPU",
    "NECST_CPU_1T",
    "NECST_GPU",
    "NECST_GPU_TRANSFER",
    "NECST_GPU_DET",
    "NECST_GPU_TRANSFER_DET",
]


def collect(phase: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """timing.json を読み，測定回ごとの表と条件ごとの表を作る．

    Args:
        phase (int): 1 または 2．

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: 測定回ごと，条件ごとの表．
    """
    root = OUTPUT_ROOT / "phase1" if phase == 1 else OUTPUT_ROOT
    runs = []
    conditions = []
    for path in sorted(root.glob("*/bs*_eps*/0/timing.json")):
        data = json.loads(path.read_text())
        n_blocks = int(data["n_blocks_per_run"])
        n_calls = int(data["n_calls_per_run"])
        totals = np.asarray([run["total_ns"] for run in data["runs"]], dtype=np.float64) * 1e-9
        for run in data["runs"]:
            total = float(run["total_ns"]) * 1e-9
            runs.append(
                {
                    "phase": phase,
                    "method": data["method"],
                    "eps": float(data["eps"]),
                    "batch_size": int(data["batch_size"]),
                    "run": int(run["run"]),
                    "n_blocks": n_blocks,
                    "n_calls": n_calls,
                    "total_s": total,
                    "per_block_s": total / n_blocks,
                    "per_call_s": total / n_calls,
                    "mean_iterations": run.get("mean_iterations"),
                    "valid_rate": run.get("valid_rate"),
                    "process_wall_s": run["process_wall_ns"] * 1e-9 if "process_wall_ns" in run else None,
                    "first_call_s": run["first_call_ns"] * 1e-9 if "first_call_ns" in run else None,
                }
            )
        conditions.append(
            {
                "phase": phase,
                "method": data["method"],
                "eps": float(data["eps"]),
                "batch_size": int(data["batch_size"]),
                "n_bits": int(data["n_bits"]),
                "weights": data.get("weights"),
                "n_runs": int(data["n_runs"]),
                "n_blocks_per_run": n_blocks,
                "n_calls_per_run": n_calls,
                "necst_warmup_calls": data["necst_warmup_calls"],
                "ldpc_warmup_blocks": data["ldpc_warmup_blocks"],
                "total_mean_s": float(totals.mean()),
                "total_std_s": float(totals.std(ddof=1)),
                "per_block_mean_s": float(totals.mean() / n_blocks),
                "per_block_std_s": float(totals.std(ddof=1) / n_blocks),
                "per_block_median_s": float(np.median(totals) / n_blocks),
                "per_call_mean_s": float(totals.mean() / n_calls),
                "per_call_std_s": float(totals.std(ddof=1) / n_calls),
                "cv": float(totals.std(ddof=1) / totals.mean()),
                "mean_iterations": float(np.mean([run["mean_iterations"] for run in data["runs"]])) if "mean_iterations" in data["runs"][0] else None,
                "valid_rate": float(np.mean([run["valid_rate"] for run in data["runs"]])) if "valid_rate" in data["runs"][0] else None,
            }
        )
    return pd.DataFrame(runs), pd.DataFrame(conditions)


def _series(summary: pd.DataFrame, method: str, batch: int, column: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """手法と batch size を選び，ε の順に並べる．

    Args:
        summary (pd.DataFrame): 条件ごとの表．
        method (str): 手法．
        batch (int): batch size．
        column (str): `per_call` または `per_block`．

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: ε，平均，標準偏差．
    """
    part = summary[(summary["method"] == method) & (summary["batch_size"] == batch)].sort_values("eps")
    return part["eps"].to_numpy(), part[f"{column}_mean_s"].to_numpy(), part[f"{column}_std_s"].to_numpy()


def plot_figure3_right(summary: pd.DataFrame, batch: int, out_path: Path) -> None:
    """Figure 3（右）と同じ形式で，1 回の復号呼び出しの時間を描く．

    Args:
        summary (pd.DataFrame): Phase 2 の条件ごとの表．
        batch (int): batch size．100 なら 100 ブロックの時間，1 なら 1 ブロックの時間．
        out_path (Path): 保存先．

    Returns:
        None
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    for label, method in MAIN_SERIES.items():
        x, y, std = _series(summary, method, batch, "per_call")
        if x.size == 0:
            continue
        ax.plot(x, y, marker="o", color=COLORS[label], label=label)
        ax.fill_between(x, np.maximum(y - std, y * 0.05), y + std, color=COLORS[label], alpha=0.2)
    ax.set_yscale("log")
    ax.set_xticks(NOISE_LEVELS)
    ax.set_xlabel("Channel noise level (ε)")
    ax.set_ylabel("Time (s)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_paper_overlay(summary: pd.DataFrame, out_path: Path) -> None:
    """batch size 100 の再現値と，論文図から読んだ値を重ねる．

    Args:
        summary (pd.DataFrame): Phase 2 の条件ごとの表．
        out_path (Path): 保存先．

    Returns:
        None
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    for label, method in MAIN_SERIES.items():
        x, y, _ = _series(summary, method, 100, "per_call")
        ax.plot(x, y, marker="o", color=COLORS[label], label=f"Reproduced {label}")
        ax.plot(NOISE_LEVELS, PAPER_DIGITIZED[label], marker="x", linestyle="--", color=COLORS[label], label=f"Paper {label}")
    ax.set_yscale("log")
    ax.set_xticks(NOISE_LEVELS)
    ax.set_xlabel("Channel noise level (ε)")
    ax.set_ylabel("Time (s)")
    ax.legend(fontsize=7, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_batch_comparison(summary: pd.DataFrame, out_path: Path) -> None:
    """1 ブロックあたりの時間を batch size 1 と 100 で比べる．

    Args:
        summary (pd.DataFrame): Phase 2 の条件ごとの表．
        out_path (Path): 保存先．

    Returns:
        None
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, method in MAIN_SERIES.items():
        for batch, style in ((100, "-"), (1, ":")):
            x, y, _ = _series(summary, method, batch, "per_block")
            if x.size:
                ax.plot(x, y, marker="o", linestyle=style, color=COLORS[label], label=f"{label}, batch {batch}")
    ax.set_yscale("log")
    ax.set_xticks(NOISE_LEVELS)
    ax.set_xlabel("Channel noise level (ε)")
    ax.set_ylabel("Time per block (s)")
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_all_methods(summary: pd.DataFrame, batch: int, out_path: Path) -> None:
    """`SELECTED_METHODS` の全系列を 1 ブロックあたりの時間で描く．

    Args:
        summary (pd.DataFrame): Phase 2 の条件ごとの表．
        batch (int): batch size．
        out_path (Path): 保存先．

    Returns:
        None
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    for method in SELECTED_METHODS:
        x, y, std = _series(summary, method, batch, "per_block")
        if x.size == 0:
            continue
        line = ax.plot(x, y, marker="o", label=method)
        ax.fill_between(x, np.maximum(y - std, y * 0.05), y + std, color=line[0].get_color(), alpha=0.15)
    ax.set_yscale("log")
    ax.set_xticks(NOISE_LEVELS)
    ax.set_xlabel("Channel noise level (ε)")
    ax.set_ylabel(f"Time per block (s), batch {batch}")
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def speed_ratios(summary: pd.DataFrame) -> pd.DataFrame:
    """LDPC / NECST の速度比を，再現値と論文図の値で並べる．

    Args:
        summary (pd.DataFrame): Phase 2 の条件ごとの表．

    Returns:
        pd.DataFrame: ε，batch size，LDPC の方式，CPU と GPU に対する比．
    """
    records = []
    for batch in (1, 100):
        for ldpc in ("LDPC_EARLY50", "LDPC_FIXED50"):
            for index, eps in enumerate(NOISE_LEVELS):
                def value(method: str) -> float:
                    part = summary[(summary["method"] == method) & (summary["batch_size"] == batch) & np.isclose(summary["eps"], eps)]
                    return float(part["per_block_mean_s"].iloc[0]) if not part.empty else float("nan")

                records.append(
                    {
                        "batch_size": batch,
                        "ldpc": ldpc,
                        "eps": eps,
                        "ldpc_per_block_s": value(ldpc),
                        "cpu_per_block_s": value("NECST_CPU"),
                        "gpu_per_block_s": value("NECST_GPU"),
                        "gpu_transfer_per_block_s": value("NECST_GPU_TRANSFER"),
                        "ldpc_over_cpu": value(ldpc) / value("NECST_CPU"),
                        "ldpc_over_cpu_1thread": value(ldpc) / value("NECST_CPU_1T"),
                        "ldpc_over_gpu": value(ldpc) / value("NECST_GPU"),
                        "ldpc_over_gpu_transfer": value(ldpc) / value("NECST_GPU_TRANSFER"),
                        "paper_ldpc_over_cpu": PAPER_DIGITIZED["LDPC"][index] / PAPER_DIGITIZED["CPU"][index],
                        "paper_ldpc_over_gpu": PAPER_DIGITIZED["LDPC"][index] / PAPER_DIGITIZED["GPU"][index],
                    }
                )
    return pd.DataFrame(records)


def ldpc_table(summary: pd.DataFrame) -> pd.DataFrame:
    """LDPC の反復回数，検査の成立率，時間を並べる．

    Args:
        summary (pd.DataFrame): 条件ごとの表．

    Returns:
        pd.DataFrame: LDPC の行だけ．
    """
    part = summary[summary["method"].str.startswith("LDPC")].copy()
    columns = ["phase", "method", "eps", "batch_size", "mean_iterations", "valid_rate", "per_block_mean_s", "per_block_std_s", "per_call_mean_s", "per_call_std_s"]
    return part[columns].sort_values(["method", "batch_size", "eps"])


def condition_mapping() -> pd.DataFrame:
    """論文と再現実装の計測条件を対応させる．

    Returns:
        pd.DataFrame: 項目，論文，再現，根拠．
    """
    rows = [
        ("データ", "Static binarized Omniglot（A.2）", "Omniglot の画像は使わない．受信語は一様な情報 100 bit を LDPC で符号化し BSC を通した 200 bit", "復号時間は入力の値にほぼ依存しないため"),
        ("送信長", "200 bit（Figure 3 左の表，A.2）", "200 bit", "論文と同じ"),
        ("NECST デコーダ", "MNIST と同じ構造（A.2），公式 dec_arch=500,500", "200→500→500→784，バイアスなし，Leaky ReLU 0.2", "公式 necst.py の decoder と use_bias=False"),
        ("NECST の重み", "500 epoch 学習済み", "未学習の Glorot 一様（未学習モデルによるアーキテクチャの速度測定）", "Phase 1 で学習済みと未学習の時間差が数 % 以内"),
        ("LDPC 符号", "rate 1/2，列重み 3，4-cycle なし（B.2）", "make-ldpc n=200，検査 100，evenboth 3 no4cycle，seed 1，make-gen dense", "ex003 と同じ方針で符号長だけ 200"),
        ("LDPC 反復", "50 iterations（Figure 3 の説明，§5.4）", "主結果は最大 50 回の早期停止．固定 50 回も測る", "論文図の ε = 0 が他より 1 桁以上小さく，早期停止と整合する"),
        ("LDPC 実装", "Neal の C 実装（B.2）", "Neal の dec.c などをリンクした計測プログラム．プロセス起動と入出力を除く", "decode と同じ復号結果を確認"),
        ("繰り返し", "10 runs の平均（§5.4）", "10 回．平均と標本標準偏差", "論文と同じ"),
        ("1 回の処理量", "記載なし", "1 回あたり 10,000 ブロック", "タイマー分解能と起動時間の影響を避ける"),
        ("batch size", "バッチあり・なしの双方に言及．主図の値は記載なし", "1 と 100．主図は 100 ブロックを 1 回で復号する時間", "論文図の LDPC の値が 100 ブロック分の時間と同じ桁"),
        ("縦軸の単位", "Time (s)．何ブロック分かの記載なし", "batch 100 は 100 ブロック，batch 1 は 1 ブロックの時間", "仮定"),
        ("ハードウェア", "記載なし", "Intel Core i7-14700KF，RTX 3090，WSL2", "絶対時間は比較しない"),
        ("ライブラリ", "TensorFlow（公式コード）", "PyTorch 2.5.1，CUDA 12.4，eager，float32", "実行方式が異なる"),
    ]
    return pd.DataFrame(rows, columns=["item", "paper", "reproduction", "reason"])


def phase1_checks(summary: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """Phase 1 の確認項目をまとめる．

    Args:
        summary (pd.DataFrame): Phase 1 の条件ごとの表．
        runs (pd.DataFrame): Phase 1 の測定回ごとの表．

    Returns:
        pd.DataFrame: 確認項目と値．
    """
    records = []
    ldpc = runs[runs["method"].str.startswith("LDPC_") & runs["process_wall_s"].notna()]
    for (method, eps, batch), group in ldpc.groupby(["method", "eps", "batch_size"]):
        records.append(
            {
                "check": "LDPC プロセス全体 / 内部計測",
                "method": method,
                "eps": eps,
                "batch_size": batch,
                "value": float(group["process_wall_s"].sum() / group["total_s"].sum()),
            }
        )
    for _, row in summary.iterrows():
        records.append({"check": "10 回の変動係数", "method": row["method"], "eps": row["eps"], "batch_size": row["batch_size"], "value": row["cv"]})
    first = runs[runs["first_call_s"].notna()]
    for (method, eps, batch), group in first.groupby(["method", "eps", "batch_size"]):
        steady = float(group["per_call_s"].mean())
        records.append({"check": "ウォームアップ前の初回 / 定常の 1 呼び出し", "method": method, "eps": eps, "batch_size": batch, "value": float(group["first_call_s"].iloc[0] / steady)})
    for batch in (1, 100):
        for eps in sorted(summary["eps"].unique()):
            def per_block(method: str) -> float:
                part = summary[(summary["method"] == method) & (summary["batch_size"] == batch) & np.isclose(summary["eps"], eps)]
                return float(part["per_block_mean_s"].iloc[0]) if not part.empty else float("nan")

            records.append(
                {
                    "check": "学習済み / 未学習 の CPU 時間",
                    "method": "NECST_CPU",
                    "eps": eps,
                    "batch_size": batch,
                    "value": per_block("NECST_CPU") / per_block("NECST_CPU_UNTRAINED"),
                }
            )
    return pd.DataFrame(records)


def main() -> None:
    """Phase 1 と Phase 2 の CSV と PNG を保存する．

    Returns:
        None
    """
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    runs1, summary1 = collect(1)
    if not summary1.empty:
        out1 = OUTPUT_ROOT / "phase1"
        runs1.to_csv(out1 / "runs.csv", index=False)
        summary1.to_csv(out1 / "summary.csv", index=False)
        phase1_checks(summary1, runs1).to_csv(out1 / "phase1_checks.csv", index=False)
    runs2, summary2 = collect(2)
    if summary2.empty:
        print("Phase 2 の結果がまだありません")
        return
    runs2.to_csv(OUTPUT_ROOT / "runs.csv", index=False)
    summary2.to_csv(OUTPUT_ROOT / "summary.csv", index=False)
    speed_ratios(summary2).to_csv(OUTPUT_ROOT / "speed_ratios.csv", index=False)
    ldpc_table(summary2).to_csv(OUTPUT_ROOT / "ldpc_iterations.csv", index=False)
    condition_mapping().to_csv(OUTPUT_ROOT / "condition_mapping.csv", index=False)
    pd.DataFrame({"eps": NOISE_LEVELS, **{f"paper_{key}_s": value for key, value in PAPER_DIGITIZED.items()}}).to_csv(
        OUTPUT_ROOT / "paper_figure3_right_digitized.csv", index=False
    )
    conditions = OUTPUT_ROOT / "phase2_conditions.json"
    if conditions.is_file():
        meta = json.loads(conditions.read_text())
        (OUTPUT_ROOT / "environment.json").write_text(
            json.dumps({"environment": meta["environment"], "runtime": meta["runtime"], "build": meta["build"]}, indent=2, ensure_ascii=False)
        )
    plot_figure3_right(summary2, 100, OUTPUT_ROOT / "figure3_right_batch100.png")
    plot_figure3_right(summary2, 1, OUTPUT_ROOT / "figure3_right_batch1.png")
    plot_paper_overlay(summary2, OUTPUT_ROOT / "figure3_right_vs_paper.png")
    plot_batch_comparison(summary2, OUTPUT_ROOT / "batch_comparison.png")
    plot_all_methods(summary2, 100, OUTPUT_ROOT / "all_methods_batch100.png")
    plot_all_methods(summary2, 1, OUTPUT_ROOT / "all_methods_batch1.png")
    print(f"saved {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
