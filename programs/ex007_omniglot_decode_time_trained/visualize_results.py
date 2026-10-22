"""学習済み NECST デコーダの復号時間を集計し，CSV と PNG を保存する．

入力は ex007 の `timing.json`，比較用の ex004 の `timing.json`（未学習デコーダ），
ex004 で論文 PDF から読み取った Figure 3（右）の概算値である．
`SELECTED_EPS`，`SELECTED_SEEDS`，`SELECTED_BATCHES` を書き換えると描く条件を選べる．

10 回の繰り返し計測による変動（run 間）と，学習 seed 0，1，2 のモデル間の変動（seed 間）は別の列に分ける．
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "outputs" / "ex007_omniglot_decode_time_trained"
FIG_DIR = OUTPUT_ROOT / "figures"
EX004_ROOT = ROOT / "outputs" / "ex004_omniglot_decode_time"
PAPER_CSV = EX004_ROOT / "paper_figure3_right_digitized.csv"

NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
SEEDS = [0, 1, 2]
BATCH_SIZES = [1, 100]
SELECTED_EPS = NOISE_LEVELS
SELECTED_SEEDS = SEEDS
SELECTED_BATCHES = BATCH_SIZES
COLORS = {"LDPC": "C0", "CPU": "C1", "GPU": "C2"}
SOURCE_STYLE = {
    "ex004_untrained": {"marker": "^", "linestyle": ":", "label": "ex004 untrained (2026-10-18)"},
    "ex007_untrained": {"marker": "s", "linestyle": "--", "label": "ex007 untrained (re-measured)"},
    "ex007_trained": {"marker": "o", "linestyle": "-", "label": "ex007 trained (mean ± SD over 3 seeds)"},
}


def _std(values: np.ndarray) -> float:
    """標本標準偏差（ddof = 1）を返す．要素が 1 つ以下なら nan．

    Args:
        values (np.ndarray): 形状 (n,)．

    Returns:
        float: 標本標準偏差．
    """
    values = np.asarray(values, dtype=float)
    return float(np.std(values, ddof=1)) if values.size >= 2 else float("nan")


def _read_runs(path: Path, source: str) -> list[dict]:
    """1 つの `timing.json` から測定回ごとの行を作る．

    Args:
        path (Path): `timing.json`．
        source (str): `ex007` または `ex004`．

    Returns:
        list[dict]: 1 行が 1 回の計測．
    """
    data = json.loads(path.read_text())
    method = str(data["method"])
    n_blocks = int(data["n_blocks_per_run"])
    n_calls = int(data["n_calls_per_run"])
    device = "LDPC" if method.startswith("LDPC") else ("CPU" if "CPU" in method else "GPU")
    if source == "ex004":
        weights = "ldpc" if device == "LDPC" else "untrained"
        seed = None
    else:
        weights = "ldpc" if device == "LDPC" else ("untrained" if method.endswith("UNTRAINED") else "trained")
        seed = data.get("seed") if weights == "trained" else None
    rows = []
    for run in data["runs"]:
        total = float(run["total_ns"]) * 1e-9
        rows.append(
            {
                "source": source,
                "device": device,
                "weights": weights,
                "method": method,
                "eps": float(data["eps"]),
                "batch": int(data["batch_size"]),
                "seed": seed,
                "run": int(run["run"]),
                "order_in_run": run.get("order_in_run"),
                "total_s": total,
                "per_call_s": total / n_calls,
                "per_block_s": total / n_blocks,
                "first_call_s": float(run.get("first_call_ns", np.nan)) * 1e-9,
                "loadavg_1min": run.get("loadavg_1min", np.nan),
                "mean_iterations": run.get("mean_iterations", np.nan),
                "n_zero_iteration_blocks": run.get("n_zero_iteration_blocks", np.nan),
                "valid_rate": run.get("valid_rate", np.nan),
                "decoded_equal_ex004": run.get("decoded_equal_ex004", np.nan),
            }
        )
    return rows


def collect_runs() -> pd.DataFrame:
    """ex007 と ex004 の全計測回を 1 つの表にする．

    Returns:
        pd.DataFrame: 1 行が 1 回の計測．
    """
    rows = []
    for path in sorted(OUTPUT_ROOT.glob("*/bs*_eps*/*/timing.json")):
        if "phase1" in path.parts:
            continue
        rows += _read_runs(path, "ex007")
    for method in ("LDPC_EARLY50", "NECST_CPU", "NECST_GPU"):
        for path in sorted((EX004_ROOT / method).glob("bs*_eps*/0/timing.json")):
            rows += _read_runs(path, "ex004")
    return pd.DataFrame(rows)


def condition_summary(runs: pd.DataFrame) -> pd.DataFrame:
    """条件（出典，系列，重み，ε，batch，seed）ごとに 10 回の平均と標準偏差を求める．

    Args:
        runs (pd.DataFrame): `collect_runs` の結果．

    Returns:
        pd.DataFrame: 1 行が 1 条件．
    """
    keys = ["source", "device", "weights", "eps", "batch", "seed"]
    frame = runs.assign(seed=runs["seed"].fillna(-1))
    records = []
    for key, group in frame.groupby(keys, sort=True):
        record = dict(zip(keys, key))
        record["seed"] = None if record["seed"] == -1 else int(record["seed"])
        for column in ("total_s", "per_call_s", "per_block_s"):
            values = group[column].to_numpy()
            record[f"{column}_mean"] = float(values.mean())
            record[f"{column}_run_sd"] = _std(values)
        record["per_block_s_median"] = float(group["per_block_s"].median())
        record["cv"] = record["total_s_run_sd"] / record["total_s_mean"]
        record["n_runs"] = int(len(group))
        record["mean_iterations"] = float(group["mean_iterations"].mean())
        record["loadavg_mean"] = float(group["loadavg_1min"].mean())
        records.append(record)
    return pd.DataFrame(records)


def trained_seed_summary(cond: pd.DataFrame) -> pd.DataFrame:
    """学習済みデコーダについて，3 seed の平均と seed 間の標準偏差，run 間の標準偏差を並べる．

    seed 間の SD は各 seed の 10 回平均の標本標準偏差，run 間の SD は各 seed の 10 回の SD の二乗平均の平方根である．

    Args:
        cond (pd.DataFrame): `condition_summary` の結果．

    Returns:
        pd.DataFrame: （デバイス，ε，batch）ごとの行．
    """
    part = cond[(cond["source"] == "ex007") & (cond["weights"] == "trained") & cond["seed"].isin(SELECTED_SEEDS)]
    records = []
    for (device, eps, batch), group in part.groupby(["device", "eps", "batch"], sort=True):
        per_block = group["per_block_s_mean"].to_numpy()
        per_call = group["per_call_s_mean"].to_numpy()
        run_sd = np.sqrt(np.mean(group["per_block_s_run_sd"].to_numpy() ** 2))
        records.append(
            {
                "device": device,
                "eps": eps,
                "batch": batch,
                "n_seeds": int(len(group)),
                "per_block_s_mean": float(per_block.mean()),
                "per_block_s_seed_sd": _std(per_block),
                "per_block_s_run_sd_pooled": float(run_sd),
                "seed_sd_over_run_sd": _std(per_block) / float(run_sd) if run_sd > 0 else float("nan"),
                "per_call_s_mean": float(per_call.mean()),
                "per_call_s_seed_sd": _std(per_call),
                "total_s_mean": float(group["total_s_mean"].mean()),
                **{f"per_block_s_seed{int(seed)}": float(value) for seed, value in zip(group["seed"], per_block)},
            }
        )
    return pd.DataFrame(records)


def _lookup(cond: pd.DataFrame, source: str, device: str, weights: str, eps: float, batch: int, column: str) -> float:
    """条件表から 1 つの値を取り出す（seed のない系列用）．

    Args:
        cond (pd.DataFrame): `condition_summary` の結果．
        source (str): 出典．
        device (str): `LDPC`，`CPU`，`GPU`．
        weights (str): `ldpc`，`untrained`，`trained`．
        eps (float): ε．
        batch (int): バッチサイズ．
        column (str): 列名．

    Returns:
        float: 値．無ければ nan．
    """
    mask = (
        (cond["source"] == source)
        & (cond["device"] == device)
        & (cond["weights"] == weights)
        & np.isclose(cond["eps"], eps)
        & (cond["batch"] == batch)
    )
    part = cond[mask]
    return float(part[column].iloc[0]) if not part.empty else float("nan")


def speed_ratios(cond: pd.DataFrame, seed_table: pd.DataFrame, paper: pd.DataFrame) -> pd.DataFrame:
    """LDPC / NECST の速度比を，同じブロック数に換算した 1 ブロックあたりの時間で求める．

    Args:
        cond (pd.DataFrame): `condition_summary` の結果．
        seed_table (pd.DataFrame): `trained_seed_summary` の結果．
        paper (pd.DataFrame): 論文の概算値．

    Returns:
        pd.DataFrame: ε，batch ごとの速度比．
    """
    records = []
    for eps, batch in itertools.product(NOISE_LEVELS, BATCH_SIZES):
        ldpc = _lookup(cond, "ex007", "LDPC", "ldpc", eps, batch, "per_block_s_mean")
        record = {"eps": eps, "batch": batch, "ldpc_per_block_s": ldpc}
        for device in ("CPU", "GPU"):
            row = seed_table[(seed_table["device"] == device) & np.isclose(seed_table["eps"], eps) & (seed_table["batch"] == batch)]
            trained = float(row["per_block_s_mean"].iloc[0]) if not row.empty else float("nan")
            seeds = [float(row[f"per_block_s_seed{seed}"].iloc[0]) for seed in SEEDS if not row.empty and f"per_block_s_seed{seed}" in row]
            record[f"ldpc_over_{device.lower()}_trained"] = ldpc / trained
            record[f"ldpc_over_{device.lower()}_trained_seed_min"] = min(ldpc / value for value in seeds) if seeds else float("nan")
            record[f"ldpc_over_{device.lower()}_trained_seed_max"] = max(ldpc / value for value in seeds) if seeds else float("nan")
            record[f"ldpc_over_{device.lower()}_untrained_ex007"] = ldpc / _lookup(cond, "ex007", device, "untrained", eps, batch, "per_block_s_mean")
            ex004_ldpc = _lookup(cond, "ex004", "LDPC", "ldpc", eps, batch, "per_block_s_mean")
            record[f"ldpc_over_{device.lower()}_ex004"] = ex004_ldpc / _lookup(cond, "ex004", device, "untrained", eps, batch, "per_block_s_mean")
            if batch == 100:
                paper_row = paper[np.isclose(paper["eps"], eps)]
                record[f"paper_ldpc_over_{device.lower()}"] = float(paper_row["paper_LDPC_s"].iloc[0] / paper_row[f"paper_{device}_s"].iloc[0])
        records.append(record)
    return pd.DataFrame(records)


def trained_vs_untrained(runs: pd.DataFrame, cond: pd.DataFrame) -> pd.DataFrame:
    """学習済みと未学習の 1 ブロックあたりの時間の差を，繰り返し計測の変動と比べる．

    同じ測定番号の中で交互に測っているため，seed ごとに測定番号で対応を取った差（対応のある t 検定）と，
    3 seed をまとめた 30 回と未学習 10 回の Welch の t 検定の両方を求める．

    Args:
        runs (pd.DataFrame): `collect_runs` の結果．
        cond (pd.DataFrame): `condition_summary` の結果．

    Returns:
        pd.DataFrame: （デバイス，ε，batch）ごとの差，比，p 値，ex004 との比．
    """
    part = runs[runs["source"] == "ex007"]
    records = []
    for device, eps, batch in itertools.product(("CPU", "GPU"), NOISE_LEVELS, BATCH_SIZES):
        base = part[(part["device"] == device) & np.isclose(part["eps"], eps) & (part["batch"] == batch)]
        untrained = base[base["weights"] == "untrained"].sort_values("run")
        trained = base[(base["weights"] == "trained") & base["seed"].isin(SELECTED_SEEDS)]
        if untrained.empty or trained.empty:
            continue
        u = untrained["per_block_s"].to_numpy()
        t_all = trained["per_block_s"].to_numpy()
        record = {
            "device": device,
            "eps": eps,
            "batch": batch,
            "untrained_mean": float(u.mean()),
            "untrained_run_sd": _std(u),
            "trained_mean": float(t_all.mean()),
            "trained_run_sd_all30": _std(t_all),
            "difference": float(t_all.mean() - u.mean()),
            "ratio_trained_over_untrained": float(t_all.mean() / u.mean()),
            "welch_p": float(stats.ttest_ind(t_all, u, equal_var=False).pvalue),
        }
        paired_ratios = []
        paired_p = []
        for seed in SELECTED_SEEDS:
            t_seed = trained[trained["seed"] == seed].sort_values("run")["per_block_s"].to_numpy()
            paired_ratios.append(float(t_seed.mean() / u.mean()))
            paired_p.append(float(stats.ttest_rel(t_seed, u).pvalue))
            record[f"ratio_seed{seed}"] = paired_ratios[-1]
            record[f"paired_p_seed{seed}"] = paired_p[-1]
        record["n_seeds_paired_p_below_0.05"] = int(sum(value < 0.05 for value in paired_p))
        record["same_direction_all_seeds"] = bool(all(value < 1 for value in paired_ratios) or all(value > 1 for value in paired_ratios))
        ex004 = _lookup(cond, "ex004", device, "untrained", eps, batch, "per_block_s_mean")
        record["ex004_untrained_mean"] = ex004
        record["ratio_ex007_untrained_over_ex004"] = float(u.mean() / ex004)
        record["ratio_trained_over_ex004"] = float(t_all.mean() / ex004)
        records.append(record)
    return pd.DataFrame(records)


def ldpc_table(cond: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """LDPC の反復回数，検査成立率，ex004 との一致，時間を ε と batch ごとに並べる．

    Args:
        cond (pd.DataFrame): `condition_summary` の結果．
        runs (pd.DataFrame): `collect_runs` の結果．

    Returns:
        pd.DataFrame: ε，batch ごとの行．
    """
    part = runs[(runs["source"] == "ex007") & (runs["device"] == "LDPC")]
    records = []
    for (eps, batch), group in part.groupby(["eps", "batch"], sort=True):
        records.append(
            {
                "eps": eps,
                "batch": batch,
                "mean_iterations": float(group["mean_iterations"].mean()),
                "n_zero_iteration_blocks": float(group["n_zero_iteration_blocks"].mean()),
                "valid_rate": float(group["valid_rate"].mean()),
                "all_runs_equal_ex004": bool(group["decoded_equal_ex004"].astype(bool).all()),
                "per_block_s_mean": float(group["per_block_s"].mean()),
                "per_block_s_run_sd": _std(group["per_block_s"].to_numpy()),
                "ex004_per_block_s_mean": _lookup(cond, "ex004", "LDPC", "ldpc", eps, batch, "per_block_s_mean"),
            }
        )
    frame = pd.DataFrame(records)
    frame["ratio_ex007_over_ex004"] = frame["per_block_s_mean"] / frame["ex004_per_block_s_mean"]
    return frame


def _series_100(cond: pd.DataFrame, seed_table: pd.DataFrame, batch: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """batch の呼び出し 1 回分（batch ブロック）の時間を系列ごとに返す．

    Args:
        cond (pd.DataFrame): `condition_summary` の結果．
        seed_table (pd.DataFrame): `trained_seed_summary` の結果．
        batch (int): バッチサイズ．

    Returns:
        dict[str, tuple[np.ndarray, np.ndarray]]: 系列名から（平均，seed 間 SD）．LDPC の SD は 0．
    """
    eps = np.asarray(SELECTED_EPS)
    ldpc = np.asarray([_lookup(cond, "ex007", "LDPC", "ldpc", value, batch, "per_call_s_mean") for value in eps])
    out = {"LDPC": (ldpc, np.zeros_like(ldpc))}
    for device in ("CPU", "GPU"):
        part = seed_table[(seed_table["device"] == device) & (seed_table["batch"] == batch)].set_index("eps")
        mean = np.asarray([part.loc[value, "per_call_s_mean"] for value in eps])
        sd = np.nan_to_num(np.asarray([part.loc[value, "per_call_s_seed_sd"] for value in eps]))
        out[device] = (mean, sd)
    return out


def plot_figure3(cond: pd.DataFrame, seed_table: pd.DataFrame, out_path: Path, batch: int = 100) -> None:
    """Figure 3（右）と同じ形式の図（縦軸は batch ブロックを 1 回で復号する時間）を描く．

    Args:
        cond (pd.DataFrame): `condition_summary` の結果．
        seed_table (pd.DataFrame): `trained_seed_summary` の結果．
        out_path (Path): 保存先．
        batch (int): バッチサイズ．

    Returns:
        None
    """
    series = _series_100(cond, seed_table, batch)
    eps = np.asarray(SELECTED_EPS)
    labels = {"LDPC": "LDPC (BP, max 50 iter., early stop)", "CPU": "NECST CPU (trained, mean ± seed SD)", "GPU": "NECST GPU (trained, mean ± seed SD)"}
    fig, ax = plt.subplots(figsize=(5, 5))
    for name, (mean, sd) in series.items():
        if name == "LDPC":
            ax.plot(eps, mean, marker="o", color=COLORS[name], label=labels[name])
        else:
            ax.errorbar(eps, mean, yerr=sd, marker="o", capsize=3, color=COLORS[name], label=labels[name])
    ax.set_yscale("log")
    ax.set_xticks(NOISE_LEVELS)
    ax.set_xlabel("Channel noise level (ε)")
    ax.set_ylabel(f"Time (s) to decode {batch} block{'s' if batch > 1 else ''}")
    ax.set_title(f"Omniglot, 200 bits, batch {batch}")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_vs_paper(cond: pd.DataFrame, seed_table: pd.DataFrame, paper: pd.DataFrame, out_path: Path) -> None:
    """論文の概算値（破線）と今回の学習済みの batch 100 の値（実線）を重ねる．

    Args:
        cond (pd.DataFrame): `condition_summary` の結果．
        seed_table (pd.DataFrame): `trained_seed_summary` の結果．
        paper (pd.DataFrame): 論文の概算値．
        out_path (Path): 保存先．

    Returns:
        None
    """
    series = _series_100(cond, seed_table, 100)
    eps = np.asarray(SELECTED_EPS)
    fig, ax = plt.subplots(figsize=(5, 5))
    for name, (mean, sd) in series.items():
        ax.errorbar(eps, mean, yerr=sd if name != "LDPC" else None, marker="o", capsize=3, color=COLORS[name], linestyle="-", label=f"Reproduced {name} (trained, batch 100)")
        ax.plot(paper["eps"], paper[f"paper_{name}_s"], marker="x", color=COLORS[name], linestyle="--", alpha=0.8, label=f"Paper {name} (approx., digitized)")
    ax.set_yscale("log")
    ax.set_xticks(NOISE_LEVELS)
    ax.set_xlabel("Channel noise level (ε)")
    ax.set_ylabel("Time (s)")
    ax.set_title("Figure 3 (right): paper (approx.) vs. reproduced")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_trained_vs_untrained(cond: pd.DataFrame, seed_table: pd.DataFrame, out_path: Path) -> None:
    """ex004 の未学習，ex007 で再計測した未学習，ex007 の学習済みを，CPU と GPU，batch 1 と 100 で並べる．

    縦軸は 1 ブロックあたりの時間である．学習済みの誤差棒は seed 間 SD，未学習の誤差棒は run 間 SD である．

    Args:
        cond (pd.DataFrame): `condition_summary` の結果．
        seed_table (pd.DataFrame): `trained_seed_summary` の結果．
        out_path (Path): 保存先．

    Returns:
        None
    """
    eps = np.asarray(SELECTED_EPS)
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for (row, device), (col, batch) in itertools.product(enumerate(("CPU", "GPU")), enumerate(SELECTED_BATCHES)):
        ax = axes[row, col]
        for source, weights in (("ex004", "untrained"), ("ex007", "untrained")):
            mean = np.asarray([_lookup(cond, source, device, weights, value, batch, "per_block_s_mean") for value in eps])
            sd = np.asarray([_lookup(cond, source, device, weights, value, batch, "per_block_s_run_sd") for value in eps])
            style = SOURCE_STYLE[f"{source}_untrained"]
            ax.errorbar(eps, mean, yerr=sd, capsize=3, color="0.4" if source == "ex004" else "C3", **style)
        part = seed_table[(seed_table["device"] == device) & (seed_table["batch"] == batch)].set_index("eps")
        mean = np.asarray([part.loc[value, "per_block_s_mean"] for value in eps])
        sd = np.asarray([part.loc[value, "per_block_s_seed_sd"] for value in eps])
        ax.errorbar(eps, mean, yerr=sd, capsize=3, color=COLORS[device], **SOURCE_STYLE["ex007_trained"])
        ax.set_title(f"NECST {device}, batch {batch}")
        ax.set_xticks(NOISE_LEVELS)
        ax.set_xlabel("Channel noise level (ε)")
        ax.set_ylabel("Time per block (s)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    fig.suptitle("Untrained vs. trained NECST decoder (error bars: untrained = run SD, trained = seed SD)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_batch_comparison(cond: pd.DataFrame, seed_table: pd.DataFrame, out_path: Path) -> None:
    """batch 1 と 100 を，1 回の呼び出し（batch 全体）の時間と 1 ブロックあたりの時間の 2 枚で比べる．

    Args:
        cond (pd.DataFrame): `condition_summary` の結果．
        seed_table (pd.DataFrame): `trained_seed_summary` の結果．
        out_path (Path): 保存先．

    Returns:
        None
    """
    eps = np.asarray(SELECTED_EPS)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=False)
    for ax, column, title in ((axes[0], "per_call_s", "Time per call (whole batch)"), (axes[1], "per_block_s", "Time per block (batch time / batch size)")):
        for name, batch in itertools.product(("LDPC", "CPU", "GPU"), SELECTED_BATCHES):
            if name == "LDPC":
                mean = np.asarray([_lookup(cond, "ex007", "LDPC", "ldpc", value, batch, f"{column}_mean") for value in eps])
                sd = np.zeros_like(mean)
            else:
                part = seed_table[(seed_table["device"] == name) & (seed_table["batch"] == batch)].set_index("eps")
                mean = np.asarray([part.loc[value, f"{column}_mean"] for value in eps])
                sd = np.nan_to_num(np.asarray([part.loc[value, f"{column}_seed_sd"] for value in eps]))
            ax.errorbar(eps, mean, yerr=sd, capsize=2, color=COLORS[name], marker="o" if batch == 100 else "s", linestyle="-" if batch == 100 else "--", label=f"{name}, batch {batch}")
        ax.set_yscale("log")
        ax.set_xticks(NOISE_LEVELS)
        ax.set_xlabel("Channel noise level (ε)")
        ax.set_ylabel("Time (s)")
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
    fig.suptitle("Batch size 1 vs. 100 (NECST: trained, mean ± seed SD)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """集計して CSV と PNG を保存する．

    Returns:
        None
    """
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    runs = collect_runs()
    if runs.empty:
        print("結果がまだありません")
        return
    paper = pd.read_csv(PAPER_CSV)
    paper.to_csv(FIG_DIR / "paper_figure3_right_digitized.csv", index=False)
    runs.to_csv(FIG_DIR / "runs.csv", index=False)
    cond = condition_summary(runs)
    cond.to_csv(FIG_DIR / "summary_by_condition.csv", index=False)
    seed_table = trained_seed_summary(cond)
    seed_table.to_csv(FIG_DIR / "summary_trained_seeds.csv", index=False)
    ratios = speed_ratios(cond, seed_table, paper)
    ratios.to_csv(FIG_DIR / "speed_ratios.csv", index=False)
    diff = trained_vs_untrained(runs, cond)
    diff.to_csv(FIG_DIR / "trained_vs_untrained.csv", index=False)
    ldpc_table(cond, runs).to_csv(FIG_DIR / "ldpc_iterations.csv", index=False)
    plot_figure3(cond, seed_table, FIG_DIR / "figure3_right_trained_batch100.png", batch=100)
    plot_figure3(cond, seed_table, FIG_DIR / "figure3_right_trained_batch1.png", batch=1)
    plot_vs_paper(cond, seed_table, paper, FIG_DIR / "figure3_right_vs_paper.png")
    plot_trained_vs_untrained(cond, seed_table, FIG_DIR / "trained_vs_untrained.png")
    plot_batch_comparison(cond, seed_table, FIG_DIR / "batch_comparison.png")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(seed_table[["device", "eps", "batch", "per_block_s_mean", "per_block_s_seed_sd", "per_block_s_run_sd_pooled"]].to_string(index=False))
        print(ratios.round(3).to_string(index=False))
        print(diff[["device", "eps", "batch", "ratio_trained_over_untrained", "welch_p", "n_seeds_paired_p_below_0.05", "same_direction_all_seeds", "ratio_ex007_untrained_over_ex004"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
