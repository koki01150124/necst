"""ニューラルネットワークを通さない LDPC の符号検査と BSC 復号を記録する．

学習はしない．合格基準は ε = 0 の完全復元だけで，高い ε の失敗率には閾値を置かない．
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ldpc import (
    apply_bsc,
    count_4_cycles,
    decode_codewords,
    encode_messages,
    extract_messages,
    gf2_rank,
    load_parity_check,
    prepare_rate_half_code,
)

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "ex003_binary_mnist_figure3" / "ldpc_verify"
CHANNEL_EPS = (0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
N_TRIALS = 2000
MESSAGE_SEED = 0


def binary_entropy(probability: float) -> float:
    """二値エントロピーを返す．

    Args:
        probability (float): 0 以上 1 以下の確率．

    Returns:
        float: bit 単位のエントロピー．
    """
    if probability <= 0.0 or probability >= 1.0:
        return 0.0
    return float(
        -probability * np.log2(probability) - (1.0 - probability) * np.log2(1.0 - probability)
    )


def bsc_capacity(eps: float) -> float:
    """BSC の通信路容量 1 - H(ε) を返す．

    Args:
        eps (float): 反転確率．

    Returns:
        float: 1 ビットあたりの容量．
    """
    return 1.0 - binary_entropy(eps)


def shannon_crossover(rate: float) -> float:
    """容量が rate になる BSC の反転確率を返す．

    Args:
        rate (float): 目標の通信路容量．

    Returns:
        float: 反転確率．
    """
    low = 0.0
    high = 0.5
    for _ in range(60):
        mid = 0.5 * (low + high)
        if bsc_capacity(mid) > rate:
            low = mid
        else:
            high = mid
    return high


def _finite_mean(values: np.ndarray) -> float | None:
    """空配列では None を返す．

    Args:
        values (np.ndarray): 平均する値．

    Returns:
        float | None: 平均．
    """
    if values.size == 0:
        return None
    return float(values.mean())


def structural_report(code: dict[str, Path | int], parity: np.ndarray, work_dir: Path) -> dict:
    """H の階数，列重み，生成行列との関係を調べる．

    Args:
        code (dict[str, Path | int]): 符号ファイル．
        parity (np.ndarray): 検査行列．
        work_dir (Path): 基底ベクトル符号化の作業場所．

    Returns:
        dict: JSON に書ける検査結果．
    """
    n_checks, n_bits = parity.shape
    n_source = int(code["n_source"])
    column_weights = parity.sum(axis=0)
    row_weights = parity.sum(axis=1)
    basis = np.eye(n_source, dtype=np.uint8)
    generator_rows = encode_messages(basis, code, work_dir / "basis")
    basis_syndrome = (generator_rows @ parity.T) % 2
    generator = np.random.default_rng(0)
    left = generator.integers(0, 2, size=(32, n_source), dtype=np.uint8)
    right = generator.integers(0, 2, size=(32, n_source), dtype=np.uint8)
    encoded_left = encode_messages(left, code, work_dir / "linear_left")
    encoded_right = encode_messages(right, code, work_dir / "linear_right")
    encoded_sum = encode_messages((left + right) % 2, code, work_dir / "linear_sum")
    systematic = []
    for bit in range(n_source):
        target = np.eye(n_source, dtype=np.uint8)[bit][:, None]
        columns = np.flatnonzero(np.all(generator_rows == target, axis=0))
        systematic.append(int(columns.size))
    return {
        "n_checks": int(n_checks),
        "n_bits": int(n_bits),
        "n_source": n_source,
        "rank": int(gf2_rank(parity)),
        "column_weight_min": int(column_weights.min()),
        "column_weight_max": int(column_weights.max()),
        "row_weight_min": int(row_weights.min()),
        "row_weight_max": int(row_weights.max()),
        "row_weight_mean": float(row_weights.mean()),
        "n_4_cycles": int(count_4_cycles(parity)),
        "basis_syndrome_nonzero": int(np.count_nonzero(basis_syndrome)),
        "encoding_linear": bool(np.array_equal((encoded_left + encoded_right) % 2, encoded_sum)),
        "systematic_column_counts": systematic,
        "bsc_capacity_eps_0.1": bsc_capacity(0.1),
        "shannon_crossover_rate_half": shannon_crossover(0.5),
    }


def evaluate_channel(
    eps: float,
    n_trials: int,
    code: dict[str, Path | int],
    parity: np.ndarray,
    seed: int,
    work_dir: Path,
    max_iterations: int,
) -> dict:
    """ランダム情報を符号化し，BSC のあと復号する．

    Args:
        eps (float): 反転確率．復号器にも同じ値を渡す．
        n_trials (int): ブロック数．
        code (dict[str, Path | int]): 符号ファイル．
        parity (np.ndarray): 検査行列．
        seed (int): 情報ビットと BSC のシード．
        work_dir (Path): 中間ファイル．
        max_iterations (int): BP の最大反復．負なら早期停止をしない．

    Returns:
        dict: 成立率，誤り率，反復回数．
    """
    messages = np.random.default_rng(seed).integers(
        0, 2, size=(n_trials, int(code["n_source"])), dtype=np.uint8
    )
    encoded = encode_messages(messages, code, work_dir)
    encoded_syndrome = (encoded @ parity.T) % 2
    received = apply_bsc(encoded, eps, seed=seed + 17)
    decoded, stats = decode_codewords(received, code, eps, work_dir, max_iterations)
    decoded_path = work_dir / ("received.txt" if eps <= 0.0 else "decoded.txt")
    recovered = extract_messages(decoded_path, code, work_dir)
    decoded_syndrome = (decoded @ parity.T) % 2
    syndrome_ok = decoded_syndrome.sum(axis=1) == 0
    tool_valid = np.asarray(stats["valid"], dtype=np.uint8) == 1
    iterations = np.asarray(stats["iterations"], dtype=np.float64)
    info_errors = recovered != messages
    codeword_errors = decoded != encoded
    invalid = ~syndrome_ok
    return {
        "eps": float(eps),
        "n_trials": int(n_trials),
        "max_iterations": int(max_iterations),
        "early_stop": bool(max_iterations > 0),
        "encoded_syndrome_ok_rate": float(np.mean(encoded_syndrome.sum(axis=1) == 0)),
        "check_satisfied_rate": float(np.mean(syndrome_ok)),
        "tool_valid_rate": float(np.mean(tool_valid)),
        "valid_flag_matches_syndrome": bool(np.array_equal(syndrome_ok, tool_valid)),
        "codeword_block_error_rate": float(np.mean(np.any(codeword_errors, axis=1))),
        "info_bit_error_rate": float(np.mean(info_errors)),
        "info_block_error_rate": float(np.mean(np.any(info_errors, axis=1))),
        "channel_bit_error_rate": float(np.mean(received != encoded)),
        "mean_iterations": float(iterations.mean()),
        "mean_iterations_when_valid": _finite_mean(iterations[syndrome_ok]),
        "mean_iterations_when_invalid": _finite_mean(iterations[invalid]),
        "n_invalid": int(np.sum(invalid)),
        "info_bit_error_rate_when_valid": _finite_mean(info_errors[syndrome_ok]),
        "info_bit_error_rate_when_invalid": _finite_mean(info_errors[invalid]),
        "invalid_blocks_still_extracted": bool(recovered.shape == messages.shape),
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    """辞書の列を CSV にする．

    Args:
        path (Path): 出力先．
        rows (list[dict]): 同じキーを持つ行．

    Returns:
        None
    """
    keys = list(rows[0].keys())
    lines = [",".join(keys)]
    for row in rows:
        cells = []
        for key in keys:
            value = row[key]
            cells.append("" if value is None else str(value))
        lines.append(",".join(cells))
    path.write_text("\n".join(lines) + "\n")


def _plot_rates(rows: list[dict], path: Path) -> None:
    """成立率と誤り率を ε に対して描く．

    Args:
        rows (list[dict]): 通信路ごとの結果．
        path (Path): PNG の出力先．

    Returns:
        None
    """
    eps = [row["eps"] for row in rows]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(eps, [row["check_satisfied_rate"] for row in rows], marker="o", label="Checks satisfied")
    ax.plot(eps, [row["info_bit_error_rate"] for row in rows], marker="s", label="Info BER")
    ax.plot(eps, [row["codeword_block_error_rate"] for row in rows], marker="^", label="Codeword BLER")
    ax.set_xlabel("Bit-flip probability (ε)")
    ax.set_ylabel("Rate")
    ax.set_xlim(-0.02, 0.52)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """符号検査と ε ごとの復号を実行して保存する．"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    code = prepare_rate_half_code()
    parity = load_parity_check(Path(code["pchk"]))
    structure = structural_report(code, parity, OUTPUT_DIR / "structure")
    (OUTPUT_DIR / "structure.json").write_text(json.dumps(structure, indent=2) + "\n")
    rows = []
    for eps in CHANNEL_EPS:
        label = f"eps{eps:.2f}".replace(".", "p")
        row = evaluate_channel(
            eps,
            N_TRIALS,
            code,
            parity,
            MESSAGE_SEED,
            OUTPUT_DIR / "work" / label,
            max_iterations=50,
        )
        rows.append(row)
        print(
            f"ε={eps:.2f} checks={row['check_satisfied_rate']:.4f} "
            f"info_ber={row['info_bit_error_rate']:.4f} "
            f"bler={row['codeword_block_error_rate']:.4f} "
            f"iters={row['mean_iterations']:.2f}"
        )
    fixed = evaluate_channel(
        0.1,
        N_TRIALS,
        code,
        parity,
        MESSAGE_SEED,
        OUTPUT_DIR / "work" / "eps0p10_fixed50",
        max_iterations=-50,
    )
    early = next(row for row in rows if np.isclose(row["eps"], 0.1))
    _write_csv(OUTPUT_DIR / "channel_sweep.csv", rows)
    _write_csv(OUTPUT_DIR / "stopping_compare.csv", [early, fixed])
    (OUTPUT_DIR / "channel_sweep.json").write_text(json.dumps(rows, indent=2) + "\n")
    (OUTPUT_DIR / "stopping_compare.json").write_text(
        json.dumps({"early_stop_50": early, "fixed_50": fixed}, indent=2) + "\n"
    )
    _plot_rates(rows, OUTPUT_DIR / "channel_sweep.png")


if __name__ == "__main__":
    main()
