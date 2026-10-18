"""レート 1/2 LDPC の符号化と belief propagation 復号．

Radford Neal の LDPC-codes を呼ぶ．論文 Supplemental B.2 の手順に合わせ，
列重み 3，長さ 4 の閉路を除いた検査行列を `make-ldpc` で作り，
`make-gen` は dense，復号は `prprp` である．
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LDPC_DIR = ROOT / "third_party" / "LDPC-codes"
CODE_DIR = ROOT / "datasets" / "ex003_binary_mnist_figure3" / "ldpc"

# 論文 Figure 3 右は Omniglot の LDPC を 50 反復としている．
# Binary MNIST の歪み実験に反復回数の指定は無いため，同じ 50 を使う．
DEFAULT_ITERATIONS = 50
CODE_SEED = 1
_NEAL_EPS_MIN = 1e-6
_NEAL_EPS_MAX = 1.0 - 1e-6


def _tool(name: str) -> Path:
    """LDPC ツールのパスを返す．

    Args:
        name (str): 実行ファイル名．

    Returns:
        Path: 実行ファイル．
    """
    path = LDPC_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"LDPC ツールがありません: {path}")
    return path


def prepare_rate_half_code(
    n_transmitted: int = 100,
    n_source: int = 50,
    seed: int = CODE_SEED,
    work_dir: Path = CODE_DIR,
) -> dict[str, Path | int]:
    """レート 1/2 の LDPC 符号を用意する．

    Args:
        n_transmitted (int): 送信ビット数．既定は 100．
        n_source (int): 情報ビット数．既定は 50．
        seed (int): `make-ldpc` のシード．学習 seed とは別である．
        work_dir (Path): 符号ファイルの保存先．

    Returns:
        dict[str, Path | int]: pchk，gen，検査数，符号長．
    """
    n_checks = n_transmitted - n_source
    if n_checks <= 0:
        raise ValueError("検査ビット数が非正です")
    work_dir.mkdir(parents=True, exist_ok=True)
    pchk = work_dir / f"n{n_transmitted}_m{n_checks}_s{seed}.pchk"
    gen = work_dir / f"n{n_transmitted}_m{n_checks}_s{seed}.gen"
    if not (pchk.is_file() and gen.is_file()):
        subprocess.run(
            [
                str(_tool("make-ldpc")),
                str(pchk),
                str(n_checks),
                str(n_transmitted),
                str(seed),
                "evenboth",
                "3",
                "no4cycle",
            ],
            check=True,
            cwd=LDPC_DIR,
        )
        subprocess.run(
            [str(_tool("make-gen")), str(pchk), str(gen), "dense"],
            check=True,
            cwd=LDPC_DIR,
        )
    return {
        "pchk": pchk,
        "gen": gen,
        "n_checks": n_checks,
        "n_transmitted": n_transmitted,
        "n_source": n_source,
        "seed": seed,
    }


def write_blocks(path: Path, blocks: np.ndarray) -> None:
    """0/1 ブロックを Neal のテキスト形式で書く．

    Args:
        path (Path): 出力先．
        blocks (np.ndarray): 形状 (N, L) の 0/1．

    Returns:
        None
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for row in np.asarray(blocks):
        lines.append("".join("1" if int(bit) else "0" for bit in row))
    path.write_text("\n".join(lines) + "\n")


def read_blocks(path: Path, n_bits: int) -> np.ndarray:
    """0/1 テキストを (N, n_bits) に戻す．

    Args:
        path (Path): 入力ファイル．
        n_bits (int): 1 ブロックのビット数．

    Returns:
        np.ndarray: 形状 (N, n_bits) の uint8．
    """
    digits = [char for char in path.read_text() if char in "01"]
    if len(digits) % n_bits != 0:
        raise ValueError(f"ビット数が {n_bits} の倍数ではありません: {path} ({len(digits)})")
    values = np.fromiter((1 if char == "1" else 0 for char in digits), dtype=np.uint8, count=len(digits))
    return values.reshape(-1, n_bits)


def apply_bsc(codewords: np.ndarray, eps: float, seed: int) -> np.ndarray:
    """各ビットを確率 ε で反転する．

    Args:
        codewords (np.ndarray): 形状 (N, L) の 0/1．
        eps (float): ビット反転確率．
        seed (int): NumPy 生成器のシード．

    Returns:
        np.ndarray: 形状 (N, L) の受信語．
    """
    words = np.asarray(codewords, dtype=np.uint8).copy()
    if eps <= 0.0:
        return words
    if eps >= 1.0:
        return np.bitwise_xor(words, np.uint8(1))
    generator = np.random.default_rng(seed)
    flips = generator.random(words.shape) < eps
    return np.bitwise_xor(words, flips.astype(np.uint8))


def encode_messages(messages: np.ndarray, code: dict[str, Path | int], work_dir: Path) -> np.ndarray:
    """情報ビットを LDPC 符号語にする．

    Args:
        messages (np.ndarray): 形状 (N, n_source) の 0/1．
        code (dict[str, Path | int]): `prepare_rate_half_code` の戻り値．
        work_dir (Path): 中間ファイルの置き場．

    Returns:
        np.ndarray: 形状 (N, n_transmitted) の符号語．
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    src = work_dir / "source.txt"
    enc = work_dir / "encoded.txt"
    write_blocks(src, messages)
    subprocess.run(
        [
            str(_tool("encode")),
            str(code["pchk"]),
            str(code["gen"]),
            str(src),
            str(enc),
        ],
        check=True,
        cwd=LDPC_DIR,
        capture_output=True,
        text=True,
    )
    n_transmitted = int(code["n_transmitted"])
    encoded = read_blocks(enc, n_transmitted)
    if encoded.shape[0] != messages.shape[0]:
        raise RuntimeError(f"符号語ブロック数が一致しません: {encoded.shape} / {messages.shape}")
    return encoded


def bsc_likelihood_ratio(received_bit: int, eps: float) -> float:
    """受信ビットに対する「送信ビットが 1」の尤度比を返す．

    Neal の `decode.c` と同じ式である．受信が 1 なら (1-ε)/ε，受信が 0 なら ε/(1-ε)．
    ε < 0.5 では，この比が 1 以上になるのは受信が 1 のときだけである．

    Args:
        received_bit (int): 受信ビット．0 または 1．
        eps (float): BSC の反転確率．0 と 1 は除く．

    Returns:
        float: 送信ビットが 1 である尤度比．
    """
    if not 0.0 < eps < 1.0:
        raise ValueError(f"尤度比は 0 < ε < 1 で定義する: {eps}")
    bit = int(received_bit)
    if bit == 1:
        return (1.0 - eps) / eps
    if bit == 0:
        return eps / (1.0 - eps)
    raise ValueError(f"受信ビットは 0 または 1 です: {received_bit}")


def hard_bit_from_likelihood_ratio(ratio: float) -> int:
    """尤度比が 1 以上なら 1 と判定する．

    Args:
        ratio (float): 送信ビットが 1 である尤度比．

    Returns:
        int: 初期硬判定．`dec.c` の `lratio >= 1` と同じ．
    """
    return 1 if ratio >= 1.0 else 0


def gf2_rank(matrix: np.ndarray) -> int:
    """GF(2) 上の行列階数を返す．

    Args:
        matrix (np.ndarray): 0/1 行列．

    Returns:
        int: 階数．
    """
    reduced = (np.asarray(matrix) % 2).astype(np.uint8).copy()
    n_rows, n_cols = reduced.shape
    rank = 0
    col = 0
    while rank < n_rows and col < n_cols:
        pivot = next((row for row in range(rank, n_rows) if reduced[row, col] == 1), None)
        if pivot is None:
            col += 1
            continue
        if pivot != rank:
            reduced[[rank, pivot]] = reduced[[pivot, rank]]
        for row in range(n_rows):
            if row != rank and reduced[row, col] == 1:
                reduced[row] = np.bitwise_xor(reduced[row], reduced[rank])
        rank += 1
        col += 1
    return rank


def load_parity_check(pchk: Path) -> np.ndarray:
    """検査行列を alist 経由で読み，0/1 行列にする．

    Args:
        pchk (Path): Neal 形式の検査行列．

    Returns:
        np.ndarray: 形状 (n_checks, n_bits) の uint8 行列．
    """
    with tempfile.TemporaryDirectory() as tmp:
        alist = Path(tmp) / "code.alist"
        subprocess.run(
            [str(_tool("pchk-to-alist")), str(pchk), str(alist)],
            check=True,
            cwd=LDPC_DIR,
            capture_output=True,
            text=True,
        )
        lines = [line for line in alist.read_text().splitlines() if line.strip()]
    n_checks, n_bits = (int(value) for value in lines[0].split())
    row_weights = [int(value) for value in lines[2].split()]
    col_weights = [int(value) for value in lines[3].split()]
    if len(row_weights) != n_checks or len(col_weights) != n_bits:
        raise RuntimeError(f"alist の次数長が一致しません: {len(row_weights)}, {len(col_weights)}")
    matrix = np.zeros((n_checks, n_bits), dtype=np.uint8)
    for row, line in enumerate(lines[4 : 4 + n_checks]):
        columns = [int(value) for value in line.split() if int(value) != 0]
        if len(columns) != row_weights[row]:
            raise RuntimeError(f"行 {row} の重みが一致しません")
        for column in columns:
            matrix[row, column - 1] = 1
    if not np.array_equal(matrix.sum(axis=0), np.asarray(col_weights)):
        raise RuntimeError("列重みが alist と一致しません")
    if not np.array_equal(matrix.sum(axis=1), np.asarray(row_weights)):
        raise RuntimeError("行重みが alist と一致しません")
    return matrix


def count_4_cycles(parity: np.ndarray) -> int:
    """行の対が 2 列以上を共有する箇所を，4-cycle の個数として数える．

    Args:
        parity (np.ndarray): 検査行列．

    Returns:
        int: 4-cycle の数．
    """
    rows = [np.flatnonzero(parity[row]) for row in range(parity.shape[0])]
    cycles = 0
    for left in range(len(rows)):
        for right in range(left + 1, len(rows)):
            shared = np.intersect1d(rows[left], rows[right], assume_unique=True)
            if shared.size >= 2:
                cycles += shared.size * (shared.size - 1) // 2
    return cycles


def _parse_decode_trace(stdout: str) -> dict[str, float | np.ndarray]:
    """`decode -t` の表から成否を数える．

    Args:
        stdout (str): 標準出力．

    Returns:
        dict[str, float | np.ndarray]: ブロック数，無効数，平均反復，ブロックごとの反復と valid．
    """
    iterations: list[float] = []
    valid: list[int] = []
    for line in stdout.splitlines():
        parts = line.split()
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        iterations.append(float(parts[1]))
        valid.append(int(parts[2]))
    n_blocks = len(iterations)
    iteration_array = np.asarray(iterations, dtype=np.float64)
    valid_array = np.asarray(valid, dtype=np.uint8)
    n_invalid = int(np.sum(valid_array == 0)) if n_blocks else 0
    return {
        "n_blocks": float(n_blocks),
        "n_invalid": float(n_invalid),
        "mean_iterations": float(iteration_array.mean()) if n_blocks else 0.0,
        "iterations": iteration_array,
        "valid": valid_array,
    }


def decode_codewords(
    received: np.ndarray,
    code: dict[str, Path | int],
    eps: float,
    work_dir: Path,
    max_iterations: int = DEFAULT_ITERATIONS,
) -> tuple[np.ndarray, dict[str, float | np.ndarray]]:
    """受信語を belief propagation で復号し，符号語長の硬判定を返す．

    ε = 0 では Neal の `decode` が誤り率 0 を拒否するため，受信語をそのまま復号結果とする．
    正の最大反復では，検査を満たした時点で停止する．負の値は絶対値回だけ必ず反復する．
    検査を満たさないブロックも，ビットは捨てずにファイルへ書く．

    Args:
        received (np.ndarray): 形状 (N, n_transmitted) の受信語．
        code (dict[str, Path | int]): 符号ファイル．
        eps (float): 復号器へ渡す BSC 誤り率．
        work_dir (Path): 中間ファイルの置き場．
        max_iterations (int): BP の最大反復．既定は 50．負なら早期停止をしない．

    Returns:
        tuple[np.ndarray, dict[str, float | np.ndarray]]: 復号語と，valid と反復の配列を含む統計．
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    rec = work_dir / "received.txt"
    dec = work_dir / "decoded.txt"
    write_blocks(rec, received)
    n_blocks = int(received.shape[0])
    if eps <= 0.0:
        decoded = np.array(received, dtype=np.uint8, copy=True)
        stats: dict[str, float | np.ndarray] = {
            "n_blocks": float(n_blocks),
            "n_invalid": 0.0,
            "mean_iterations": 0.0,
            "iterations": np.zeros(n_blocks, dtype=np.float64),
            "valid": np.ones(n_blocks, dtype=np.uint8),
        }
        return decoded, stats
    channel_eps = min(max(eps, _NEAL_EPS_MIN), _NEAL_EPS_MAX)
    result = subprocess.run(
        [
            str(_tool("decode")),
            "-t",
            str(code["pchk"]),
            str(rec),
            str(dec),
            "bsc",
            str(channel_eps),
            "prprp",
            str(max_iterations),
        ],
        check=True,
        cwd=LDPC_DIR,
        capture_output=True,
        text=True,
    )
    stats = _parse_decode_trace(result.stdout)
    decoded = read_blocks(dec, int(code["n_transmitted"]))
    if decoded.shape[0] != n_blocks or int(stats["n_blocks"]) != n_blocks:
        raise RuntimeError(f"復号ブロック数が一致しません: {decoded.shape} / {n_blocks}")
    return decoded, stats


def extract_messages(decoded_path: Path, code: dict[str, Path | int], work_dir: Path) -> np.ndarray:
    """復号語から情報ビットを取り出す．

    Args:
        decoded_path (Path): 復号語ファイル．
        code (dict[str, Path | int]): 符号ファイル．
        work_dir (Path): 抽出ファイルの置き場．

    Returns:
        np.ndarray: 形状 (N, n_source) の情報ビット．
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    extracted = work_dir / "extracted.txt"
    subprocess.run(
        [str(_tool("extract")), str(code["gen"]), str(decoded_path), str(extracted)],
        check=True,
        cwd=LDPC_DIR,
        capture_output=True,
        text=True,
    )
    return read_blocks(extracted, int(code["n_source"]))


def decode_received(
    received: np.ndarray,
    code: dict[str, Path | int],
    eps: float,
    work_dir: Path,
    max_iterations: int = DEFAULT_ITERATIONS,
) -> tuple[np.ndarray, dict[str, float]]:
    """受信語を belief propagation で復号し，情報ビットを取り出す．

    ε = 0 では Neal の `decode` が誤り率 0 を拒否するため，符号語をそのまま抽出する．
    復号が検査方程式を満たさないブロックも，出力されたビットを捨てずに数だけ記録する．

    Args:
        received (np.ndarray): 形状 (N, n_transmitted) の受信語．
        code (dict[str, Path | int]): 符号ファイル．
        eps (float): 復号器へ渡す BSC 誤り率．
        work_dir (Path): 中間ファイルの置き場．
        max_iterations (int): BP の最大反復．既定は 50．

    Returns:
        tuple[np.ndarray, dict[str, float]]: 情報ビット (N, n_source) と復号統計．
    """
    _decoded, stats = decode_codewords(received, code, eps, work_dir, max_iterations)
    decoded_path = work_dir / ("received.txt" if eps <= 0.0 else "decoded.txt")
    messages = extract_messages(decoded_path, code, work_dir)
    if messages.shape[0] != received.shape[0]:
        raise RuntimeError(f"抽出ブロック数が一致しません: {messages.shape} / {received.shape}")
    summary = {
        "n_blocks": float(stats["n_blocks"]),
        "n_invalid": float(stats["n_invalid"]),
        "mean_iterations": float(stats["mean_iterations"]),
    }
    return messages, summary
