"""Radford Neal LDPC-codes の準備とデコード実行ラッパ．"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LDPC_DIR = ROOT / "third_party" / "LDPC-codes"
WORK_DIR = ROOT / "datasets" / "ex002_omniglot_decode_timing" / "ldpc"

# Neal の transmit/decode は 0 < ε < 1 のみ受理する
_NEAL_BSC_EPS_MIN = 1e-6
_NEAL_BSC_EPS_MAX = 1.0 - 1e-6


def clip_bsc_noise_for_neal(bsc_noise: float) -> float:
    """Neal LDPC ツールが受理する BSC 誤り率へクリップする．

    Args:
        bsc_noise (float): 目標 BSC 誤り率．

    Returns:
        float: (0, 1) に収めた誤り率．
    """
    return float(min(max(bsc_noise, _NEAL_BSC_EPS_MIN), _NEAL_BSC_EPS_MAX))


def _bin(name: str) -> Path:
    """LDPC ツールの実行ファイルパスを返す．

    Args:
        name (str): ツール名（例: decode）．

    Returns:
        Path: 実行ファイルパス．
    """
    path = LDPC_DIR / name
    if not path.is_file():
        raise FileNotFoundError(
            f"LDPC ツールが見つかりません: {path}．"
            f"`cd {LDPC_DIR} && make` を実行してください．"
        )
    return path


def ensure_ldpc_built() -> bool:
    """LDPC-codes がビルド済みか確認し，未ビルドなら make する．

    Returns:
        bool: ビルド成功なら True．
    """
    required = ["make-ldpc", "make-gen", "rand-src", "encode", "transmit", "decode"]
    if all((LDPC_DIR / name).is_file() for name in required):
        return True
    if not LDPC_DIR.is_dir():
        return False
    result = subprocess.run(
        ["make", "-j"],
        cwd=LDPC_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0 and all((LDPC_DIR / name).is_file() for name in required)


def prepare_code(
    n_bits: int = 200,
    n_checks: int = 100,
    seed: int = 1,
    work_dir: Path | None = None,
) -> dict[str, Path]:
    """rate-1/2 正則 LDPC 符号と生成行列を準備する．

    Args:
        n_bits (int): 符号長 N（送信ビット数）．既定は200．
        n_checks (int): パリティ検査数 M．既定は100．
        seed (int): make-ldpc の乱数シード．既定は1．
        work_dir (Path | None): 作業ディレクトリ．既定は datasets/ex002.../ldpc．

    Returns:
        dict[str, Path]: pchk / gen ファイルパスを含む辞書．
    """
    if work_dir is None:
        work_dir = WORK_DIR
    work_dir.mkdir(parents=True, exist_ok=True)
    pchk = work_dir / f"n{n_bits}_m{n_checks}.pchk"
    gen = work_dir / f"n{n_bits}_m{n_checks}.gen"
    if pchk.is_file() and gen.is_file():
        return {"pchk": pchk, "gen": gen, "work_dir": work_dir}

    # 正則 LDPC: 列重み3，4-cycle除去（論文 Supplemental B.2）
    subprocess.run(
        [
            str(_bin("make-ldpc")),
            str(pchk),
            str(n_checks),
            str(n_bits),
            str(seed),
            "evenboth",
            "3",
            "no4cycle",
        ],
        check=True,
        cwd=LDPC_DIR,
    )
    subprocess.run(
        [str(_bin("make-gen")), str(pchk), str(gen), "dense"],
        check=True,
        cwd=LDPC_DIR,
    )
    return {"pchk": pchk, "gen": gen, "work_dir": work_dir}


def prepare_received_blocks(
    n_blocks: int,
    n_bits: int = 200,
    n_checks: int = 100,
    bsc_noise: float = 0.1,
    seed: int = 1,
    work_dir: Path | None = None,
) -> dict[str, Path]:
    """ランダムメッセージを符号化・BSC伝送し，受信語ファイルを用意する．

    Args:
        n_blocks (int): ブロック数（バッチサイズに対応）．
        n_bits (int): 符号長 N．既定は200．
        n_checks (int): パリティ数 M．既定は100．
        bsc_noise (float): BSC 誤り率．既定は0.1．
        seed (int): 乱数シード．既定は1．
        work_dir (Path | None): 作業ディレクトリ．

    Returns:
        dict[str, Path]: pchk / rec 等のパスを含む辞書．
    """
    code = prepare_code(n_bits=n_bits, n_checks=n_checks, seed=seed, work_dir=work_dir)
    work_dir = code["work_dir"]
    msg_len = n_bits - n_checks
    tag = f"n{n_bits}_m{n_checks}_b{n_blocks}_eps{bsc_noise}"
    src = work_dir / f"{tag}.src"
    enc = work_dir / f"{tag}.enc"
    rec = work_dir / f"{tag}.rec"
    if rec.is_file():
        return {**code, "src": src, "enc": enc, "rec": rec, "msg_len": msg_len}

    subprocess.run(
        [str(_bin("rand-src")), str(src), str(seed), f"{msg_len}x{n_blocks}"],
        check=True,
        cwd=LDPC_DIR,
    )
    subprocess.run(
        [
            str(_bin("encode")),
            str(code["pchk"]),
            str(code["gen"]),
            str(src),
            str(enc),
        ],
        check=True,
        cwd=LDPC_DIR,
    )
    # ε=0 は transmit が拒否するため，符号語をそのまま受信語とする
    if bsc_noise <= 0.0:
        shutil.copyfile(enc, rec)
    else:
        subprocess.run(
            [
                str(_bin("transmit")),
                str(enc),
                str(rec),
                str(seed),
                "bsc",
                str(clip_bsc_noise_for_neal(bsc_noise)),
            ],
            check=True,
            cwd=LDPC_DIR,
        )
    return {**code, "src": src, "enc": enc, "rec": rec, "msg_len": msg_len}


def run_ldpc_decode(
    pchk: Path,
    rec: Path,
    decoded: Path,
    bsc_noise: float = 0.1,
    max_iterations: int = 50,
) -> None:
    """LDPC belief propagation デコードを1回実行する．

    Args:
        pchk (Path): パリティ検査行列ファイル．
        rec (Path): 受信語ファイル．
        decoded (Path): デコード結果の出力先．
        bsc_noise (float): BSC 誤り率（尤度計算用）．既定は0.1．
        max_iterations (int): BP 最大反復数．既定は50．

    Returns:
        None
    """
    decoded.parent.mkdir(parents=True, exist_ok=True)
    # 既存出力があると追記になる場合があるため削除
    if decoded.is_file():
        decoded.unlink()
    decode_noise = clip_bsc_noise_for_neal(bsc_noise)
    subprocess.run(
        [
            str(_bin("decode")),
            str(pchk),
            str(rec),
            str(decoded),
            "bsc",
            str(decode_noise),
            "prprp",
            str(max_iterations),
        ],
        check=True,
        cwd=LDPC_DIR,
        capture_output=True,
        text=True,
    )


def ldpc_available() -> bool:
    """C 実装の LDPC デコーダが利用可能かを返す．

    Returns:
        bool: 利用可能なら True．
    """
    try:
        return ensure_ldpc_built()
    except OSError:
        return False


def clean_decoded(path: Path) -> None:
    """デコード出力ファイルを削除する．

    Args:
        path (Path): 削除対象．

    Returns:
        None
    """
    if path.is_file():
        path.unlink()


def copy_tools_hint() -> str:
    """セットアップ失敗時のヒント文字列を返す．

    Returns:
        str: ヒント．
    """
    return (
        f"LDPC-codes を {LDPC_DIR} に配置し `make` してください．"
        f"存在確認: {LDPC_DIR.exists()}，make: {shutil.which('make')}"
    )
