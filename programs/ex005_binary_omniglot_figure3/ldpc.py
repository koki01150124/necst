"""200 bit，レート 1/2 の LDPC．

ex003 の `ldpc.py`（Radford Neal の LDPC-codes を呼ぶ実装）をそのまま読み込み，
ex004 で生成した検査行列 `n200_m100_s1` を読み取り専用で使う．
符号ファイルは再生成せず，SHA-256 が ex004 の生成時と一致することを確認してから返す．
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from model import EX003_DIR, _load_module

ROOT = Path(__file__).resolve().parents[2]
EX004_CODE_DIR = ROOT / "datasets" / "ex004_omniglot_decode_time" / "ldpc"
N_TRANSMITTED = 200
N_SOURCE = 100
CODE_SHA256 = {
    "pchk": "9524769590df531244e1b33756b7ac970f0bfd65eebf7db2ede4beb3d4aea85b",
    "gen": "08b3b0bbecc22f961c0db6539c6202030050e6fab8955ecf7ad8f665132dbffd",
}

_ex003_ldpc = _load_module("ex003_ldpc", EX003_DIR / "ldpc.py")

DEFAULT_ITERATIONS = _ex003_ldpc.DEFAULT_ITERATIONS
apply_bsc = _ex003_ldpc.apply_bsc
encode_messages = _ex003_ldpc.encode_messages
decode_codewords = _ex003_ldpc.decode_codewords
decode_received = _ex003_ldpc.decode_received
load_parity_check = _ex003_ldpc.load_parity_check
gf2_rank = _ex003_ldpc.gf2_rank
count_4_cycles = _ex003_ldpc.count_4_cycles


def _sha256(path: Path) -> str:
    """ファイルの SHA-256 を返す．

    Args:
        path (Path): 対象ファイル．

    Returns:
        str: 16進文字列．
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_code() -> dict[str, Path | int]:
    """ex004 の 200 bit 符号を返す．ファイルが無いか改変されていれば例外にする．

    Returns:
        dict[str, Path | int]: pchk，gen，n_checks，n_transmitted，n_source，seed．
    """
    pchk = EX004_CODE_DIR / f"n{N_TRANSMITTED}_m{N_TRANSMITTED - N_SOURCE}_s{_ex003_ldpc.CODE_SEED}.pchk"
    gen = pchk.with_suffix(".gen")
    for kind, path in (("pchk", pchk), ("gen", gen)):
        if not path.is_file():
            raise FileNotFoundError(f"ex004 の LDPC 符号がありません: {path}")
        digest = _sha256(path)
        if digest != CODE_SHA256[kind]:
            raise RuntimeError(f"LDPC 符号 {path.name} の SHA-256 が ex004 と一致しません: {digest}")
    return _ex003_ldpc.prepare_rate_half_code(
        n_transmitted=N_TRANSMITTED,
        n_source=N_SOURCE,
        work_dir=EX004_CODE_DIR,
    )


def code_fingerprint() -> dict[str, str]:
    """符号ファイルの SHA-256 を返す．

    Returns:
        dict[str, str]: pchk と gen のハッシュ．
    """
    code = prepare_code()
    return {"pchk": _sha256(Path(code["pchk"])), "gen": _sha256(Path(code["gen"]))}
