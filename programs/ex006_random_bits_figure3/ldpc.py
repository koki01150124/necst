"""50 bit，レート 1/2 の LDPC．

ex003 の `ldpc.py`（Radford Neal の LDPC-codes を呼ぶ実装）をそのまま読み込み，
Random bits 用に新しい 25 × 50 の検査行列を作る．構成方針は ex003，ex004 と同じで，
`make-ldpc ... evenboth 3 no4cycle` で列重み 3 とし，`make-gen ... dense` で生成行列を作る．

25 × 50 では `make-ldpc` の 4-cycle 除去が seed によっては完了しない（seed 1 では 20 個残る）．
そのため，符号の seed は「1 から昇順に試し，列重み 3，4-cycle 0，GF(2) 上の階数 25 をすべて
満たす最初の seed」とする．この規則は検査行列の構造だけで決まり，再構成誤差は見ない．
走査結果は `seed_scan.json` に，採用した符号の SHA-256 は `code_fingerprint.json` に保存する．

    python ldpc.py   # 符号の生成と検証結果の保存
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import EX003_DIR, _load_module  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "datasets" / "ex006_random_bits_figure3" / "ldpc"
N_TRANSMITTED = 50
N_SOURCE = 25
N_CHECKS = N_TRANSMITTED - N_SOURCE
COLUMN_WEIGHT = 3
MAX_SEED = 200

_ex003_ldpc = _load_module("ex003_ldpc", EX003_DIR / "ldpc.py")

DEFAULT_ITERATIONS = _ex003_ldpc.DEFAULT_ITERATIONS
apply_bsc = _ex003_ldpc.apply_bsc
encode_messages = _ex003_ldpc.encode_messages
decode_codewords = _ex003_ldpc.decode_codewords
extract_messages = _ex003_ldpc.extract_messages
load_parity_check = _ex003_ldpc.load_parity_check
gf2_rank = _ex003_ldpc.gf2_rank
count_4_cycles = _ex003_ldpc.count_4_cycles
bsc_likelihood_ratio = _ex003_ldpc.bsc_likelihood_ratio
hard_bit_from_likelihood_ratio = _ex003_ldpc.hard_bit_from_likelihood_ratio


def _sha256(path: Path) -> str:
    """ファイルの SHA-256 を返す．

    Args:
        path (Path): 対象ファイル．

    Returns:
        str: 16 進文字列．
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_structure(parity: np.ndarray) -> dict[str, object]:
    """検査行列の形状，階数，重み，4-cycle 数をまとめる．

    Args:
        parity (np.ndarray): 形状 (n_checks, n_bits) の 0/1 行列．

    Returns:
        dict[str, object]: shape，rank，column_weights，row_weights，n_4_cycles．
    """
    column_weights = parity.sum(axis=0).astype(int)
    row_weights = parity.sum(axis=1).astype(int)
    return {
        "shape": [int(value) for value in parity.shape],
        "rank": int(gf2_rank(parity)),
        "column_weights": sorted({int(value) for value in column_weights}),
        "row_weight_min": int(row_weights.min()),
        "row_weight_max": int(row_weights.max()),
        "row_weight_mean": float(row_weights.mean()),
        "n_4_cycles": int(count_4_cycles(parity)),
    }


def _acceptable(structure: dict[str, object]) -> bool:
    """採用条件（列重み 3，4-cycle 0，階数 25）を満たすか返す．

    Args:
        structure (dict[str, object]): `code_structure` の戻り値．

    Returns:
        bool: すべて満たせば True．
    """
    return (
        structure["shape"] == [N_CHECKS, N_TRANSMITTED]
        and structure["column_weights"] == [COLUMN_WEIGHT]
        and structure["n_4_cycles"] == 0
        and structure["rank"] == N_CHECKS
    )


def scan_code_seeds(max_seed: int = MAX_SEED) -> tuple[int, list[dict[str, object]]]:
    """seed 1 から昇順に検査行列を作り，採用条件を満たす最初の seed を返す．

    Args:
        max_seed (int): 試す seed の上限．

    Returns:
        tuple[int, list[dict[str, object]]]: 採用した seed と，試した各 seed の構造．
    """
    scanned: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for seed in range(1, max_seed + 1):
            code = _ex003_ldpc.prepare_rate_half_code(N_TRANSMITTED, N_SOURCE, seed=seed, work_dir=Path(tmp))
            structure = {"seed": seed, **code_structure(load_parity_check(Path(code["pchk"])))}
            structure["accepted"] = _acceptable(structure)
            scanned.append(structure)
            if structure["accepted"]:
                return seed, scanned
    raise RuntimeError(f"seed 1〜{max_seed} に採用条件を満たす符号がありません")


def _fingerprint_path() -> Path:
    """符号の SHA-256 を保存する JSON のパスを返す．

    Returns:
        Path: `code_fingerprint.json`．
    """
    return CODE_DIR / "code_fingerprint.json"


def prepare_code() -> dict[str, Path | int]:
    """50 bit 符号を返す．初回は seed を走査して生成し，以後は SHA-256 の一致を確かめる．

    Returns:
        dict[str, Path | int]: pchk，gen，n_checks，n_transmitted，n_source，seed．
    """
    fingerprint = _fingerprint_path()
    if not fingerprint.is_file():
        seed, scanned = scan_code_seeds()
        code = _ex003_ldpc.prepare_rate_half_code(N_TRANSMITTED, N_SOURCE, seed=seed, work_dir=CODE_DIR)
        (CODE_DIR / "seed_scan.json").write_text(json.dumps(scanned, indent=4))
        record = {
            "seed": seed,
            "pchk": Path(code["pchk"]).name,
            "gen": Path(code["gen"]).name,
            "pchk_sha256": _sha256(Path(code["pchk"])),
            "gen_sha256": _sha256(Path(code["gen"])),
        }
        fingerprint.write_text(json.dumps(record, indent=4))
    record = json.loads(fingerprint.read_text())
    code = _ex003_ldpc.prepare_rate_half_code(N_TRANSMITTED, N_SOURCE, seed=int(record["seed"]), work_dir=CODE_DIR)
    for kind in ("pchk", "gen"):
        digest = _sha256(Path(code[kind]))
        if digest != record[f"{kind}_sha256"]:
            raise RuntimeError(f"LDPC 符号 {kind} の SHA-256 が保存値と一致しません: {digest}")
    return code


def generator_matrix(code: dict[str, Path | int], work_dir: Path) -> np.ndarray:
    """単位ベクトルを符号化して，情報ビットから符号語への写像 G（GF(2) 線形）を求める．

    Args:
        code (dict[str, Path | int]): `prepare_code` の戻り値．
        work_dir (Path): 中間ファイルの置き場．

    Returns:
        np.ndarray: 形状 (n_source, n_transmitted) の 0/1 行列．行 i が単位ベクトル e_i の符号語．
    """
    identity = np.eye(int(code["n_source"]), dtype=np.uint8)
    return encode_messages(identity, code, work_dir)


def ldpc_roundtrip(
    source: np.ndarray,
    noise: float,
    eval_seed: int,
    work_dir: Path,
    max_iterations: int = DEFAULT_ITERATIONS,
) -> tuple[np.ndarray, dict[str, object]]:
    """25 bit の情報を 50 bit に符号化し，BSC と BP 復号を経て情報ビットへ戻す．

    検査方程式が成立しないブロックも，復号器が出力したビットから情報ビットを取り出して使う．
    ε = 0 では Neal の `decode` が誤り率 0 を受け付けないため，受信語（= 送信符号語）から抽出する．

    Args:
        source (np.ndarray): 形状 (N, 25) の 0/1．
        noise (float): ε．
        eval_seed (int): BSC のシード．
        work_dir (Path): 中間ファイルの置き場．
        max_iterations (int): BP の最大反復．既定は 50．

    Returns:
        tuple[np.ndarray, dict[str, object]]: 復号後の情報ビット (N, 25) と，
            ブロックごとの valid (N,)，反復回数 (N,)，送信語，受信語，復号語，反転率．
    """
    code = prepare_code()
    if int(source.shape[1]) != N_SOURCE:
        raise RuntimeError(f"情報ビット長が {source.shape[1]} です")
    encoded = encode_messages(source, code, work_dir)
    if encoded.shape[1] != N_TRANSMITTED:
        raise RuntimeError(f"送信長が {encoded.shape[1]} です")
    received = apply_bsc(encoded, noise, seed=eval_seed)
    decoded, stats = decode_codewords(received, code, eps=noise, work_dir=work_dir, max_iterations=max_iterations)
    decoded_path = work_dir / ("received.txt" if noise <= 0.0 else "decoded.txt")
    recovered = extract_messages(decoded_path, code, work_dir)
    if recovered.shape != source.shape:
        raise RuntimeError(f"抽出ブロックの形状が一致しません: {recovered.shape} / {source.shape}")
    info = {
        "valid": np.asarray(stats["valid"], dtype=np.uint8),
        "iterations": np.asarray(stats["iterations"], dtype=np.float64),
        "encoded": encoded,
        "received": received,
        "decoded": decoded,
        "flip_rate": float(np.mean(received != encoded)),
        "codeword_error_rate": float(np.mean(decoded != encoded)),
    }
    return recovered, info


def verify_code(out_path: Path | None = None) -> dict[str, object]:
    """符号の構造と符号化・復号の整合性を確かめ，JSON に保存する．

    Args:
        out_path (Path | None): 保存先．None なら CODE_DIR/code_check.json．

    Returns:
        dict[str, object]: 構造，H G^T = 0，ε = 0 での完全復元の結果．
    """
    code = prepare_code()
    parity = load_parity_check(Path(code["pchk"]))
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        gen = generator_matrix(code, work)
        rng = np.random.default_rng(0)
        messages = rng.integers(0, 2, size=(1000, N_SOURCE), dtype=np.uint8)
        codewords = encode_messages(messages, code, work)
        recovered, info = ldpc_roundtrip(messages, 0.0, 0, work)
    syndrome = (parity.astype(np.int64) @ codewords.T.astype(np.int64)) % 2
    linear = (messages.astype(np.int64) @ gen.astype(np.int64)) % 2
    result = {
        "code_seed": int(code["seed"]),
        "pchk": str(Path(code["pchk"]).relative_to(ROOT)),
        "gen": str(Path(code["gen"]).relative_to(ROOT)),
        **code_structure(parity),
        "generator_shape": [int(value) for value in gen.shape],
        "generator_rank": int(gf2_rank(gen)),
        "H_GT_zero": bool(not ((parity.astype(np.int64) @ gen.T.astype(np.int64)) % 2).any()),
        "random_codewords_syndrome_zero": bool(not syndrome.any()),
        "encode_is_linear_in_G": bool(np.array_equal(linear, codewords)),
        "eps0_exact_recovery": bool(np.array_equal(recovered, messages)),
        "eps0_all_valid": bool(info["valid"].all()),
    }
    target = out_path or (CODE_DIR / "code_check.json")
    target.write_text(json.dumps(result, indent=4))
    return result


if __name__ == "__main__":
    print(json.dumps(verify_code(), indent=2))
