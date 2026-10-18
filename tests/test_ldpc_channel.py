"""LDPC の検査関係と，ε = 0 での完全復元．"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "programs" / "ex003_binary_mnist_figure3"))

from ldpc import (  # noqa: E402
    bsc_likelihood_ratio,
    count_4_cycles,
    decode_received,
    encode_messages,
    gf2_rank,
    hard_bit_from_likelihood_ratio,
    load_parity_check,
    prepare_rate_half_code,
)

WORK = ROOT / "outputs" / "ex003_binary_mnist_figure3" / "ldpc_verify" / "unit"


def test_parity_rank_generator_and_column_weight() -> None:
    """階数 50，列重み 3，基底符号語のシンドローム 0 を確認する．"""
    code = prepare_rate_half_code()
    parity = load_parity_check(Path(code["pchk"]))
    assert parity.shape == (50, 100)
    assert gf2_rank(parity) == 50
    assert set(parity.sum(axis=0).tolist()) == {3}
    assert count_4_cycles(parity) == 0
    basis = np.eye(50, dtype=np.uint8)
    encoded = encode_messages(basis, code, WORK / "basis")
    syndrome = (encoded @ parity.T) % 2
    assert np.count_nonzero(syndrome) == 0
    dependent = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 0]], dtype=np.uint8)
    assert gf2_rank(dependent) == 2


def test_zero_noise_restores_every_information_bit() -> None:
    """ε = 0 では 256 ブロックの 50 ビットがすべて戻る．"""
    code = prepare_rate_half_code()
    messages = np.random.default_rng(0).integers(0, 2, size=(256, 50), dtype=np.uint8)
    encoded = encode_messages(messages, code, WORK / "zero")
    recovered, stats = decode_received(encoded, code, eps=0.0, work_dir=WORK / "zero")
    assert np.array_equal(recovered, messages)
    assert stats["n_invalid"] == 0.0
    assert stats["n_blocks"] == 256.0


def test_bsc_likelihood_ratio_sign() -> None:
    """受信 1 の尤度比は 1 より大きく，受信 0 は 1 より小さい．"""
    assert abs(bsc_likelihood_ratio(1, 0.1) - 9.0) < 1e-12
    assert abs(bsc_likelihood_ratio(0, 0.1) - (0.1 / 0.9)) < 1e-12
    assert hard_bit_from_likelihood_ratio(bsc_likelihood_ratio(1, 0.1)) == 1
    assert hard_bit_from_likelihood_ratio(bsc_likelihood_ratio(0, 0.1)) == 0


def test_invalid_blocks_keep_extracted_bits() -> None:
    """雑音ありでも，ブロック数と情報長は落ちない．誤り率の閾値は置かない．"""
    code = prepare_rate_half_code()
    messages = np.random.default_rng(1).integers(0, 2, size=(16, 50), dtype=np.uint8)
    encoded = encode_messages(messages, code, WORK / "noisy")
    from ldpc import apply_bsc

    received = apply_bsc(encoded, 0.1, seed=1)
    recovered, stats = decode_received(received, code, eps=0.1, work_dir=WORK / "noisy")
    assert recovered.shape == (16, 50)
    assert stats["n_blocks"] == 16.0
    assert 0.0 <= stats["n_invalid"] <= 16.0
