"""Omniglot 条件の復号時間計測（ex004）の確認．"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
EX004_DIR = str(ROOT / "programs" / "ex004_omniglot_decode_time")
SHARED_NAMES = ("model", "benchmark", "ldpc_bench")

# 他の実験のテストと同名モジュール（model など）を取り違えないよう，読み込みの間だけ差し替える．
_saved = {name: sys.modules.pop(name) for name in SHARED_NAMES if name in sys.modules}
sys.path.insert(0, EX004_DIR)
import ldpc_bench  # noqa: E402
from benchmark import _batches, _summary_line, build_jobs  # noqa: E402
from model import load_model  # noqa: E402

sys.path.remove(EX004_DIR)
for _name in SHARED_NAMES:
    sys.modules.pop(_name, None)
sys.modules.update(_saved)


def _received(tmp_path: Path, eps: float, n_blocks: int = 200) -> tuple[dict, dict]:
    """200 bit 符号と受信語を用意する．"""
    ldpc_bench.build_harness()
    code = ldpc_bench.prepare_code(200, 100, seed=1)
    data = ldpc_bench.make_received(code, eps, n_blocks, seed=7, work_dir=tmp_path / "rec")
    return code, data


def test_harness_matches_neal_decode(tmp_path: Path) -> None:
    """計測プログラムの復号ビット，反復回数，成否が Neal の decode と一致する．"""
    code, data = _received(tmp_path, 0.2)
    for max_iter in (50, -50):
        result = ldpc_bench.compare_with_neal(code, data, 0.2, max_iter, tmp_path / f"cmp{max_iter}")
        assert result["bits_equal"]
        assert result["iterations_equal"]
        assert result["valid_equal"]


def test_eps_zero_runs_the_decoder(tmp_path: Path) -> None:
    """ε = 0 でも復号器を呼び，早期停止は 0 回，固定は 50 回で符号語を返す．"""
    code, data = _received(tmp_path, 0.0)
    early = ldpc_bench.run_harness(code, data["path"], 0.0, 50, batch=100, warmup=0, work_dir=tmp_path / "early")
    fixed = ldpc_bench.run_harness(code, data["path"], 0.0, -50, batch=100, warmup=0, work_dir=tmp_path / "fixed")
    assert np.all(early["iterations"] == 0)
    assert np.all(fixed["iterations"] == 50)
    assert np.array_equal(early["decoded"], data["codewords"])
    assert np.array_equal(fixed["decoded"], data["codewords"])
    assert early["call_ns"].size == 2


def test_batch_does_not_change_ldpc_output(tmp_path: Path) -> None:
    """batch size は計測区間の切り方だけで，復号結果は変わらない．"""
    code, data = _received(tmp_path, 0.1)
    one = ldpc_bench.run_harness(code, data["path"], 0.1, 50, batch=1, warmup=10, work_dir=tmp_path / "b1")
    hundred = ldpc_bench.run_harness(code, data["path"], 0.1, 50, batch=100, warmup=10, work_dir=tmp_path / "b100")
    assert np.array_equal(one["decoded"], hundred["decoded"])
    assert np.array_equal(one["iterations"], hundred["iterations"])


def test_decoder_matches_official_structure() -> None:
    """200→500→500→784，バイアスなし，傾き 0.2 の Leaky ReLU である．"""
    decoder = load_model(n_bits=200)
    linears = [module for module in decoder.modules() if isinstance(module, torch.nn.Linear)]
    assert [(layer.in_features, layer.out_features) for layer in linears] == [(200, 500), (500, 500), (500, 784)]
    assert all(layer.bias is None for layer in linears)
    z = torch.randint(0, 2, (3, 200)).float()
    hidden = F.leaky_relu(z @ linears[0].weight.T, 0.2)
    hidden = F.leaky_relu(hidden @ linears[1].weight.T, 0.2)
    with torch.inference_mode():
        assert torch.allclose(decoder(z), hidden @ linears[2].weight.T, atol=1e-5)


def test_jobs_and_units() -> None:
    """Phase 2 の条件数，ブロック分割，標本標準偏差を確かめる．"""
    jobs = build_jobs(2)
    methods = {job["method"] for job in jobs}
    assert {"LDPC_EARLY50", "LDPC_FIXED50", "NECST_CPU", "NECST_CPU_1T"} <= methods
    assert "LDPC_PROCESS" not in methods
    assert {job["eps"] for job in jobs} == {0.0, 0.1, 0.2, 0.3, 0.4, 0.5}
    assert {job["batch"] for job in jobs} == {1, 100}
    assert all("phase1" not in str(job["target_dir"]) for job in jobs)
    det = build_jobs(2, deterministic=True)
    assert all(job["method"].endswith("_DET") for job in det)
    chunks = _batches(torch.zeros(10000, 200), 100)
    assert len(chunks) == 100 and all(chunk.shape == (100, 200) for chunk in chunks)
    times = np.asarray([1.0, 2.0, 3.0])
    summary = _summary_line(times, n_blocks=10000, n_calls=100)
    assert np.isclose(summary["total_std_s"], 1.0)
    assert np.isclose(summary["per_block_mean_s"], 2.0 / 10000)
    assert np.isclose(summary["per_call_mean_s"], 2.0 / 100)
