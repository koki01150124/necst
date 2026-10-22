"""学習済み NECST デコーダの復号時間計測（ex007）のチェック．"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
EX007_DIR = str(ROOT / "programs" / "ex007_omniglot_decode_time_trained")
SHARED_NAMES = ("model", "benchmark", "visualize_results")


def _import_isolated(directory: str) -> dict[str, object]:
    """同名モジュールを取り違えないよう，読み込みの間だけ `sys.modules` を差し替える．

    Args:
        directory (str): 実験ディレクトリ．

    Returns:
        dict[str, object]: model，benchmark，visualize_results のモジュール．
    """
    saved = {name: sys.modules.pop(name) for name in SHARED_NAMES if name in sys.modules}
    saved_path = list(sys.path)
    sys.path.insert(0, directory)
    try:
        modules = {name: importlib.import_module(name) for name in SHARED_NAMES}
    finally:
        sys.path[:] = saved_path
        for name in SHARED_NAMES:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
    return modules


EX007 = _import_isolated(EX007_DIR)
model7, bench7, vis7 = EX007["model"], EX007["benchmark"], EX007["visualize_results"]


def test_all_18_checkpoints_exist() -> None:
    """ex005 の NECST の 18 個の最良チェックポイントがある．"""
    paths = [model7.checkpoint_path(eps, seed) for eps in model7.NOISE_LEVELS for seed in model7.SEEDS]
    assert len(paths) == 18
    assert all(path.is_file() for path in paths)


@pytest.mark.parametrize("eps", [0.0, 0.3, 0.5])
def test_trained_decoder_matches_ex004_structure_and_checkpoint(eps: float) -> None:
    """学習済みデコーダは ex004 の未学習デコーダと同じクラスと形で，重みはチェックポイントの decoder.* と一致する．"""
    trained = model7.load_model(eps, 1)
    untrained = model7.load_model(None)
    assert type(trained) is type(untrained) is model7.ex004_model.BinaryDecoder
    assert {k: v.shape for k, v in trained.state_dict().items()} == {k: v.shape for k, v in untrained.state_dict().items()}
    state = torch.load(model7.checkpoint_path(eps, 1), map_location="cpu", weights_only=True)
    for key, value in trained.state_dict().items():
        assert torch.equal(value, state["decoder." + key])
        assert not torch.equal(value, untrained.state_dict()[key])
    assert trained.fc1.in_features == 200 and trained.fc_out.out_features == 784
    assert all(layer.bias is None for layer in (trained.fc1, trained.fc2, trained.fc_out))


def test_forward_shapes_on_cpu() -> None:
    """batch 1 と 100 の入力に対して (B, 784) の有限なロジットを返す．"""
    decoder = model7.load_model(0.1, 0)
    with torch.inference_mode():
        for batch in (1, 100):
            out = decoder(torch.randint(0, 2, (batch, 200)).float())
            assert out.shape == (batch, 784)
            assert torch.isfinite(out).all()


def test_received_words_are_ex004_inputs() -> None:
    """受信語は ex004 の Phase 2 と同じファイル・seed から読み，10,000 × 200 の 0/1 である．"""
    data = bench7.load_received(0.2)
    assert data["seed"] == 2000
    assert data["received"].shape == (10000, 200)
    assert set(np.unique(data["received"]).tolist()) <= {0, 1}
    stored = np.load(ROOT / "datasets" / "ex004_omniglot_decode_time" / "phase2" / "received" / "n200_eps0.2_b10000_s2000.npz")
    assert np.array_equal(stored["received"], data["received"])
    assert torch.equal(data["z_cpu"], torch.from_numpy(stored["received"].astype(np.float32)))


def test_ldpc_harness_and_code_are_ex004() -> None:
    """LDPC は ex004 の計測プログラムと 200 bit 符号（100 × 200，列重み 3，4-cycle 0）を使う．"""
    info = bench7.harness_info()
    assert info["harness"] == "outputs/ex004_omniglot_decode_time/build/ldpc_time"
    assert info["harness_newer_than_source"]
    structure = bench7.ex004_ldpc_bench.code_structure(bench7.load_code())
    assert structure["shape"] == [100, 200]
    assert structure["gf2_rank"] == 100
    assert structure["column_weight_min"] == structure["column_weight_max"] == 3
    assert structure["four_cycles"] == 0


def test_measurement_settings_match_ex004() -> None:
    """計測回数，ブロック数，ウォームアップ，スレッド数，反復回数が ex004 と同じ．"""
    assert bench7.N_RUNS == 10
    assert bench7.N_BLOCKS == 10000
    assert bench7.BATCH_SIZES == [1, 100]
    assert bench7.BP_ITERATIONS == 50
    assert bench7.CPU_THREADS == 14
    assert bench7.ex004_benchmark.NECST_WARMUP_CALLS == 100
    assert bench7.ex004_benchmark.LDPC_WARMUP_BLOCKS == 1000


def test_summary_is_ex004_formula() -> None:
    """10 回の要約は ex004 の `_summary_line` と同じで，1 ブロックと 1 呼び出しを区別する．"""
    records = [{"total_ns": value} for value in (1_000_000, 1_200_000, 900_000)]
    summary = bench7.summarize(records, 100)
    times = np.asarray([1e-3, 1.2e-3, 0.9e-3])
    assert np.isclose(summary["total_mean_s"], times.mean())
    assert np.isclose(summary["per_block_mean_s"], times.mean() / 10000)
    assert np.isclose(summary["per_call_mean_s"], times.mean() / 100)
    assert np.isclose(summary["total_std_s"], times.std(ddof=1))


def test_runtime_guard_rejects_deterministic_cublas(monkeypatch: pytest.MonkeyPatch) -> None:
    """CUBLAS_WORKSPACE_CONFIG が設定されたままなら計測を拒否する．"""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with pytest.raises(RuntimeError):
        bench7._assert_runtime()


def test_seed_summary_separates_run_and_seed_variation() -> None:
    """seed 間 SD は seed ごとの平均の SD，run 間 SD は各 seed の run SD の二乗平均の平方根である．"""
    cond = pd.DataFrame(
        {
            "source": ["ex007"] * 3,
            "device": ["CPU"] * 3,
            "weights": ["trained"] * 3,
            "eps": [0.1] * 3,
            "batch": [100] * 3,
            "seed": [0, 1, 2],
            "per_block_s_mean": [1.0, 2.0, 3.0],
            "per_block_s_run_sd": [0.1, 0.2, 0.2],
            "per_call_s_mean": [100.0, 200.0, 300.0],
            "total_s_mean": [1.0, 2.0, 3.0],
        }
    )
    table = vis7.trained_seed_summary(cond)
    row = table.iloc[0]
    assert np.isclose(row["per_block_s_mean"], 2.0)
    assert np.isclose(row["per_block_s_seed_sd"], 1.0)
    assert np.isclose(row["per_block_s_run_sd_pooled"], np.sqrt((0.01 + 0.04 + 0.04) / 3))
