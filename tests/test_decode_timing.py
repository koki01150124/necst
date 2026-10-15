"""ex002 デコード時間比較の単体テスト．"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
EX002 = ROOT / "programs" / "ex002_omniglot_decode_timing"


def _load_module(name: str, path: Path):
    """指定パスのモジュールを一意名で読み込む．

    Args:
        name (str): モジュール名．
        path (Path): ソースファイルパス．

    Returns:
        module: 読み込んだモジュール．
    """
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"モジュールを読めません: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ex002_model = _load_module("ex002_timing_model", EX002 / "model.py")
ex002_ldpc = _load_module("ex002_timing_ldpc", EX002 / "ldpc_setup.py")


def test_omniglot_decoder_forward_shape() -> None:
    """200-bit デコーダの出力形状を確認する．"""
    decoder = ex002_model.load_omniglot_decoder(
        n_bits=200, output_dim=784, seed=0, device="cpu"
    )
    z = torch.randint(0, 2, (4, 200), dtype=torch.float32)
    with torch.no_grad():
        out = decoder(z)
    assert out.shape == (4, 784)


def test_ldpc_tools_available() -> None:
    """Radford Neal LDPC-codes がビルド可能であることを確認する．"""
    assert ex002_ldpc.ldpc_available()
    assert ex002_ldpc.ensure_ldpc_built()


def test_prepare_ldpc_code(tmp_path: Path) -> None:
    """rate-1/2 N=200 のパリティ検査行列が生成できることを確認する．"""
    code = ex002_ldpc.prepare_code(
        n_bits=200, n_checks=100, seed=1, work_dir=tmp_path
    )
    assert code["pchk"].is_file()
    assert code["gen"].is_file()


def test_timing_json_schema() -> None:
    """保存済み timing.json が必須キーを持つことを確認する．"""
    output_root = ROOT / "outputs" / "ex002_omniglot_decode_timing"
    paths = list(output_root.glob("*/*/*/timing.json"))
    assert paths, "timing.json が存在しません．benchmark.py を先に実行してください．"
    required = {"method", "batch_size", "mean_ms", "std_ms", "runs_ms", "n_bits"}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        missing = required - set(data.keys())
        assert not missing, f"{path}: missing {missing}"
        assert len(data["runs_ms"]) == data.get("n_runs", 10)
