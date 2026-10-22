"""ex005 で学習した Binary Omniglot の NECST デコーダを読み込み，ex004 の未学習デコーダと照合する．

デコーダのクラス，重みの読み込み，計測関数，LDPC の計測プログラムは ex004 のものを読み取り専用で使う．
ex004 の `benchmark.py` は同じディレクトリの `model`，`ldpc_bench` を名前で import するため，
読み込みの間だけ `sys.path` と `sys.modules` を差し替え，`ex004_*` という別名で登録する．
"""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
EX004_DIR = ROOT / "programs" / "ex004_omniglot_decode_time"
EX005_ROOT = ROOT / "outputs" / "ex005_binary_omniglot_figure3"
NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
SEEDS = [0, 1, 2]
N_BITS = 200
OUTPUT_DIM = 784
UNTRAINED_SEED = 0
_EX004_NAMES = ("benchmark", "ldpc_bench", "model")


def _import_ex004() -> dict[str, ModuleType]:
    """ex004 の benchmark，ldpc_bench，model を，ex007 の同名モジュールと衝突しないように読む．

    Returns:
        dict[str, ModuleType]: `benchmark`，`ldpc_bench`，`model` のモジュール．
    """
    if "ex004_benchmark" in sys.modules:
        return {name: sys.modules[f"ex004_{name}"] for name in _EX004_NAMES}
    saved = {name: sys.modules.pop(name) for name in _EX004_NAMES if name in sys.modules}
    saved_path = list(sys.path)
    sys.path.insert(0, str(EX004_DIR))
    try:
        modules = {name: importlib.import_module(name) for name in ("ldpc_bench", "model", "benchmark")}
    finally:
        sys.path[:] = saved_path
        for name in _EX004_NAMES:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
    for name, module in modules.items():
        sys.modules[f"ex004_{name}"] = module
    return modules


EX004 = _import_ex004()
ex004_benchmark = EX004["benchmark"]
ex004_ldpc_bench = EX004["ldpc_bench"]
ex004_model = EX004["model"]
BinaryDecoder = ex004_model.BinaryDecoder


def checkpoint_path(eps: float, seed: int) -> Path:
    """ex005 の NECST の最良チェックポイントのパスを返す．

    Args:
        eps (float): 学習時の ε．
        seed (int): 学習 seed．

    Returns:
        Path: `outputs/ex005_binary_omniglot_figure3/NECST/eps{ε}/{seed}/best_model.pth`．
    """
    return EX005_ROOT / "NECST" / f"eps{eps:.1f}" / str(seed) / "best_model.pth"


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 を返す．

    Args:
        path (Path): 対象ファイル．

    Returns:
        str: 16 進文字列．
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_model(eps: float | None = None, seed: int = UNTRAINED_SEED) -> torch.nn.Module:
    """デコーダを作る．eps を与えれば ex005 の学習済み重みを，None なら ex004 と同じ未学習の重みを使う．

    ex004 の `load_model` をそのまま呼ぶ．未学習は seed 0 の Glorot 一様（ex004 の MODEL_SEED と同じ）である．

    Args:
        eps (float | None): 学習時の ε．None なら未学習．
        seed (int): 学習済みなら学習 seed，未学習なら初期化 seed．

    Returns:
        torch.nn.Module: 評価モードの CPU 上のデコーダ．入力 (B, 200)，出力 (B, 784) のロジット．
    """
    if eps is None:
        return ex004_model.load_model(weight_path=None, seed=seed, n_bits=N_BITS)
    return ex004_model.load_model(weight_path=str(checkpoint_path(eps, seed)), seed=UNTRAINED_SEED, n_bits=N_BITS)


def load_all_decoders() -> dict[str, torch.nn.Module]:
    """18 個の学習済みデコーダと未学習デコーダを CPU に読む．

    Returns:
        dict[str, torch.nn.Module]: キーは `eps{ε}_s{seed}` と `untrained`．
    """
    decoders = {"untrained": load_model(None)}
    for eps in NOISE_LEVELS:
        for seed in SEEDS:
            decoders[f"eps{eps:.1f}_s{seed}"] = load_model(eps, seed)
    return decoders


def _check_one(eps: float, seed: int, untrained: torch.nn.Module, probe: torch.Tensor) -> dict[str, Any]:
    """1 つのチェックポイントを読み，構造，重み，CPU と GPU の forward を確かめる．

    Args:
        eps (float): 学習時の ε．
        seed (int): 学習 seed．
        untrained (torch.nn.Module): 比較用の未学習デコーダ．
        probe (torch.Tensor): 形状 (B, 200) の 0/1 入力．

    Returns:
        dict[str, Any]: 確認項目ごとの結果．
    """
    path = checkpoint_path(eps, seed)
    config = json.loads((path.parent / "config.json").read_text())
    state = torch.load(path, map_location="cpu", weights_only=True)
    decoder_state = {key[len("decoder."):]: value for key, value in state.items() if key.startswith("decoder.")}
    decoder = load_model(eps, seed)
    params = dict(decoder.state_dict())
    reference = dict(untrained.state_dict())
    with torch.inference_mode():
        out_cpu = decoder(probe)
        out_untrained = untrained(probe)
        gpu_ok, max_gpu_diff = None, None
        if torch.cuda.is_available():
            out_gpu = decoder.cuda()(probe.cuda()).cpu()
            decoder.cpu()
            gpu_ok = tuple(out_gpu.shape) == tuple(out_cpu.shape)
            max_gpu_diff = float((out_gpu - out_cpu).abs().max())
    return {
        "eps": eps,
        "seed": seed,
        "checkpoint": str(path.relative_to(ROOT)),
        "checkpoint_sha256": sha256_file(path),
        "exists": path.is_file(),
        "config_noise": float(config["noise"]),
        "config_n_bits": int(config["n_bits"]),
        "config_method": config["method"],
        "class": type(decoder).__name__,
        "same_class_as_ex004": type(decoder) is type(untrained),
        "param_shapes": {key: list(value.shape) for key, value in params.items()},
        "same_param_shapes_as_ex004": {key: tuple(value.shape) for key, value in params.items()}
        == {key: tuple(value.shape) for key, value in reference.items()},
        "input_bits": int(decoder.fc1.in_features),
        "output_logits": int(decoder.fc_out.out_features),
        "n_parameters": int(sum(value.numel() for value in params.values())),
        "weights_equal_checkpoint": all(torch.equal(params[key], decoder_state[key]) for key in params)
        and set(params) == set(decoder_state),
        "weights_differ_from_untrained": all(not torch.equal(params[key], reference[key]) for key in params),
        "output_shape_cpu": list(out_cpu.shape),
        "output_shape_untrained": list(out_untrained.shape),
        "output_finite": bool(torch.isfinite(out_cpu).all()),
        "gpu_forward_ok": gpu_ok,
        "max_abs_diff_cpu_gpu": max_gpu_diff,
    }


def verify_checkpoints(n_probe: int = 100) -> dict[str, Any]:
    """18 個のチェックポイントをすべて確かめる．

    Args:
        n_probe (int): 確認に使う入力の個数．

    Returns:
        dict[str, Any]: モデルごとの結果と，全項目が成立したか．
    """
    untrained = load_model(None)
    generator = torch.Generator().manual_seed(0)
    probe = torch.randint(0, 2, (n_probe, N_BITS), generator=generator).float()
    rows = [_check_one(eps, seed, untrained, probe) for eps in NOISE_LEVELS for seed in SEEDS]
    keys = (
        "exists",
        "same_class_as_ex004",
        "same_param_shapes_as_ex004",
        "weights_equal_checkpoint",
        "weights_differ_from_untrained",
        "output_finite",
    )
    ok = all(all(row[key] for key in keys) for row in rows)
    ok = ok and all(row["input_bits"] == N_BITS and row["output_logits"] == OUTPUT_DIM for row in rows)
    ok = ok and all(row["config_n_bits"] == N_BITS and abs(row["config_noise"] - row["eps"]) < 1e-12 for row in rows)
    if torch.cuda.is_available():
        ok = ok and all(row["gpu_forward_ok"] for row in rows)
    return {"n_models": len(rows), "all_ok": bool(ok), "untrained_seed": UNTRAINED_SEED, "models": rows}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "ex007_omniglot_decode_time_trained" / "checkpoint_check.json")
    args = parser.parse_args()
    result = verify_checkpoints()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps({"n_models": result["n_models"], "all_ok": result["all_ok"]}, ensure_ascii=False))
    raise SystemExit(0 if result["all_ok"] else 1)
