"""復号時間を測る NECST デコーダ．

公式 `necst.py` の `decoder`（`dec_arch=500,500`，`use_bias=False`，`tf.nn.leaky_relu` の傾き 0.2）と同じ形である．
クラスは `programs/ex003_binary_mnist_figure3/model.py` の `BinaryDecoder` を読み取り専用で使う．
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".ai" / "ai-dev-kit" / "src"))
from machine_learning_utils import set_seed  # noqa: E402


def _load_ex003_model() -> object:
    """ex003 の `model.py` を別名のモジュールとして読む．

    Returns:
        object: `BinaryDecoder` を持つモジュール．
    """
    path = ROOT / "programs" / "ex003_binary_mnist_figure3" / "model.py"
    spec = importlib.util.spec_from_file_location("ex003_model", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"読めません: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BinaryDecoder = _load_ex003_model().BinaryDecoder


def load_model(
    ModelClass: type = BinaryDecoder,
    weight_path: str | None = None,
    seed: int = 0,
    n_bits: int = 200,
) -> torch.nn.Module:
    """デコーダを作り，必要なら学習済み重みを読む．

    `weight_path` は ex003 の `best_model.pth` のように `decoder.` 接頭辞を持つ全体の重みでもよい．

    Args:
        ModelClass (type): デコーダのクラス．
        weight_path (str | None): 重みファイル．None なら Glorot 一様の初期値のまま．
        seed (int): 初期化のシード．
        n_bits (int): 入力ビット数．Omniglot は 200，Binary MNIST は 100．

    Returns:
        torch.nn.Module: 評価モードのデコーダ．入力 (B, n_bits)，出力 (B, 784) のロジット．
    """
    set_seed(seed)
    model = ModelClass(n_bits)
    if weight_path is not None:
        state = torch.load(weight_path, map_location="cpu", weights_only=True)
        if any(key.startswith("decoder.") for key in state):
            state = {key[len("decoder."):]: value for key, value in state.items() if key.startswith("decoder.")}
        model.load_state_dict(state)
    model.eval()
    return model
