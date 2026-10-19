"""Binary Omniglot 用の NECST と離散 VAE．

ex003（Binary MNIST）で公式 `necst.py` と照合した `BinaryJSCC` をそのまま読み込んで使う．
原論文 A.2 は Omniglot の構造を MNIST と同じとしており，変えるのはビット数だけである．

- NECST: 784 → 500 → 200，200 → 500 → 500 → 784
- VAE: 784 → 500 → 100，100 → 500 → 500 → 784
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
EX003_DIR = ROOT / "programs" / "ex003_binary_mnist_figure3"


def _load_module(name: str, path: Path) -> ModuleType:
    """ファイルパスから，ex005 の同名モジュールと衝突しない名前でモジュールを読み込む．

    Args:
        name (str): `sys.modules` に登録する名前．
        path (Path): Python ファイル．

    Returns:
        ModuleType: 読み込んだモジュール．
    """
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"読み込めません: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_ex003_model = _load_module("ex003_model", EX003_DIR / "model.py")

BinaryJSCC = _ex003_model.BinaryJSCC
BinaryEncoder = _ex003_model.BinaryEncoder
BinaryDecoder = _ex003_model.BinaryDecoder
IMAGE_DIM = _ex003_model.IMAGE_DIM
HIDDEN = _ex003_model.HIDDEN
LEAKY_SLOPE = _ex003_model.LEAKY_SLOPE

NECST_BITS = 200
VAE_BITS = 100


def load_model(
    ModelClass: type[nn.Module] = BinaryJSCC,
    weight_path: str | None = None,
    seed: int = 0,
    **model_kwargs,
) -> nn.Module:
    """シードを固定してモデルを作り，必要なら重みを読む．

    ex003 の `load_model` と同じ処理である．

    Args:
        ModelClass (type[nn.Module]): モデルクラス．既定は BinaryJSCC．
        weight_path (str | None): state_dict のパス．
        seed (int): 初期化シード．
        **model_kwargs: コンストラクタ引数（n_bits，noise，vimco_samples，reg_param，objective）．

    Returns:
        nn.Module: 初期化済みモデル．
    """
    return _ex003_model.load_model(ModelClass=ModelClass, weight_path=weight_path, seed=seed, **model_kwargs)
