"""Omniglot 200-bit デコード時間比較用の NECST デコーダ生成．"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
EX001_MODEL = ROOT / "programs" / "ex001_binary_mnist_necst" / "model.py"


def _load_necst_decoder_class() -> type[nn.Module]:
    """ex001 の NECSTDecoder クラスを動的に読み込む．

    Returns:
        type[nn.Module]: NECSTDecoder クラス．
    """
    spec = importlib.util.spec_from_file_location("ex001_necst_model", EX001_MODEL)
    if spec is None or spec.loader is None:
        raise ImportError(f"ex001 model を読めません: {EX001_MODEL}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.NECSTDecoder


NECSTDecoder = _load_necst_decoder_class()


def load_omniglot_decoder(
    n_bits: int = 200,
    output_dim: int = 784,
    hidden_dims: list[int] | None = None,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> NECSTDecoder:
    """論文 Appendix A.2 の Omniglot 設定に合わせたデコーダを返す．

    Args:
        n_bits (int): 潜在ビット数 m．既定は200．
        output_dim (int): 出力次元．既定は784（28x28）．
        hidden_dims (list[int] | None): 隠れ層．既定は[500, 500]．
        seed (int): 初期化シード．既定は0．
        device (str | torch.device): 配置デバイス．

    Returns:
        NECSTDecoder: 評価モードのデコーダ．
    """
    if hidden_dims is None:
        hidden_dims = [500, 500]
    torch.manual_seed(seed)
    decoder = NECSTDecoder(
        n_bits=n_bits,
        hidden_dims=hidden_dims,
        output_dim=output_dim,
    )
    decoder.eval()
    return decoder.to(device)
