"""ex003 で学習した Binary MNIST の NECST（100 bit）を読み込み，二値潜在表現と復号画像を求める．

モデルのクラスと読み込みは ex003 の `model.py` を読み取り専用で使う．再学習はしない．

- 潜在ビット: エンコーダのロジット $f$ について $\\mathbb{1}[f \\ge 0]$（$\\sigma(f) \\ge 0.5$，最頻値）．BSC は通さない．
- 復号画像: デコーダのロジットのシグモイド（画素が 1 である確率）．画素のサンプリングはしない．
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import torch

ROOT = Path(__file__).resolve().parents[2]
EX003_DIR = ROOT / "programs" / "ex003_binary_mnist_figure3"
EX003_OUTPUT = ROOT / "outputs" / "ex003_binary_mnist_figure3"
N_BITS = 100
IMAGE_DIM = 784
MAIN_EPS = 0.1
MAIN_MODEL_SEED = 0


def _load_module(name: str, path: Path) -> ModuleType:
    """ファイルパスから，ex008 の同名モジュールと衝突しない名前でモジュールを読む．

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
        raise ImportError(f"読めません: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ex003_model = _load_module("ex003_model", EX003_DIR / "model.py")
BinaryJSCC = ex003_model.BinaryJSCC


def run_dir(eps: float = MAIN_EPS, seed: int = MAIN_MODEL_SEED) -> Path:
    """ex003 の NECST の run ディレクトリを返す．

    Args:
        eps (float): 学習時の ε．
        seed (int): 学習 seed．

    Returns:
        Path: `outputs/ex003_binary_mnist_figure3/NECST/eps{ε}/{seed}`．
    """
    return EX003_OUTPUT / "NECST" / f"eps{eps:.1f}" / str(seed)


def load_model(eps: float = MAIN_EPS, seed: int = MAIN_MODEL_SEED) -> torch.nn.Module:
    """ex003 の最良チェックポイント（検証 BCE 最小）を CPU で評価モードとして読む．

    Args:
        eps (float): 学習時の ε．
        seed (int): 学習 seed．

    Returns:
        torch.nn.Module: `BinaryJSCC`（入力 (B, 784)，潜在 100 bit）．
    """
    config = json.loads((run_dir(eps, seed) / "config.json").read_text())
    model = ex003_model.load_model(
        ModelClass=BinaryJSCC,
        weight_path=str(run_dir(eps, seed) / "best_model.pth"),
        seed=seed,
        n_bits=int(config["n_bits"]),
        noise=float(config["noise"]),
        vimco_samples=int(config["vimco_samples"]),
        reg_param=float(config["reg_param"]),
        objective=str(config["objective"]),
    )
    return model.eval()


@torch.inference_mode()
def encode_bits(model: torch.nn.Module, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """画像を 100 bit の二値潜在表現にする．

    Args:
        model (torch.nn.Module): `BinaryJSCC`．
        images (torch.Tensor): 形状 (B, 784) の 0/1．

    Returns:
        tuple[torch.Tensor, torch.Tensor]: bits (B, 100) の 0/1（uint8）と，エンコーダの確率 σ(f) (B, 100)．
    """
    logits = model.encoder(images.float())
    return (logits >= 0).to(torch.uint8), torch.sigmoid(logits)


@torch.inference_mode()
def decode_probs(model: torch.nn.Module, bits: torch.Tensor) -> torch.Tensor:
    """二値潜在表現を復号し，画素が 1 である確率を返す．BSC もサンプリングも行わない．

    Args:
        model (torch.nn.Module): `BinaryJSCC`．
        bits (torch.Tensor): 形状 (S, 100) の 0/1．

    Returns:
        torch.Tensor: 形状 (S, 784) の確率．
    """
    if bits.dim() != 2 or bits.shape[1] != N_BITS:
        raise ValueError(f"潜在表現は (S, {N_BITS}) です: {tuple(bits.shape)}")
    if not torch.all((bits == 0) | (bits == 1)):
        raise ValueError("潜在表現は 0/1 である必要があります")
    return torch.sigmoid(model.decoder(bits.float()))
