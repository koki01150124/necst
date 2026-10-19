"""Random bits 用の NECST と離散 VAE．

原論文 A.3 は Random bits の構造を MNIST と同じとしている．ex003（Binary MNIST）で公式 `necst.py` と
照合した `BinaryJSCC` の BSC 周辺化，サンプリング，順伝播，L2 正則化をそのまま継承し，
入力次元だけを 784 から 100 に変えたエンコーダとデコーダを使う．

- NECST: 100 → 500 → 50，50 → 500 → 500 → 100
- VAE: 100 → 500 → 25，25 → 500 → 500 → 100

公式 `necst.py` は `input_dim == 100` のとき `img_dim = 100` とし，入力 placeholder を
`[None, 100, 100, 3]` にする分岐へ進む．本実装は入力を常に (B, 100) とする．
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
EX003_DIR = ROOT / "programs" / "ex003_binary_mnist_figure3"

INPUT_DIM = 100
NECST_BITS = 50
VAE_BITS = 25


def _load_module(name: str, path: Path) -> ModuleType:
    """ファイルパスから，ex006 の同名モジュールと衝突しない名前でモジュールを読み込む．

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
init_dense = _ex003_model.init_dense
set_seed = _ex003_model.set_seed
HIDDEN = _ex003_model.HIDDEN
LEAKY_SLOPE = _ex003_model.LEAKY_SLOPE


class RandomBitsEncoder(nn.Module):
    """隠れ層 1 つの MLP エンコーダ．ex003 の `BinaryEncoder` と同じ構成で入力次元が 100．

    隠れ層はバイアスありの Leaky ReLU（傾き 0.2），出力層はバイアスなしのロジットである．
    """

    def __init__(self, n_bits: int, input_dim: int = INPUT_DIM) -> None:
        """初期化する．

        Args:
            n_bits (int): 潜在ビット数．
            input_dim (int): 入力ビット数．既定は 100．
        """
        super().__init__()
        self.fc_hidden = nn.Linear(input_dim, HIDDEN, bias=True)
        self.fc_out = nn.Linear(HIDDEN, n_bits, bias=False)
        init_dense(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """ビット列を潜在ロジットへ写す．

        Args:
            x (torch.Tensor): 形状 (B, 100) の 0/1．

        Returns:
            torch.Tensor: 形状 (B, n_bits) のロジット．
        """
        if x.dim() != 2:
            raise ValueError(f"入力は (B, {self.fc_hidden.in_features}) です: {tuple(x.shape)}")
        hidden = F.leaky_relu(self.fc_hidden(x), negative_slope=LEAKY_SLOPE)
        return self.fc_out(hidden)


class RandomBitsDecoder(nn.Module):
    """隠れ層 2 つの Bernoulli デコーダ．ex003 の `BinaryDecoder` と同じ構成で出力次元が 100．

    全層バイアスなし．出力はシグモイド前のロジットである．
    """

    def __init__(self, n_bits: int, output_dim: int = INPUT_DIM) -> None:
        """初期化する．

        Args:
            n_bits (int): 入力ビット数．
            output_dim (int): 出力ビット数．既定は 100．
        """
        super().__init__()
        self.fc1 = nn.Linear(n_bits, HIDDEN, bias=False)
        self.fc2 = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.fc_out = nn.Linear(HIDDEN, output_dim, bias=False)
        init_dense(self)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """潜在ビットを 100 bit のロジットへ写す．

        Args:
            z (torch.Tensor): 形状 (..., n_bits) のビット．最終次元以外はそのまま残る．

        Returns:
            torch.Tensor: 形状 (..., 100) のロジット．
        """
        hidden = F.leaky_relu(self.fc1(z), negative_slope=LEAKY_SLOPE)
        hidden = F.leaky_relu(self.fc2(hidden), negative_slope=LEAKY_SLOPE)
        return self.fc_out(hidden)


class RandomBitsJSCC(BinaryJSCC):
    """Random bits 用の NECST と離散 VAE．

    `BinaryJSCC` の `noisy_bit_probs`，`sample_latent`，`forward`，`encoder_l2_penalty` を
    そのまま使い，エンコーダとデコーダだけを 100 次元版に置き換える．
    初期化の順序（エンコーダ → デコーダ）も `BinaryJSCC` と同じである．
    """

    def __init__(
        self,
        n_bits: int = NECST_BITS,
        noise: float = 0.1,
        vimco_samples: int = 5,
        reg_param: float = 0.001,
        objective: str = "necst",
        input_dim: int = INPUT_DIM,
    ) -> None:
        """初期化する．

        Args:
            n_bits (int): 潜在ビット数．NECST は 50，VAE は 25．
            noise (float): BSC のビット反転確率 ε．
            vimco_samples (int): VIMCO のサンプル数 K．
            reg_param (float): エンコーダカーネルの L2 係数．
            objective (str): `necst` または `vae`．
            input_dim (int): 入力ビット数．既定は 100．
        """
        nn.Module.__init__(self)
        if objective not in ("necst", "vae"):
            raise ValueError(f"未知の objective: {objective}")
        self.n_bits = int(n_bits)
        self.noise = float(noise)
        self.vimco_samples = int(vimco_samples)
        self.reg_param = float(reg_param)
        self.objective = objective
        self.input_dim = int(input_dim)
        self.encoder = RandomBitsEncoder(self.n_bits, self.input_dim)
        self.decoder = RandomBitsDecoder(self.n_bits, self.input_dim)


def load_model(
    ModelClass: type[nn.Module] = RandomBitsJSCC,
    weight_path: str | None = None,
    seed: int = 0,
    **model_kwargs,
) -> nn.Module:
    """シードを固定してモデルを作り，必要なら重みを読む．

    ex003 の `load_model` と同じ処理である．

    Args:
        ModelClass (type[nn.Module]): モデルクラス．既定は RandomBitsJSCC．
        weight_path (str | None): state_dict のパス．
        seed (int): 初期化シード．
        **model_kwargs: コンストラクタ引数（n_bits，noise，vimco_samples，reg_param，objective）．

    Returns:
        nn.Module: 初期化済みモデル．
    """
    return _ex003_model.load_model(ModelClass=ModelClass, weight_path=weight_path, seed=seed, **model_kwargs)
