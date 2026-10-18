"""Binary MNIST 用の MLP NECST と離散 VAE．

公式 `necst.py` の全結合エンコーダ／デコーダに合わせる．
CIFAR-10 の畳み込みとガウス復号は使わない．
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".ai" / "ai-dev-kit" / "src"))
from machine_learning_utils import set_seed  # noqa: E402

IMAGE_DIM = 784
HIDDEN = 500
LEAKY_SLOPE = 0.2


def init_dense(module: nn.Module) -> None:
    """全結合の重みを Glorot 一様，バイアスを 0 で初期化する．

    TensorFlow 1.15 の `tf.layers.dense` が `initializer=None` のとき使う初期化と同じである．

    Args:
        module (nn.Module): 子モジュールを走査する親．

    Returns:
        None
    """
    for layer in module.modules():
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)


class BinaryEncoder(nn.Module):
    """隠れ層 1 つの MLP エンコーダ．

    公式実装は隠れ層にバイアスありの Leaky ReLU，出力層はバイアスなしのロジットである．
    """

    def __init__(self, n_bits: int) -> None:
        """初期化する．

        Args:
            n_bits (int): 潜在ビット数．
        """
        super().__init__()
        self.fc_hidden = nn.Linear(IMAGE_DIM, HIDDEN, bias=True)
        self.fc_out = nn.Linear(HIDDEN, n_bits, bias=False)
        init_dense(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """画像を潜在ロジットへ写す．

        Args:
            x (torch.Tensor): 形状 (B, 784) の二値画像．

        Returns:
            torch.Tensor: 形状 (B, n_bits) のロジット．
        """
        hidden = F.leaky_relu(self.fc_hidden(x), negative_slope=LEAKY_SLOPE)
        return self.fc_out(hidden)


class BinaryDecoder(nn.Module):
    """隠れ層 2 つの Bernoulli デコーダ．

    全層バイアスなし．出力はシグモイド前のロジットである．
    """

    def __init__(self, n_bits: int) -> None:
        """初期化する．

        Args:
            n_bits (int): 入力ビット数．
        """
        super().__init__()
        self.fc1 = nn.Linear(n_bits, HIDDEN, bias=False)
        self.fc2 = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.fc_out = nn.Linear(HIDDEN, IMAGE_DIM, bias=False)
        init_dense(self)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """ビット列を画素ロジットへ写す．

        Args:
            z (torch.Tensor): 形状 (..., n_bits) のビット．最終次元以外はそのまま残る．

        Returns:
            torch.Tensor: 形状 (..., 784) のロジット．
        """
        hidden = F.leaky_relu(self.fc1(z), negative_slope=LEAKY_SLOPE)
        hidden = F.leaky_relu(self.fc2(hidden), negative_slope=LEAKY_SLOPE)
        return self.fc_out(hidden)


class BinaryJSCC(nn.Module):
    """BSC を潜在ビットへ畳み込んだ二値画像の自己符号化器．

    `objective='necst'` は符号長 100 の NECST，`objective='vae'` は符号長 50 の離散 VAE である．
    VAE の LDPC は学習グラフの外で接続する．
    """

    def __init__(
        self,
        n_bits: int = 100,
        noise: float = 0.1,
        vimco_samples: int = 5,
        reg_param: float = 0.001,
        objective: str = "necst",
    ) -> None:
        """初期化する．

        Args:
            n_bits (int): 潜在ビット数．NECST は 100，VAE は 50．
            noise (float): BSC のビット反転確率 ε．
            vimco_samples (int): VIMCO のサンプル数 K．
            reg_param (float): エンコーダカーネルの L2 係数．公式の `l2_regularizer(scale)` に渡す値．
            objective (str): `necst` または `vae`．
        """
        super().__init__()
        if objective not in ("necst", "vae"):
            raise ValueError(f"未知の objective: {objective}")
        self.n_bits = int(n_bits)
        self.noise = float(noise)
        self.vimco_samples = int(vimco_samples)
        self.reg_param = float(reg_param)
        self.objective = objective
        self.encoder = BinaryEncoder(self.n_bits)
        self.decoder = BinaryDecoder(self.n_bits)

    def noisy_bit_probs(self, logits: torch.Tensor) -> torch.Tensor:
        """エンコーダと BSC を周辺化したビット確率を返す．

        Args:
            logits (torch.Tensor): 形状 (B, m) のロジット．

        Returns:
            torch.Tensor: 形状 (B, m)．ε = 0 のときはシグモイド，それ以外は
                σ(f) - 2 σ(f) ε + ε．
        """
        clean = torch.sigmoid(logits)
        if self.noise == 0.0:
            return clean
        return clean - (2.0 * clean * self.noise) + self.noise

    def sample_latent(
        self,
        logits: torch.Tensor,
        n_samples: int,
        apply_channel: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """潜在ビットをサンプリングする．

        Args:
            logits (torch.Tensor): 形状 (B, m) のエンコーダロジット．
            n_samples (int): サンプル数 K．
            apply_channel (bool): True なら BSC 周辺化後の分布から引く．

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                z は形状 (K, B, m)，log_q は形状 (K, B)，probs は形状 (B, m)．
        """
        if apply_channel and self.noise != 0.0:
            probs = self.noisy_bit_probs(logits).clamp(1e-6, 1.0 - 1e-6)
            dist = torch.distributions.Bernoulli(probs=probs)
        elif apply_channel and self.noise == 0.0:
            probs = self.noisy_bit_probs(logits)
            dist = torch.distributions.Bernoulli(logits=logits)
        else:
            probs = torch.sigmoid(logits)
            dist = torch.distributions.Bernoulli(logits=logits)
        z = dist.sample((n_samples,))
        log_q = dist.log_prob(z).sum(dim=-1)
        return z, log_q, probs

    def forward(
        self,
        x: torch.Tensor,
        n_samples: int | None = None,
        apply_channel: bool = True,
    ) -> dict[str, torch.Tensor]:
        """エンコードし，指定本数のビットを復号する．

        Args:
            x (torch.Tensor): 形状 (B, 784) の入力．
            n_samples (int | None): サンプル数．None なら K．
            apply_channel (bool): True なら学習時と同じく BSC 周辺化分布から引く．

        Returns:
            dict[str, torch.Tensor]: enc_logits (B, m)，probs (B, m)，
                z (K, B, m)，log_q (K, B)，recon (K, B, 784)．
        """
        k = self.vimco_samples if n_samples is None else int(n_samples)
        enc_logits = self.encoder(x)
        z, log_q, probs = self.sample_latent(enc_logits, k, apply_channel=apply_channel)
        recon = self.decoder(z)
        return {
            "enc_logits": enc_logits,
            "probs": probs,
            "z": z,
            "log_q": log_q,
            "recon": recon,
        }

    def encoder_l2_penalty(self) -> torch.Tensor:
        """エンコーダのカーネルだけに公式の L2 を掛ける．

        `tf.contrib.layers.l2_regularizer(scale)` は scale * (1/2) * Σ W^2 であり，
        対象は kernel のみである．

        Returns:
            torch.Tensor: スカラー．
        """
        penalty = torch.zeros((), device=self.fc_device)
        for name, param in self.encoder.named_parameters():
            if name.endswith("weight"):
                penalty = penalty + torch.sum(param ** 2)
        return self.reg_param * 0.5 * penalty

    @property
    def fc_device(self) -> torch.device:
        """パラメータのデバイスを返す．

        Returns:
            torch.device: エンコーダ先頭重みのデバイス．
        """
        return self.encoder.fc_hidden.weight.device


def load_model(
    ModelClass: type[nn.Module] = BinaryJSCC,
    weight_path: str | None = None,
    seed: int = 0,
    **model_kwargs,
) -> nn.Module:
    """シードを固定してモデルを作り，必要なら重みを読む．

    Args:
        ModelClass (type[nn.Module]): モデルクラス．既定は BinaryJSCC．
        weight_path (str | None): state_dict のパス．
        seed (int): 初期化シード．
        **model_kwargs: コンストラクタ引数．

    Returns:
        nn.Module: 初期化済みモデル．
    """
    set_seed(seed)
    model = ModelClass(**model_kwargs)
    if weight_path is not None:
        state = torch.load(weight_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    return model
