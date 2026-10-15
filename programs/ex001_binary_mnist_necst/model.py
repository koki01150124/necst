"""NECST（Neural Error Correcting and Source Trimming）モデル定義．"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".ai" / "ai-dev-kit" / "src"))
from machine_learning_utils import set_seed  # noqa: E402


class NECSTEncoder(nn.Module):
    """Binary MNIST向けエンコーダ（MLP）．

    入力画像を潜在ビットのロジットへ写像する．
    """

    def __init__(
        self,
        input_dim: int = 784,
        hidden_dims: list[int] | None = None,
        n_bits: int = 100,
        reg_param: float = 1e-4,
    ) -> None:
        """エンコーダを初期化する．

        Args:
            input_dim (int): 入力次元．既定は784．
            hidden_dims (list[int] | None): 隠れ層次元のリスト．既定は[500]．
            n_bits (int): 潜在ビット数 m．既定は100．
            reg_param (float): L2正則化係数（最適化側で使用）．既定は1e-4．
        """
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [500]
        self.reg_param = reg_param
        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.LeakyReLU(inplace=True))
            prev = h
        self.hidden = nn.Sequential(*layers)
        # 公式実装に合わせ最終層はバイアス無し
        self.to_logits = nn.Linear(prev, n_bits, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """入力から潜在ビットのロジットを計算する．

        Args:
            x (torch.Tensor): 形状 (B, input_dim) の入力．

        Returns:
            torch.Tensor: 形状 (B, n_bits) のロジット．
        """
        h = self.hidden(x)
        return self.to_logits(h)


class NECSTDecoder(nn.Module):
    """Binary MNIST向けデコーダ（MLP，Bernoulli）．"""

    def __init__(
        self,
        n_bits: int = 100,
        hidden_dims: list[int] | None = None,
        output_dim: int = 784,
    ) -> None:
        """デコーダを初期化する．

        Args:
            n_bits (int): 潜在ビット数．既定は100．
            hidden_dims (list[int] | None): 隠れ層次元．既定は[500, 500]．
            output_dim (int): 出力次元．既定は784．
        """
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [500, 500]
        layers: list[nn.Module] = []
        prev = n_bits
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h, bias=False))
            layers.append(nn.LeakyReLU(inplace=True))
            prev = h
        self.hidden = nn.Sequential(*layers)
        self.to_logits = nn.Linear(prev, output_dim, bias=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """潜在ビットから再構成ロジットを計算する．

        Args:
            z (torch.Tensor): 形状 (..., n_bits) の潜在ビット．

        Returns:
            torch.Tensor: 形状 (..., output_dim) のBernoulliロジット．
        """
        h = self.hidden(z)
        return self.to_logits(h)


class NECST(nn.Module):
    """BSCチャネル付き離散VAE型ジョイントソース・チャネル符号化モデル．"""

    def __init__(
        self,
        input_dim: int = 784,
        n_bits: int = 100,
        enc_hidden: list[int] | None = None,
        dec_hidden: list[int] | None = None,
        noise: float = 0.1,
        vimco_samples: int = 5,
        reg_param: float = 1e-4,
    ) -> None:
        """NECSTを初期化する．

        Args:
            input_dim (int): 入力次元．
            n_bits (int): 符号長 m．
            enc_hidden (list[int] | None): エンコーダ隠れ層．
            dec_hidden (list[int] | None): デコーダ隠れ層．
            noise (float): BSCのビット反転確率 ε．
            vimco_samples (int): VIMCOのサンプル数 K．
            reg_param (float): エンコーダL2正則化係数．
        """
        super().__init__()
        self.n_bits = n_bits
        self.noise = float(noise)
        self.vimco_samples = int(vimco_samples)
        self.reg_param = float(reg_param)
        self.encoder = NECSTEncoder(
            input_dim=input_dim,
            hidden_dims=enc_hidden,
            n_bits=n_bits,
            reg_param=reg_param,
        )
        self.decoder = NECSTDecoder(
            n_bits=n_bits,
            hidden_dims=dec_hidden,
            output_dim=input_dim,
        )

    def noisy_bit_probs(self, logits: torch.Tensor) -> torch.Tensor:
        """エンコーダ出力とBSCを周辺化したビット確率を計算する．

        Args:
            logits (torch.Tensor): 形状 (B, m) のエンコーダロジット．

        Returns:
            torch.Tensor: 形状 (B, m) の q_noisy(y=1|x)．
                p = σ(f) - 2σ(f)ε + ε
        """
        y_hat = torch.sigmoid(logits)
        if self.noise == 0.0:
            return y_hat
        return y_hat - (2.0 * y_hat * self.noise) + self.noise

    def sample_latent(
        self,
        logits: torch.Tensor,
        n_samples: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """ノイズ付き潜在ビットをサンプリングする．

        Args:
            logits (torch.Tensor): 形状 (B, m) のエンコーダロジット．
            n_samples (int | None): サンプル数．Noneなら vimco_samples．

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                - z: 形状 (K, B, m) の二値サンプル
                - log_q: 形状 (K, B) の log q(z|x)
                - probs: 形状 (B, m) の周辺化確率
        """
        k = self.vimco_samples if n_samples is None else n_samples
        probs = self.noisy_bit_probs(logits).clamp(1e-7, 1.0 - 1e-7)
        # Bernoulli: expand to (K, B, m)
        dist = torch.distributions.Bernoulli(probs=probs)
        z = dist.sample((k,))  # (K, B, m)
        log_q = dist.log_prob(z).sum(dim=-1)  # (K, B)
        return z, log_q, probs

    def forward(
        self,
        x: torch.Tensor,
        n_samples: int | None = None,
        deterministic: bool = False,
    ) -> dict[str, torch.Tensor]:
        """エンコード・チャネル・デコードを実行する．

        Args:
            x (torch.Tensor): 形状 (B, D) の入力．
            n_samples (int | None): VIMCOサンプル数．
            deterministic (bool): Trueなら確率の丸めで決定的符号化．

        Returns:
            dict[str, torch.Tensor]: logits, z, log_q, recon_logits, probs 等．
        """
        enc_logits = self.encoder(x)
        if deterministic:
            probs = self.noisy_bit_probs(enc_logits)
            z = (probs >= 0.5).float().unsqueeze(0)
            log_q = torch.zeros(1, x.size(0), device=x.device)
            recon_logits = self.decoder(z[0])
            return {
                "enc_logits": enc_logits,
                "probs": probs,
                "z": z,
                "log_q": log_q,
                "recon_logits": recon_logits.unsqueeze(0),
            }

        z, log_q, probs = self.sample_latent(enc_logits, n_samples=n_samples)
        # decoderは末尾次元に作用するため (K, B, m) をそのまま渡せる
        k, b, m = z.shape
        recon_logits = self.decoder(z.reshape(k * b, m)).reshape(k, b, -1)
        return {
            "enc_logits": enc_logits,
            "probs": probs,
            "z": z,
            "log_q": log_q,
            "recon_logits": recon_logits,
        }

    def encoder_l2_penalty(self) -> torch.Tensor:
        """エンコーダ重みのL2正則化項を返す．

        Returns:
            torch.Tensor: スカラーの正則化損失．
        """
        loss = torch.zeros((), device=next(self.parameters()).device)
        for param in self.encoder.parameters():
            loss = loss + torch.sum(param ** 2)
        return self.reg_param * loss


def load_model(
    ModelClass: type[nn.Module] = NECST,
    weight_path: str | None = None,
    seed: int = 0,
    **model_kwargs,
) -> nn.Module:
    """モデルをインスタンス化し，必要なら重みを読み込む．

    Args:
        ModelClass (type[nn.Module]): モデルクラス．既定はNECST．
        weight_path (str | None): 重みファイルパス．
        seed (int): 初期化シード．
        **model_kwargs: モデルコンストラクタへ渡す追加引数．

    Returns:
        nn.Module: 初期化済みモデル．
    """
    set_seed(seed)
    model = ModelClass(**model_kwargs)
    if weight_path is not None:
        state = torch.load(weight_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    return model
