"""NECST（RGB画像向け畳み込みエンコーダ／デコーダ）の定義．

論文 Appendix A.4–A.6 および公式 TensorFlow 実装（ermongroup/necst）に準拠する．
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


class FrozenBatchNorm2d(nn.Module):
    """移動平均0・移動分散1に固定した正規化．

    TensorFlow 1.15 の tf.layers.batch_normalization(training=False) と同じく，
    バッチ統計も移動平均の更新も使わない．
    """

    def __init__(self, num_features: int, eps: float = 1e-3) -> None:
        """正規化層を初期化する．

        Args:
            num_features (int): チャネル数．
            eps (float): 分散に加える定数．既定は 1e-3．
        """
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """固定統計で正規化する．train と eval で同じ式を使う．

        Args:
            x (torch.Tensor): 形状 (N, C, H, W) の入力．

        Returns:
            torch.Tensor: 形状 (N, C, H, W) の出力．
        """
        mean = self.running_mean.view(1, -1, 1, 1)
        var = self.running_var.view(1, -1, 1, 1)
        gamma = self.weight.view(1, -1, 1, 1)
        beta = self.bias.view(1, -1, 1, 1)
        return gamma * (x - mean) / torch.sqrt(var + self.eps) + beta


def make_norm2d(num_features: int, bn_mode: str) -> nn.Module:
    """Batch Normalization の実装を選ぶ．

    Args:
        num_features (int): チャネル数．
        bn_mode (str): 'batch' または 'frozen'．

    Returns:
        nn.Module: 正規化層．
    """
    if bn_mode == "batch":
        return nn.BatchNorm2d(num_features)
    if bn_mode == "frozen":
        return FrozenBatchNorm2d(num_features, eps=1e-3)
    raise ValueError(f"未知の bn_mode: {bn_mode}")


class CifarEncoder(nn.Module):
    """CIFAR-10用エンコーダ（3×Conv + MaxPool + FC）．"""

    def __init__(self, n_bits: int = 500, bn_mode: str = "batch") -> None:
        """エンコーダを初期化する．

        Args:
            n_bits (int): 潜在ビット数 m．既定は500．
            bn_mode (str): 'batch' または 'frozen'．既定は 'batch'．
        """
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
        self.bn1 = make_norm2d(64, bn_mode)
        self.conv2 = nn.Conv2d(64, 32, 3, padding=1)
        self.bn2 = make_norm2d(32, bn_mode)
        self.conv3 = nn.Conv2d(32, 16, 3, padding=1)
        self.bn3 = make_norm2d(16, bn_mode)
        self.fc = nn.Linear(4 * 4 * 16, n_bits, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """画像から潜在ロジットを計算する．

        Args:
            x (torch.Tensor): 形状 (B, 3, 32, 32) の入力．

        Returns:
            torch.Tensor: 形状 (B, m) のロジット．
        """
        h = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 2)
        h = F.max_pool2d(F.relu(self.bn2(self.conv2(h))), 2)
        h = F.max_pool2d(F.relu(self.bn3(self.conv3(h))), 2)
        return self.fc(h.flatten(1))


class CifarDecoder(nn.Module):
    """CIFAR-10用デコーダ（UpSample + Conv，最終はsigmoid）．"""

    def __init__(self, n_bits: int = 500, bn_mode: str = "batch") -> None:
        """デコーダを初期化する．

        Args:
            n_bits (int): 潜在ビット数 m．既定は500．
            bn_mode (str): 'batch' または 'frozen'．既定は 'batch'．
        """
        super().__init__()
        self.fc = nn.Linear(n_bits, 4 * 4 * 16, bias=False)
        self.conv1 = nn.Conv2d(16, 16, 3, padding=1)
        self.bn1 = make_norm2d(16, bn_mode)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.bn2 = make_norm2d(32, bn_mode)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn3 = make_norm2d(64, bn_mode)
        self.conv_out = nn.Conv2d(64, 3, 3, padding=1)
        self.bn_out = make_norm2d(3, bn_mode)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """潜在ビットから再構成画像を計算する．

        Args:
            z (torch.Tensor): 形状 (..., m) の潜在ビット．

        Returns:
            torch.Tensor: 形状 (..., 3, 32, 32) の再構成（[0,1]）．
        """
        lead = z.shape[:-1]
        h = self.fc(z.reshape(-1, z.size(-1)))
        h = h.view(-1, 16, 4, 4)
        h = F.interpolate(F.relu(self.bn1(self.conv1(h))), scale_factor=2, mode="nearest")
        h = F.interpolate(F.relu(self.bn2(self.conv2(h))), scale_factor=2, mode="nearest")
        h = F.interpolate(F.relu(self.bn3(self.conv3(h))), scale_factor=2, mode="nearest")
        h = torch.sigmoid(self.bn_out(self.conv_out(h)))
        return h.view(*lead, 3, 32, 32)


class SvhnEncoder(nn.Module):
    """SVHN用エンコーダ（3×strided Conv + BN + FC）．"""

    def __init__(self, n_bits: int = 500) -> None:
        """エンコーダを初期化する．

        Args:
            n_bits (int): 潜在ビット数 m．既定は500．
        """
        super().__init__()
        self.conv1 = nn.Conv2d(3, 128, 2, stride=2, padding=0)
        self.bn1 = nn.BatchNorm2d(128)
        self.conv2 = nn.Conv2d(128, 256, 2, stride=2, padding=0)
        self.bn2 = nn.BatchNorm2d(256)
        self.conv3 = nn.Conv2d(256, 512, 2, stride=2, padding=0)
        self.bn3 = nn.BatchNorm2d(512)
        self.fc = nn.Linear(4 * 4 * 512, n_bits, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """画像から潜在ロジットを計算する．

        Args:
            x (torch.Tensor): 形状 (B, 3, 32, 32) の入力．

        Returns:
            torch.Tensor: 形状 (B, m) のロジット．
        """
        h = F.relu(self.bn1(self.conv1(x)))
        h = F.relu(self.bn2(self.conv2(h)))
        h = F.relu(self.bn3(self.conv3(h)))
        return self.fc(h.flatten(1))


class SvhnDecoder(nn.Module):
    """SVHN用デコーダ（転置畳み込み，最終はsigmoid）．"""

    def __init__(self, n_bits: int = 500) -> None:
        """デコーダを初期化する．

        Args:
            n_bits (int): 潜在ビット数 m．既定は500．
        """
        super().__init__()
        self.fc = nn.Linear(n_bits, 4 * 4 * 512, bias=False)
        self.deconv1 = nn.ConvTranspose2d(512, 512, 2, stride=2, padding=0)
        self.bn1 = nn.BatchNorm2d(512)
        self.deconv2 = nn.ConvTranspose2d(512, 256, 2, stride=2, padding=0)
        self.bn2 = nn.BatchNorm2d(256)
        self.deconv3 = nn.ConvTranspose2d(256, 128, 2, stride=2, padding=0)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv_out = nn.Conv2d(128, 3, 1, stride=1, padding=0)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """潜在ビットから再構成画像を計算する．

        Args:
            z (torch.Tensor): 形状 (..., m) の潜在ビット．

        Returns:
            torch.Tensor: 形状 (..., 3, 32, 32) の再構成（[0,1]）．
        """
        lead = z.shape[:-1]
        h = self.fc(z.reshape(-1, z.size(-1))).view(-1, 512, 4, 4)
        h = F.relu(self.bn1(self.deconv1(h)))
        h = F.relu(self.bn2(self.deconv2(h)))
        h = F.relu(self.bn3(self.deconv3(h)))
        h = torch.sigmoid(self.conv_out(h))
        return h.view(*lead, 3, 32, 32)


class CelebAEncoder(nn.Module):
    """CelebA（64×64）用エンコーダ（5×Conv + ELU + FC）．"""

    def __init__(self, n_bits: int = 1000) -> None:
        """エンコーダを初期化する．

        Args:
            n_bits (int): 潜在ビット数 m．既定は1000．
        """
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 4, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 32, 4, stride=2, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 4, stride=2, padding=1)
        self.conv4 = nn.Conv2d(64, 64, 4, stride=2, padding=1)
        self.conv5 = nn.Conv2d(64, 256, 4, stride=1, padding=0)
        self.fc = nn.Linear(256, n_bits, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """画像から潜在ロジットを計算する．

        Args:
            x (torch.Tensor): 形状 (B, 3, 64, 64) の入力．

        Returns:
            torch.Tensor: 形状 (B, m) のロジット．
        """
        h = F.elu(self.conv1(x))
        h = F.elu(self.conv2(h))
        h = F.elu(self.conv3(h))
        h = F.elu(self.conv4(h))
        h = F.elu(self.conv5(h))
        return self.fc(h.flatten(1))


class CelebADecoder(nn.Module):
    """CelebA（64×64）用デコーダ（Dense + 5×転置畳み込み）．"""

    def __init__(self, n_bits: int = 1000) -> None:
        """デコーダを初期化する．

        Args:
            n_bits (int): 潜在ビット数 m．既定は1000．
        """
        super().__init__()
        self.fc = nn.Linear(n_bits, 256, bias=False)
        self.deconv1 = nn.ConvTranspose2d(256, 256, 4, stride=1, padding=0)
        self.deconv2 = nn.ConvTranspose2d(256, 64, 4, stride=2, padding=1)
        self.deconv3 = nn.ConvTranspose2d(64, 64, 4, stride=2, padding=1)
        self.deconv4 = nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1)
        self.deconv5 = nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """潜在ビットから再構成画像を計算する．

        Args:
            z (torch.Tensor): 形状 (..., m) の潜在ビット．

        Returns:
            torch.Tensor: 形状 (..., 3, 64, 64) の再構成（[0,1]）．
        """
        lead = z.shape[:-1]
        h = F.elu(self.fc(z.reshape(-1, z.size(-1)))).view(-1, 256, 1, 1)
        h = F.elu(self.deconv1(h))
        h = F.elu(self.deconv2(h))
        h = F.elu(self.deconv3(h))
        h = F.elu(self.deconv4(h))
        h = torch.sigmoid(self.deconv5(h))
        return h.view(*lead, 3, 64, 64)


def build_encoder_decoder(
    dataset: str,
    n_bits: int,
    bn_mode: str = "batch",
) -> tuple[nn.Module, nn.Module]:
    """データセット名に応じたエンコーダ／デコーダを構築する．

    Args:
        dataset (str): 'cifar10' / 'svhn' / 'celeba'．
        n_bits (int): 潜在ビット数．
        bn_mode (str): CIFAR-10 の正規化．'batch' または 'frozen'．

    Returns:
        tuple[nn.Module, nn.Module]: (encoder, decoder)．
    """
    name = dataset.lower()
    if name == "cifar10":
        return CifarEncoder(n_bits, bn_mode=bn_mode), CifarDecoder(n_bits, bn_mode=bn_mode)
    if name == "svhn":
        return SvhnEncoder(n_bits), SvhnDecoder(n_bits)
    if name == "celeba":
        return CelebAEncoder(n_bits), CelebADecoder(n_bits)
    raise ValueError(f"未知のデータセット: {dataset}")


class NECST(nn.Module):
    """BSCチャネル付き離散VAE型ジョイントソース・チャネル符号化モデル（RGB）．"""

    def __init__(
        self,
        dataset: str = "cifar10",
        n_bits: int = 500,
        noise: float = 0.1,
        vimco_samples: int = 5,
        reg_param: float = 1e-3,
        bn_mode: str = "batch",
        l2_mode: str = "all",
    ) -> None:
        """NECSTを初期化する．

        Args:
            dataset (str): データセット名．
            n_bits (int): 符号長 m．
            noise (float): BSCのビット反転確率 ε．
            vimco_samples (int): VIMCOのサンプル数 K．
            reg_param (float): エンコーダL2正則化係数．
            bn_mode (str): CIFAR-10 の正規化．既定は 'batch'．
            l2_mode (str): 'all' または 'kernel_half'．既定は 'all'．
        """
        super().__init__()
        self.dataset = dataset.lower()
        self.n_bits = int(n_bits)
        self.noise = float(noise)
        self.vimco_samples = int(vimco_samples)
        self.reg_param = float(reg_param)
        self.bn_mode = str(bn_mode)
        self.l2_mode = str(l2_mode)
        self.encoder, self.decoder = build_encoder_decoder(
            self.dataset, self.n_bits, bn_mode=self.bn_mode
        )

    def l2_parameter_names(self) -> list[str]:
        """L2正則化の対象になるエンコーダパラメータ名を返す．

        Returns:
            list[str]: `encoder` からの相対名．
        """
        names = []
        for name, _ in self.encoder.named_parameters():
            if self.l2_mode == "all" or self._is_encoder_kernel(name):
                names.append(name)
        if self.l2_mode not in ("all", "kernel_half"):
            raise ValueError(f"未知の l2_mode: {self.l2_mode}")
        return names

    @staticmethod
    def _is_encoder_kernel(name: str) -> bool:
        """畳み込みまたは全結合の weight かを返す．

        Args:
            name (str): パラメータ名．

        Returns:
            bool: カーネルなら True．
        """
        head = name.split(".", 1)[0]
        return name.endswith(".weight") and not head.startswith("bn")

    def noisy_bit_probs(self, logits: torch.Tensor) -> torch.Tensor:
        """エンコーダ出力とBSCを周辺化したビット確率を計算する．

        Args:
            logits (torch.Tensor): 形状 (B, m) のエンコーダロジット．

        Returns:
            torch.Tensor: 形状 (B, m) の q_noisy(y=1|x)．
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
                z (K, B, m)，log_q (K, B)，probs (B, m)．
        """
        k = self.vimco_samples if n_samples is None else n_samples
        probs = self.noisy_bit_probs(logits).clamp(1e-7, 1.0 - 1e-7)
        dist = torch.distributions.Bernoulli(probs=probs)
        z = dist.sample((k,))
        log_q = dist.log_prob(z).sum(dim=-1)
        return z, log_q, probs

    def forward(
        self,
        x: torch.Tensor,
        n_samples: int | None = None,
        deterministic: bool = False,
    ) -> dict[str, torch.Tensor]:
        """エンコード・チャネル・デコードを実行する．

        Args:
            x (torch.Tensor): 形状 (B, C, H, W) の入力．
            n_samples (int | None): VIMCOサンプル数．
            deterministic (bool): Trueなら確率の丸めで決定的符号化．

        Returns:
            dict[str, torch.Tensor]: enc_logits, probs, z, log_q, recon を含む辞書．
        """
        enc_logits = self.encoder(x)
        if deterministic:
            probs = self.noisy_bit_probs(enc_logits)
            z = (probs >= 0.5).float().unsqueeze(0)
            log_q = torch.zeros(1, x.size(0), device=x.device)
            recon = self.decoder(z[0])
            return {
                "enc_logits": enc_logits,
                "probs": probs,
                "z": z,
                "log_q": log_q,
                "recon": recon.unsqueeze(0),
            }

        z, log_q, probs = self.sample_latent(enc_logits, n_samples=n_samples)
        recon = self.decoder(z)
        return {
            "enc_logits": enc_logits,
            "probs": probs,
            "z": z,
            "log_q": log_q,
            "recon": recon,
        }

    def encoder_l2_penalty(self) -> torch.Tensor:
        """エンコーダのL2正則化項を返す．

        `all` は全エンコーダパラメータの二乗和に係数を掛ける．
        `kernel_half` は畳み込みと全結合の weight だけに
        係数の 1/2 を掛けた二乗和を使う．

        Returns:
            torch.Tensor: スカラーの正則化損失．
        """
        if self.l2_mode not in ("all", "kernel_half"):
            raise ValueError(f"未知の l2_mode: {self.l2_mode}")
        loss = torch.zeros((), device=next(self.parameters()).device)
        allowed = set(self.l2_parameter_names())
        for name, param in self.encoder.named_parameters():
            if name in allowed:
                loss = loss + torch.sum(param ** 2)
        scale = 0.5 if self.l2_mode == "kernel_half" else 1.0
        return self.reg_param * scale * loss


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
