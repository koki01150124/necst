"""WebP + 理想チャネル符号によるビット長推定（論文 Figure 2 / Appendix B.1）．"""

from __future__ import annotations

import io
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import load_splits  # noqa: E402
from model import NECST, load_model  # noqa: E402
from train import (  # noqa: E402
    DATASET_DEFAULTS,
    FIGURE2_NOISE_LEVELS,
    OUTPUT_ROOT,
    run_already_done,
)


def binary_entropy(p: float) -> float:
    """二値エントロピー H_b(p) を計算する．

    Args:
        p (float): ビット反転確率．

    Returns:
        float: H_b(p)（natではなくbit単位，log2）．
    """
    p = float(np.clip(p, 1e-12, 1.0 - 1e-12))
    return float(-p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p))


def bsc_capacity(epsilon: float) -> float:
    """BSCチャネル容量 C = 1 - H_b(ε) を計算する．

    Args:
        epsilon (float): ビット反転確率．

    Returns:
        float: チャネル容量（bit/channel-use）．ε=0.5 では 0．
    """
    return float(max(0.0, 1.0 - binary_entropy(epsilon)))


def tensor_to_uint8_hwc(img: torch.Tensor) -> np.ndarray:
    """[0,1] CHW テンソルを uint8 HWC に変換する．

    Args:
        img (torch.Tensor): 形状 (C, H, W)，値域 [0, 1]．

    Returns:
        np.ndarray: 形状 (H, W, C)，dtype=uint8．
    """
    arr = img.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return (arr * 255.0 + 0.5).astype(np.uint8)


def webp_encode_payload_bits(img_u8: np.ndarray, quality: int) -> tuple[int, np.ndarray]:
    """WebP符号化し，ヘッダを除いたペイロードビット数と復号画像を返す．

    Args:
        img_u8 (np.ndarray): 形状 (H, W, C) の uint8 画像．
        quality (int): WebP品質（1–100）．

    Returns:
        tuple[int, np.ndarray]: (ペイロードビット数, 復号 uint8 HWC)．
    """
    pil = Image.fromarray(img_u8)
    buf = io.BytesIO()
    pil.save(buf, format="WEBP", quality=int(quality), method=4)
    raw = buf.getvalue()
    # RIFFヘッダ等を除き，データチャンク相当としてファイルサイズから簡易にヘッダ20Bを差し引く
    # （論文: 同一データセット内でヘッダはほぼ一定として無視）
    header_bytes = 20
    payload_bytes = max(len(raw) - header_bytes, 1)
    decoded = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)
    return int(payload_bytes * 8), decoded


def l2_sum_uint8(a: np.ndarray, b: np.ndarray) -> float:
    """uint8 画像間の画素和二乗誤差を [0,1] スケールで計算する．

    Args:
        a (np.ndarray): 形状 (H, W, C) uint8．
        b (np.ndarray): 形状 (H, W, C) uint8．

    Returns:
        float: Σ (a/255 - b/255)^2．
    """
    af = a.astype(np.float32) / 255.0
    bf = b.astype(np.float32) / 255.0
    return float(np.sum((af - bf) ** 2))


def webp_bits_for_target_distortion(
    img_u8: np.ndarray,
    target_l2: float,
    quality_grid: list[int] | None = None,
) -> dict[str, float]:
    """目標歪みに最も近い WebP 品質でのペイロードビット数を推定する．

    Args:
        img_u8 (np.ndarray): 元画像 uint8 HWC．
        target_l2 (float): NECSTが達成した画像あたり L2 和．
        quality_grid (list[int] | None): 探索する品質値．

    Returns:
        dict[str, float]: payload_bits, achieved_l2, quality．
    """
    if quality_grid is None:
        quality_grid = list(range(1, 101))

    best: dict[str, float] | None = None
    # 歪みが target 以下で最大品質（=最小ビット）を優先し，
    # 不可能なら |d - target| 最小を採用
    feasible: list[dict[str, float]] = []
    for q in quality_grid:
        bits, dec = webp_encode_payload_bits(img_u8, q)
        d = l2_sum_uint8(img_u8, dec)
        item = {"payload_bits": float(bits), "achieved_l2": d, "quality": float(q)}
        if d <= target_l2 + 1e-8:
            feasible.append(item)
        if best is None or abs(d - target_l2) < abs(best["achieved_l2"] - target_l2):
            best = item

    if feasible:
        # 目標歪みを満たす候補のうち最小ビット
        return min(feasible, key=lambda x: x["payload_bits"])
    assert best is not None
    return best


@torch.no_grad()
def evaluate_necst_per_image_distortion(
    model: NECST,
    images: torch.Tensor,
    batch_size: int = 100,
    device: torch.device | None = None,
) -> np.ndarray:
    """NECSTの画像あたり L2 和を全画像について計算する．

    Args:
        model (NECST): 学習済みモデル．
        images (torch.Tensor): 形状 (N, C, H, W)．
        batch_size (int): バッチサイズ．
        device (torch.device | None): デバイス．

    Returns:
        np.ndarray: 形状 (N,) の画像あたり L2 和．
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    dists: list[np.ndarray] = []
    for start in range(0, images.size(0), batch_size):
        batch = images[start : start + batch_size].to(device)
        out = model(batch, n_samples=1, deterministic=False)
        recon = out["recon"][0]
        per = ((recon - batch) ** 2).sum(dim=(1, 2, 3)).cpu().numpy()
        dists.append(per)
    return np.concatenate(dists, axis=0)


def estimate_webp_bits_for_run(
    dataset: str,
    noise: float,
    seed: int = 0,
    max_images: int | None = 1000,
    batch_size: int = 100,
) -> dict[str, Any]:
    """1実験条件について WebP+理想符号の必要ビット数を推定する．

    Args:
        dataset (str): データセット名．
        noise (float): BSCノイズ ε．
        seed (int): シード．
        max_images (int | None): 評価画像数上限（Noneで全件）．
        batch_size (int): バッチサイズ．

    Returns:
        dict[str, Any]: m, mean_necst_l2, mean_webp_bits, mean_ideal_bits 等．
    """
    defaults = DATASET_DEFAULTS[dataset]
    hp_name = (
        f"noise{noise}_bits{defaults['n_bits']}_lr{defaults['lr']}_bs{batch_size}"
    )
    run_dir = OUTPUT_ROOT / dataset / hp_name / str(seed)
    if not run_already_done(run_dir):
        raise FileNotFoundError(f"学習結果が未完了: {run_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(
        weight_path=str(run_dir / "best_model.pth"),
        seed=seed,
        dataset=dataset,
        n_bits=defaults["n_bits"],
        noise=noise,
        vimco_samples=5,
        reg_param=defaults["reg_param"],
    ).to(device)

    _, _, test_x = load_splits(dataset, seed=seed)
    if max_images is not None:
        test_x = test_x[:max_images]

    necst_l2 = evaluate_necst_per_image_distortion(
        model, test_x, batch_size=batch_size, device=device
    )

    webp_bits_list: list[float] = []
    achieved_list: list[float] = []
    for i in tqdm(range(test_x.size(0)), leave=False, desc=f"webp-{dataset}-ε{noise}"):
        img_u8 = tensor_to_uint8_hwc(test_x[i])
        result = webp_bits_for_target_distortion(img_u8, float(necst_l2[i]))
        webp_bits_list.append(result["payload_bits"])
        achieved_list.append(result["achieved_l2"])

    capacity = bsc_capacity(noise)
    webp_bits = np.asarray(webp_bits_list, dtype=float)
    mean_webp = float(np.mean(webp_bits))
    # 画像間の標本標準偏差．追加ビットは f(d)/C - m なので SD も 1/C 倍．
    std_webp = float(np.std(webp_bits, ddof=1)) if webp_bits.size > 1 else 0.0
    if capacity > 1e-12:
        mean_ideal = mean_webp / capacity
        additional = mean_ideal - float(defaults["n_bits"])
        std_additional = std_webp / capacity
    else:
        mean_ideal = float("inf")
        additional = float("inf")
        std_additional = float("nan")

    out = {
        "dataset": dataset,
        "noise": noise,
        "seed": seed,
        "n_bits_m": int(defaults["n_bits"]),
        "n_images": int(test_x.size(0)),
        "mean_necst_l2_sum": float(np.mean(necst_l2)),
        "std_necst_l2_sum": float(np.std(necst_l2)),
        "mean_webp_payload_bits": mean_webp,
        "std_webp_payload_bits": std_webp,
        "std_additional_bits_vs_m": std_additional,
        "mean_webp_achieved_l2": float(np.mean(achieved_list)),
        "bsc_capacity": capacity,
        "mean_ideal_channel_bits": mean_ideal,
        "additional_bits_vs_m": additional,
        "run_dir": str(run_dir),
    }
    out_path = run_dir / "webp_bits.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=4)
    return out


def main() -> None:
    """完了済み NECST 条件について WebP ビット推定を一括実行する．

    全 seed ディレクトリを走査し，seed ごとの webp_bits.json を保存する．
    """
    datasets = ["cifar10", "svhn", "celeba"]
    noises = list(FIGURE2_NOISE_LEVELS)
    results: list[dict[str, Any]] = []
    for dataset in datasets:
        for noise in noises:
            hp = DATASET_DEFAULTS[dataset]
            hp_name = f"noise{noise}_bits{hp['n_bits']}_lr{hp['lr']}_bs100"
            hp_dir = OUTPUT_ROOT / dataset / hp_name
            if not hp_dir.exists():
                print(f"skip missing: {hp_dir}")
                continue
            seed_dirs = sorted(
                [p for p in hp_dir.iterdir() if p.is_dir() and p.name.isdigit()],
                key=lambda p: int(p.name),
            )
            for run_dir in seed_dirs:
                seed = int(run_dir.name)
                if not run_already_done(run_dir):
                    print(f"skip unfinished: {run_dir}")
                    continue
                try:
                    out = estimate_webp_bits_for_run(
                        dataset, noise, seed=seed, max_images=1000
                    )
                    results.append(out)
                    print(
                        f"{dataset} ε={noise} seed={seed}: m={out['n_bits_m']} "
                        f"ideal_bits={out['mean_ideal_channel_bits']:.1f} "
                        f"additional={out['additional_bits_vs_m']:.1f}"
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"failed {dataset} ε={noise} seed={seed}: {exc}")

    summary_path = OUTPUT_ROOT / "webp_summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"saved: {summary_path}")


if __name__ == "__main__":
    main()
