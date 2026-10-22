"""Figure 4 の潜在空間の補間を実行し，結果を保存する．

    python programs/ex008_mnist_latent_interpolation/interpolate.py

1. モデルとチェックポイント，テスト集合のラベル対応を確かめる（`checkpoint_check.json`，`label_check.json`）．
2. 6 → 3，8 → 4 の開始画像と終了画像を，各クラスでテスト集合の最初の画像として選ぶ．
3. 学習済みエンコーダで 100 bit の二値潜在表現にする．
4. 開始と終了で値が異なるビットを，順序 seed で決まるランダムな順序に並べ，1 bit ずつ反転する（最短 Hamming 経路）．
5. 各ステップの潜在表現を同じデコーダで復号し，画素確率を保存する．

学習は行わない．モデルは ex003 の NECST（ε = 0.1，seed 0，200 epoch）である．
"""

from __future__ import annotations

import csv
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data import RAW_DIR, build_test_labels, label_check, load_binarized_test, select_pair, sha256_file  # noqa: E402
from model import MAIN_EPS, MAIN_MODEL_SEED, N_BITS, decode_probs, encode_bits, load_model, run_dir  # noqa: E402

ROOT = HERE.parents[1]
OUTPUT_ROOT = ROOT / "outputs" / "ex008_mnist_latent_interpolation"
LOG_PATH = OUTPUT_ROOT / "run.log"

# ---------------------------------------------------------------------------
# Order 029 の実験条件
# - モデル: ex003 の NECST（Static Binarized MNIST 50k/10k/10k，100 bit，200 epoch，ε = 0.1，学習 seed 0）
#   ε は論文に明記がないため 0.1 を暫定で使う
# - ペア: Figure 4（a）6 → 3，（b）8 → 4．各クラスでテスト集合の最初の画像
# - 潜在ビット: エンコーダの最頻値 1[f >= 0]．BSC を通さない
# - 補間: 異なるビットをランダムな順序で 1 bit ずつ反転（最短 Hamming 経路）．主図は順序 seed 0，補助に 1，2
# - 復号: デコーダの画素確率（シグモイド）．追加ノイズや画素サンプリングなし
# ---------------------------------------------------------------------------
PAIRS = [(6, 3), (8, 4)]
ORDER_SEEDS = [0, 1, 2]
MAIN_ORDER_SEED = 0


def log(message: str) -> None:
    """標準出力とログファイルに 1 行出す．

    Args:
        message (str): 出力する文．

    Returns:
        None
    """
    stamped = time.strftime("[%Y-%m-%d %H:%M:%S] ") + message
    print(stamped, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as handle:
        handle.write(stamped + "\n")


def flip_order(start: np.ndarray, end: np.ndarray, order_seed: int) -> np.ndarray:
    """開始と終了で値が異なるビットの番号を，順序 seed によるランダムな順に並べる．

    Args:
        start (np.ndarray): 形状 (100,) の 0/1．
        end (np.ndarray): 形状 (100,) の 0/1．
        order_seed (int): `np.random.default_rng` の seed．

    Returns:
        np.ndarray: 形状 (d,) の int64．d は start と end の Hamming 距離．
    """
    differing = np.flatnonzero(np.asarray(start) != np.asarray(end))
    return np.random.default_rng(order_seed).permutation(differing).astype(np.int64)


def interpolation_path(start: np.ndarray, end: np.ndarray, order: np.ndarray) -> np.ndarray:
    """開始から 1 bit ずつ反転していく潜在表現の列を作る．

    Args:
        start (np.ndarray): 形状 (100,) の 0/1．
        end (np.ndarray): 形状 (100,) の 0/1．
        order (np.ndarray): 反転するビットの番号の列．

    Returns:
        np.ndarray: 形状 (d + 1, 100) の uint8．0 行目が開始，最後の行が終了と一致する．
    """
    path = np.empty((len(order) + 1, start.size), dtype=np.uint8)
    current = np.asarray(start, dtype=np.uint8).copy()
    path[0] = current
    for step, bit in enumerate(order, start=1):
        current[bit] ^= 1
        path[step] = current
    if not np.array_equal(path[-1], end):
        raise RuntimeError("補間の終点が終了画像の潜在表現と一致しません")
    return path


def checkpoint_report(eps: float, seed: int) -> dict[str, Any]:
    """使用するチェックポイントの学習条件と完了状況をまとめる．

    Args:
        eps (float): 学習時の ε．
        seed (int): 学習 seed．

    Returns:
        dict[str, Any]: 設定，ログの epoch 数，最良 epoch，テスト指標，SHA-256，読み込みと形状の確認．
    """
    directory = run_dir(eps, seed)
    config = json.loads((directory / "config.json").read_text())
    log_json = json.loads((directory / "log.json").read_text())
    metrics = json.loads((directory / "test_metrics.json").read_text())
    val = np.asarray(log_json["val_mean_bce"], dtype=float)
    model = load_model(eps, seed)
    probe = torch.randint(0, 2, (4, 784), generator=torch.Generator().manual_seed(0)).float()
    bits, probs = encode_bits(model, probe)
    recon = decode_probs(model, bits)
    return {
        "run_dir": str(directory.relative_to(ROOT)),
        "checkpoint": "best_model.pth（検証 BCE 最小の epoch）",
        "best_model_sha256": sha256_file(directory / "best_model.pth"),
        "config": config,
        "n_logged_epochs": int(val.size - 1),
        "completed": bool(val.size - 1 == int(config["epochs"]) and (directory / "test_metrics.json").is_file()),
        "best_epoch_by_val_bce": int(np.argmin(val[1:]) + 1),
        "test_hamming_rate_ex003": float(metrics["hamming_rate"]),
        "encoder_layers": [list(model.encoder.fc_hidden.weight.shape), list(model.encoder.fc_out.weight.shape)],
        "decoder_layers": [list(model.decoder.fc1.weight.shape), list(model.decoder.fc2.weight.shape), list(model.decoder.fc_out.weight.shape)],
        "latent_shape": list(bits.shape),
        "latent_binary": bool(torch.all((bits == 0) | (bits == 1))),
        "encoder_prob_shape": list(probs.shape),
        "decoded_shape": list(recon.shape),
    }


def _write_steps_csv(path: Path, order: np.ndarray, bits_path: np.ndarray, start_bits: np.ndarray, end_bits: np.ndarray, probs: np.ndarray, start_img: np.ndarray, end_img: np.ndarray) -> None:
    """各ステップの反転ビットと，開始・終了からの Hamming 距離，復号画像と入力画像の差を CSV に書く．

    Args:
        path (Path): 保存先．
        order (np.ndarray): 反転するビットの番号 (d,)．
        bits_path (np.ndarray): 潜在表現の列 (d + 1, 100)．
        start_bits (np.ndarray): 開始の潜在表現 (100,)．
        end_bits (np.ndarray): 終了の潜在表現 (100,)．
        probs (np.ndarray): 復号した画素確率 (d + 1, 784)．
        start_img (np.ndarray): 開始画像 (784,)．
        end_img (np.ndarray): 終了画像 (784,)．

    Returns:
        None
    """
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "flipped_bit", "new_value", "hamming_to_start", "hamming_to_end", "hamming_to_previous", "pixel_hamming_to_start_image", "pixel_hamming_to_end_image", "mean_abs_prob_change", "bits"])
        for step in range(bits_path.shape[0]):
            flipped = int(order[step - 1]) if step > 0 else ""
            new_value = int(bits_path[step, order[step - 1]]) if step > 0 else ""
            hard = (probs[step] >= 0.5).astype(np.float32)
            writer.writerow(
                [
                    step,
                    flipped,
                    new_value,
                    int(np.sum(bits_path[step] != start_bits)),
                    int(np.sum(bits_path[step] != end_bits)),
                    int(np.sum(bits_path[step] != bits_path[step - 1])) if step > 0 else 0,
                    int(np.sum(hard != start_img)),
                    int(np.sum(hard != end_img)),
                    float(np.abs(probs[step] - probs[step - 1]).mean()) if step > 0 else 0.0,
                    "".join(str(int(bit)) for bit in bits_path[step]),
                ]
            )


def run_pair(model: torch.nn.Module, images: np.ndarray, start_digit: int, end_digit: int, order_seed: int) -> dict[str, Any]:
    """1 つのペアと順序 seed について補間を実行して保存する．

    Args:
        model (torch.nn.Module): `BinaryJSCC`．
        images (np.ndarray): 二値テスト画像 (10000, 784)．
        start_digit (int): 開始の数字．
        end_digit (int): 終了の数字．
        order_seed (int): 反転順序の seed．

    Returns:
        dict[str, Any]: ペア，画像番号，Hamming 距離，ステップ数，保存先．
    """
    pair = select_pair(start_digit, end_digit)
    x = torch.from_numpy(images[[pair["start_index"], pair["end_index"]]])
    bits, enc_probs = encode_bits(model, x)
    start_bits, end_bits = bits[0].numpy(), bits[1].numpy()
    order = flip_order(start_bits, end_bits, order_seed)
    path = interpolation_path(start_bits, end_bits, order)
    probs = decode_probs(model, torch.from_numpy(path)).numpy()
    target = OUTPUT_ROOT / f"{start_digit}to{end_digit}" / f"eps{MAIN_EPS:.1f}_seed{MAIN_MODEL_SEED}" / f"order{order_seed}"
    target.mkdir(parents=True, exist_ok=True)
    np.savez(
        target / "interpolation.npz",
        start_image=images[pair["start_index"]],
        end_image=images[pair["end_index"]],
        start_bits=start_bits,
        end_bits=end_bits,
        start_encoder_probs=enc_probs[0].numpy(),
        end_encoder_probs=enc_probs[1].numpy(),
        order=order,
        bits_path=path,
        decoded_probs=probs,
    )
    _write_steps_csv(target / "steps.csv", order, path, start_bits, end_bits, probs, images[pair["start_index"]], images[pair["end_index"]])
    summary = {
        **pair,
        "start_digit": start_digit,
        "end_digit": end_digit,
        "order_seed": order_seed,
        "model_eps": MAIN_EPS,
        "model_seed": MAIN_MODEL_SEED,
        "hamming_distance": int(len(order)),
        "n_images": int(path.shape[0]),
        "order": order.tolist(),
        "start_bits": "".join(str(int(b)) for b in start_bits),
        "end_bits": "".join(str(int(b)) for b in end_bits),
        "start_encoder_uncertain_bits": int(np.sum(np.abs(enc_probs[0].numpy() - 0.5) < 0.4)),
        "end_encoder_uncertain_bits": int(np.sum(np.abs(enc_probs[1].numpy() - 0.5) < 0.4)),
        "start_reconstruction_pixel_errors": int(np.sum((probs[0] >= 0.5) != (images[pair["start_index"]] >= 0.5))),
        "end_reconstruction_pixel_errors": int(np.sum((probs[-1] >= 0.5) != (images[pair["end_index"]] >= 0.5))),
        "latent_selection": "1[f >= 0]（エンコーダ確率の最頻値，BSC なし）",
        "decoding": "sigmoid(decoder logits)，サンプリングなし",
        "dir": str(target.relative_to(ROOT)),
    }
    (target / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    log(
        f"補間 {start_digit}→{end_digit} 順序seed={order_seed} 開始=test#{pair['start_index']}（MNIST#{pair['start_mnist_index']}） "
        f"終了=test#{pair['end_index']}（MNIST#{pair['end_mnist_index']}） Hamming={len(order)} 画像数={path.shape[0]}"
    )
    return summary


def main() -> None:
    """Phase 1 の確認と Phase 2 の補間を実行する．

    Returns:
        None
    """
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    log("開始 ex008 潜在空間の補間")
    report = checkpoint_report(MAIN_EPS, MAIN_MODEL_SEED)
    (OUTPUT_ROOT / "checkpoint_check.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    log(f"チェックポイント {report['run_dir']} 完了={report['completed']} epoch={report['n_logged_epochs']} 最良epoch={report['best_epoch_by_val_bce']}")
    labels = build_test_labels()
    check = label_check(labels)
    check["mnist_raw_sha256"] = {name: sha256_file(RAW_DIR / name) for name in ("t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")}
    (OUTPUT_ROOT / "label_check.json").write_text(json.dumps(check, indent=2, ensure_ascii=False))
    log(f"ラベル対応 一意={check['n_unique_matches']}/{check['n_images']} クラス数一致={check['class_counts_equal']} ラベル順={check['labels_nondecreasing_in_amat_order']}")
    images = load_binarized_test()
    model = load_model(MAIN_EPS, MAIN_MODEL_SEED)
    summaries = [run_pair(model, images, start, end, seed) for (start, end), seed in itertools.product(PAIRS, ORDER_SEEDS)]
    (OUTPUT_ROOT / "interpolation_summary.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False))
    log("完了 ex008 潜在空間の補間")


if __name__ == "__main__":
    main()
