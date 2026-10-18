"""RGBデータセット（CIFAR-10 / SVHN / CelebA）の DataLoader 定義．"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".ai" / "ai-dev-kit" / "src"))
from machine_learning_utils import set_seed  # noqa: E402

DATA_ROOT = ROOT / "datasets" / "ex001_rgb_webp_necst"


class NumpyImageDataset(Dataset):
    """メモリ上の画像テンソルを返す簡易データセット．"""

    def __init__(self, images: torch.Tensor) -> None:
        """初期化する．

        Args:
            images (torch.Tensor): 形状 (N, C, H, W)，値域 [0, 1]．
        """
        self.images = images

    def __len__(self) -> int:
        """データ数を返す．

        Returns:
            int: サンプル数．
        """
        return int(self.images.size(0))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """1サンプルを返す（自己再構成のため入力=教師）．

        Args:
            idx (int): インデックス．

        Returns:
            tuple[torch.Tensor, torch.Tensor]: (入力, 教師)．いずれも形状 (C, H, W)．
        """
        x = self.images[idx]
        return x, x


def _to_nchw_float(images: np.ndarray) -> torch.Tensor:
    """uint8 HWC / NHWC 配列を float NCHW [0,1] に変換する．

    Args:
        images (np.ndarray): 形状 (N, H, W, C) の uint8 または float．

    Returns:
        torch.Tensor: 形状 (N, C, H, W)，値域 [0, 1]．
    """
    arr = images.astype(np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    tensor = torch.from_numpy(arr)
    if tensor.dim() == 4 and tensor.size(-1) in (1, 3):
        tensor = tensor.permute(0, 3, 1, 2).contiguous()
    return tensor


def _prepare_cifar10_from_hf(seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """HuggingFace Hub から CIFAR-10 を取得して分割する．

    Args:
        seed (int): 検証分割の乱数シード．

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: train/valid/test．
    """
    # プロジェクト直下の datasets/ ディレクトリと名前が衝突しないよう隔離する
    import importlib

    hf_datasets = importlib.import_module("datasets")
    ds = hf_datasets.load_dataset("uoft-cs/cifar10")
    train_x = np.stack([np.asarray(x["img"]) for x in ds["train"]], axis=0)
    test_x = np.stack([np.asarray(x["img"]) for x in ds["test"]], axis=0)
    idx = np.arange(len(train_x))
    train_idx, valid_idx = train_test_split(
        idx, test_size=0.1, random_state=seed, shuffle=True
    )
    return (
        _to_nchw_float(train_x[train_idx]),
        _to_nchw_float(train_x[valid_idx]),
        _to_nchw_float(test_x),
    )


def prepare_cifar10(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CIFAR-10を取得し，train/valid/test に分割する．

    Args:
        seed (int): 検証分割の乱数シード．

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            train/valid/test 画像テンソル (N, 3, 32, 32)．
    """
    out_dir = DATA_ROOT / "cifar10"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / f"splits_seed{seed}.pt"
    if cache.exists():
        data = torch.load(cache, weights_only=True)
        return data["train"], data["valid"], data["test"]

    try:
        raw = datasets.CIFAR10(root=str(out_dir / "raw"), train=True, download=True)
        test_raw = datasets.CIFAR10(root=str(out_dir / "raw"), train=False, download=True)
        train_x = np.stack([np.asarray(img) for img, _ in raw], axis=0)
        test_x = np.stack([np.asarray(img) for img, _ in test_raw], axis=0)
        idx = np.arange(len(train_x))
        train_idx, valid_idx = train_test_split(
            idx, test_size=0.1, random_state=seed, shuffle=True
        )
        train_t = _to_nchw_float(train_x[train_idx])
        valid_t = _to_nchw_float(train_x[valid_idx])
        test_t = _to_nchw_float(test_x)
    except Exception:
        # Toronto公式ミラーが遅い／失敗する場合のフォールバック
        train_t, valid_t, test_t = _prepare_cifar10_from_hf(seed)

    torch.save({"train": train_t, "valid": valid_t, "test": test_t}, cache)
    return train_t, valid_t, test_t


def _prepare_svhn_from_hf(seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """HuggingFace Hub から SVHN を取得して分割する．

    Args:
        seed (int): 検証分割の乱数シード．

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: train/valid/test．
    """
    import importlib

    hf_datasets = importlib.import_module("datasets")
    # train / extra / test を結合して論文設定に近づける
    train_ds = hf_datasets.load_dataset("uoft-cs/svhn", "cropped_digits", split="train")
    extra_ds = hf_datasets.load_dataset("uoft-cs/svhn", "cropped_digits", split="extra")
    test_ds = hf_datasets.load_dataset("uoft-cs/svhn", "cropped_digits", split="test")

    def _imgs(split_ds) -> np.ndarray:
        key = "image" if "image" in split_ds.features else "img"
        return np.stack([np.asarray(x[key]) for x in split_ds], axis=0)

    train_x = np.concatenate([_imgs(train_ds), _imgs(extra_ds)], axis=0)
    test_x = _imgs(test_ds)
    idx = np.arange(len(train_x))
    train_idx, valid_idx = train_test_split(
        idx, test_size=10000, random_state=seed, shuffle=True
    )
    return (
        _to_nchw_float(train_x[train_idx]),
        _to_nchw_float(train_x[valid_idx]),
        _to_nchw_float(test_x),
    )


def prepare_svhn(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SVHN（extra+train）を取得し，検証10kを確保して分割する．

    Args:
        seed (int): 検証分割の乱数シード．

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            train/valid/test 画像テンソル (N, 3, 32, 32)．
    """
    out_dir = DATA_ROOT / "svhn"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / f"splits_seed{seed}.pt"
    if cache.exists():
        data = torch.load(cache, weights_only=True)
        return data["train"], data["valid"], data["test"]

    try:
        train_raw = datasets.SVHN(root=str(out_dir / "raw"), split="train", download=True)
        extra_raw = datasets.SVHN(root=str(out_dir / "raw"), split="extra", download=True)
        test_raw = datasets.SVHN(root=str(out_dir / "raw"), split="test", download=True)
        train_x = np.concatenate(
            [
                np.transpose(train_raw.data, (0, 2, 3, 1)),
                np.transpose(extra_raw.data, (0, 2, 3, 1)),
            ],
            axis=0,
        )
        test_x = np.transpose(test_raw.data, (0, 2, 3, 1))
        idx = np.arange(len(train_x))
        train_idx, valid_idx = train_test_split(
            idx, test_size=10000, random_state=seed, shuffle=True
        )
        train_t = _to_nchw_float(train_x[train_idx])
        valid_t = _to_nchw_float(train_x[valid_idx])
        test_t = _to_nchw_float(test_x)
    except Exception:
        train_t, valid_t, test_t = _prepare_svhn_from_hf(seed)

    torch.save({"train": train_t, "valid": valid_t, "test": test_t}, cache)
    return train_t, valid_t, test_t


def _prepare_celeba_from_hf(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """HuggingFace Hub から CelebA を取得し 64×64 に前処理する．

    Google Drive のレート制限で torchvision 取得が失敗したときのフォールバック．

    Args:
        seed (int): 公式 split が無い場合の乱数シード（未使用；split 付きデータセットを優先）．

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: train/valid/test (N, 3, 64, 64)．
    """
    import importlib

    from PIL import Image
    from tqdm import tqdm

    del seed  # 公式 split を使うため未使用
    hf_datasets = importlib.import_module("datasets")
    # Google Drive 代替の公開ミラーを順に試す
    last_err: Exception | None = None
    raw = None
    for repo in (
        "flwrlabs/celeba",
        "nielsr/CelebA-faces",
    ):
        try:
            print(f"Trying HF CelebA mirror: {repo}")
            raw = hf_datasets.load_dataset(repo)
            break
        except Exception as err:  # noqa: BLE001
            last_err = err
            print(f"  failed: {type(err).__name__}: {err}")
    if raw is None:
        raise RuntimeError(f"CelebA HF mirrors unavailable: {last_err}")

    transform = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ]
    )

    def _convert_split(split_name: str) -> torch.Tensor:
        if split_name not in raw:
            # 単一 split しか無い場合は後段で分割する
            raise KeyError(split_name)
        split_ds = raw[split_name]
        key = "image" if "image" in split_ds.features else "img"
        imgs: list[torch.Tensor] = []
        for row in tqdm(split_ds, leave=False, desc=f"celeba-{split_name}"):
            img = row[key]
            if not isinstance(img, Image.Image):
                img = Image.fromarray(np.asarray(img)).convert("RGB")
            else:
                img = img.convert("RGB")
            # すでに顔アライン済みなら CenterCrop(178) は不要な場合がある
            w, h = img.size
            if min(w, h) >= 178:
                img = transforms.functional.center_crop(img, 178)
            imgs.append(transform(img))
        return torch.stack(imgs, dim=0)

    # split 名のゆれに対応
    alias = {
        "train": ["train", "training"],
        "valid": ["valid", "validation", "val"],
        "test": ["test", "testing"],
    }
    tensors: dict[str, torch.Tensor] = {}
    for std_name, candidates in alias.items():
        for cand in candidates:
            try:
                tensors[std_name] = _convert_split(cand)
                break
            except (KeyError, ValueError):
                continue

    if len(tensors) == 3:
        return tensors["train"], tensors["valid"], tensors["test"]

    # split が無い／不完全なら全画像を 90/5/5 に分割
    all_key = next(iter(raw.keys()))
    key = "image" if "image" in raw[all_key].features else "img"
    all_imgs: list[torch.Tensor] = []
    for row in tqdm(raw[all_key], leave=False, desc="celeba-all"):
        img = row[key]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img)).convert("RGB")
        else:
            img = img.convert("RGB")
        w, h = img.size
        if min(w, h) >= 178:
            img = transforms.functional.center_crop(img, 178)
        all_imgs.append(transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor()])(img))
    x = torch.stack(all_imgs, dim=0)
    n = x.size(0)
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(n, generator=g)
    n_train = int(0.9 * n)
    n_valid = int(0.05 * n)
    train_t = x[perm[:n_train]]
    valid_t = x[perm[n_train : n_train + n_valid]]
    test_t = x[perm[n_train + n_valid :]]
    return train_t, valid_t, test_t


def prepare_celeba(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CelebAを取得し，顔領域を64×64へリサイズして分割する．

    Args:
        seed (int): 分割の再現用シード（公式splitを優先）．

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            train/valid/test 画像テンソル (N, 3, 64, 64)．
    """
    out_dir = DATA_ROOT / "celeba"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / f"splits_seed{seed}.pt"
    if cache.exists():
        data = torch.load(cache, weights_only=True)
        return data["train"], data["valid"], data["test"]

    transform = transforms.Compose(
        [
            transforms.CenterCrop(178),
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ]
    )
    try:
        # torchvision の公式 split（Google Drive）
        train_ds = datasets.CelebA(
            root=str(out_dir / "raw"), split="train", transform=transform, download=True
        )
        valid_ds = datasets.CelebA(
            root=str(out_dir / "raw"), split="valid", transform=transform, download=True
        )
        test_ds = datasets.CelebA(
            root=str(out_dir / "raw"), split="test", transform=transform, download=True
        )

        def _stack(ds: Dataset) -> torch.Tensor:
            imgs = []
            for i in range(len(ds)):  # type: ignore[arg-type]
                img, _ = ds[i]
                imgs.append(img)
            return torch.stack(imgs, dim=0)

        train_t = _stack(train_ds)
        valid_t = _stack(valid_ds)
        test_t = _stack(test_ds)
    except Exception as exc:
        print(f"CelebA torchvision download failed ({type(exc).__name__}); using HF fallback")
        train_t, valid_t, test_t = _prepare_celeba_from_hf(seed)

    torch.save({"train": train_t, "valid": valid_t, "test": test_t}, cache)
    return train_t, valid_t, test_t


DATASET_PREPARE: dict[str, Callable[[int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {
    "cifar10": prepare_cifar10,
    "svhn": prepare_svhn,
    "celeba": prepare_celeba,
}


def load_splits(
    dataset: str,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """データセット名に応じた train/valid/test を返す．

    Args:
        dataset (str): 'cifar10' / 'svhn' / 'celeba'．
        seed (int): 分割シード．

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: train, valid, test．
    """
    key = dataset.lower()
    if key not in DATASET_PREPARE:
        raise ValueError(f"未知のデータセット: {dataset}")
    return DATASET_PREPARE[key](seed)


def load_dataloader(
    seed: int = 0,
    batch_size: int = 100,
    dataset: str = "cifar10",
) -> tuple[DataLoader, DataLoader]:
    """学習／検証用 DataLoader を生成する．

    Args:
        seed (int): 乱数シード．
        batch_size (int): バッチサイズ．
        dataset (str): データセット名．

    Returns:
        tuple[DataLoader, DataLoader]: train_dataloader, test_dataloader（検証用）．
            規約上の命名に合わせ，第2戻り値は検証セットとする．
    """
    set_seed(seed)
    train_x, valid_x, _ = load_splits(dataset, seed=seed)
    train_ds = NumpyImageDataset(train_x)
    valid_ds = NumpyImageDataset(valid_x)
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        num_workers=0,
        drop_last=False,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )
    return train_loader, valid_loader


def load_test_dataloader(
    batch_size: int = 100,
    dataset: str = "cifar10",
    seed: int = 0,
) -> DataLoader:
    """テスト用 DataLoader を生成する．

    Args:
        batch_size (int): バッチサイズ．
        dataset (str): データセット名．
        seed (int): 分割シード（キャッシュ整合用）．

    Returns:
        DataLoader: テスト DataLoader．
    """
    _, _, test_x = load_splits(dataset, seed=seed)
    return DataLoader(
        NumpyImageDataset(test_x),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )
