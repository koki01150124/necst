"""論文 Figure 2 から読み取った参照曲線（追加ビット vs チャネルノイズ）．

Choi et al., ICML 2019, Figure 2 を PDF から画素レベルで数値化した値．
横軸は ε ∈ {0.0, 0.1, 0.2, 0.3, 0.4}（ε=0.5 は容量 0 のため図に含まれない）．
縦軸は WebP+理想チャネル符号が NECST の歪みに到達するのに要する追加ビット数．
"""

from __future__ import annotations

# dataset -> {noise: additional_bits_vs_m}
PAPER_FIGURE2_ADDITIONAL_BITS: dict[str, dict[float, float]] = {
    "cifar10": {
        0.0: 1509.0,
        0.1: 2075.0,
        0.2: 3170.0,
        0.3: 5962.0,
        0.4: 18717.0,
    },
    "celeba": {
        0.0: 9057.0,
        0.1: 12075.0,
        0.2: 17736.0,
        0.3: 32453.0,
        0.4: 95849.0,
    },
    "svhn": {
        0.0: 6792.0,
        0.1: 9245.0,
        0.2: 13585.0,
        0.3: 26604.0,
        0.4: 91698.0,
    },
}

# 論文 Figure 2 の縦軸上限（見た目の揃い用）
PAPER_FIGURE2_YLIM: dict[str, float] = {
    "cifar10": 20000.0,
    "celeba": 100000.0,
    "svhn": 100000.0,
}


def paper_curve(dataset: str) -> tuple[list[float], list[float]]:
    """論文 Figure 2 の (noise, additional_bits) 列を返す．

    Args:
        dataset (str): 'cifar10' | 'celeba' | 'svhn'．

    Returns:
        tuple[list[float], list[float]]: (noise_list, bits_list)．
    """
    curve = PAPER_FIGURE2_ADDITIONAL_BITS[dataset]
    noises = sorted(curve.keys())
    bits = [curve[n] for n in noises]
    return noises, bits
