"""VIMCO の勾配と Batch Normalization の動作を，既存モデルを使わずに検証する．"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train import build_vimco_loss  # noqa: E402

OUT = ROOT / "outputs" / "ex001_rgb_webp_necst" / "diagnostics" / "specification"


def softmax_weights(values: torch.Tensor) -> torch.Tensor:
    """K 次元の logsumexp 正規化重みを返す．

    Args:
        values (torch.Tensor): 形状 (K, 1)．

    Returns:
        torch.Tensor: 形状 (K, 1)．総和は 1．
    """
    return torch.exp(values - torch.logsumexp(values, dim=0, keepdim=True))


def finite_difference(fn, x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """スカラー関数の中心差分を返す．

    Args:
        fn: スカラーを受け取りスカラー Tensor を返す関数．
        x (torch.Tensor): 形状 () の点．
        eps (float): 差分幅．

    Returns:
        torch.Tensor: 形状 () の勾配近似．
    """
    return (fn(x + eps) - fn(x - eps)) / (2.0 * eps)


def check_vimco_matches_formula() -> dict:
    """現行 VIMCO が公式と同じ代数であるかを数値で確認する．

    Returns:
        dict: 重みの総和，leave-one-out の最大差，有限差分との差．
    """
    torch.manual_seed(0)
    nll = torch.tensor([[1.0, 4.0], [2.0, 0.5], [0.3, 3.0], [5.0, 1.5], [1.2, 2.2]])
    local_l, w, bound = build_vimco_loss(nll)
    w_sum_err = float((w.sum(dim=0) - 1.0).abs().max())

    # 公式と同じく，i 番目を他の算術平均で置き換えて logsumexp する．
    manual = []
    for i in range(nll.size(0)):
        others = torch.cat([nll[:i], nll[i + 1 :]], dim=0).mean(dim=0, keepdim=True)
        replaced = nll.clone()
        replaced[i] = others[0]
        manual.append(torch.logsumexp(replaced, dim=0) - np.log(nll.size(0)))
    manual_l = bound.unsqueeze(0) - torch.stack(manual, dim=0)
    loo_err = float((local_l - manual_l).abs().max())

    # デコーダ代理目的の有限差分．再構成は全サンプル共通のスカラー theta．
    targets = torch.tensor([0.0, 0.0, 0.0, 0.0, 3.0]).view(5, 1)

    def theta_loss_at(theta: torch.Tensor) -> torch.Tensor:
        sse = (theta - targets) ** 2
        weights = softmax_weights(sse).detach()
        return (weights * sse).sum()

    theta0 = torch.tensor(0.0, requires_grad=True)
    loss0 = theta_loss_at(theta0)
    grad = torch.autograd.grad(loss0, theta0)[0]
    fd = finite_difference(lambda t: theta_loss_at(t.detach()), theta0.detach())
    return {
        "weight_sum_max_abs_error": w_sum_err,
        "leave_one_out_max_abs_error": loo_err,
        "decoder_grad_at_0": float(grad),
        "decoder_finite_difference": float(fd),
        "decoder_grad_abs_error": float(abs(grad - fd)),
        "official_weights_at_0": softmax_weights(targets ** 2).view(-1).tolist(),
        "paper_weights_if_logp_equals_minus_sse": softmax_weights(-(targets ** 2)).view(-1).tolist(),
    }


def check_gradient_directions() -> dict:
    """公式の最小化と，log p = -二乗和 と置いた式 (6) の勾配方向を比較する．

    log p = -二乗和 は 2σ^2 = 1 かつ定数項を落とした場合であり，論文の指定ではない．

    Returns:
        dict: デコーダ勾配，エンコーダ勾配，目的関数値．
    """
    targets = torch.tensor([0.0, 0.0, 0.0, 0.0, 3.0]).view(5, 1)
    theta = torch.tensor(0.0, requires_grad=True)
    sse = (theta - targets) ** 2
    w_off = softmax_weights(sse).detach()
    official = (w_off * sse).sum()
    g_off = torch.autograd.grad(official, theta, retain_graph=True)[0]

    # 式 (6) の代理．σ は不明なので，この比較は 2σ^2 = 1 の場合に限る．
    log_p = -sse
    bound = torch.logsumexp(log_p, dim=0) - np.log(5.0)
    g_bound = torch.autograd.grad(bound.sum(), theta)[0]

    # エンコーダ．悪い標本だけ z=1．alpha は logit．
    z = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0]).view(5, 1)
    fixed_sse = torch.tensor([5.0, 0.2, 0.2, 0.2, 0.2]).view(5, 1)

    def encoder_surrogate(alpha: torch.Tensor, signal: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(alpha)
        log_q = z * torch.log(p) + (1.0 - z) * torch.log(1.0 - p)
        local_l, _, _ = build_vimco_loss(signal)
        return (local_l.detach() * log_q).sum()

    alpha = torch.tensor(0.0, requires_grad=True)
    s_off = encoder_surrogate(alpha, fixed_sse)
    g_enc_off = torch.autograd.grad(s_off, alpha, retain_graph=True)[0]
    s_paper = encoder_surrogate(alpha, -fixed_sse)
    g_enc_paper = torch.autograd.grad(s_paper, alpha)[0]
    fd_off = finite_difference(lambda a: encoder_surrogate(a.detach(), fixed_sse), alpha.detach())

    # 最小化の更新は -grad，式 (6) の最大化の更新は +grad．
    return {
        "decoder_grad_minimize_official": float(g_off),
        "decoder_step_if_minimize_official": float(-g_off),
        "decoder_grad_of_logmeanexp_minus_sse": float(g_bound),
        "decoder_step_if_maximize_that_bound": float(g_bound),
        "encoder_grad_minimize_official": float(g_enc_off),
        "encoder_step_if_minimize_official": float(-g_enc_off),
        "encoder_grad_vimco_of_minus_sse": float(g_enc_paper),
        "encoder_step_if_maximize_minus_sse_bound": float(g_enc_paper),
        "encoder_finite_difference_error": float(abs(g_enc_off - fd_off)),
        "objectives_are_negatives": False,
        "official_objective_at_theta0": float(official.detach()),
        "minus_logmeanexp_minus_sse_at_theta0": float((-bound.detach()).sum()),
    }


def check_batch_norm() -> dict:
    """PyTorch の BatchNorm がバッチ統計を使い，移動平均を更新するかを確認する．

    Returns:
        dict: 学習前後の移動平均と，公式既定に相当するアフィン変換との差．
    """
    torch.manual_seed(0)
    layer = nn.BatchNorm2d(1)
    x1 = torch.zeros(2, 1, 1, 1)
    x2 = torch.ones(2, 1, 1, 1) * 4.0
    layer.train()
    y1 = layer(x1)
    y2 = layer(x2)
    running_after = float(layer.running_mean.view(-1)[0])
    # 学習モードの出力はバッチごとに平均 0 付近へ寄る．
    train_means = [float(y1.mean()), float(y2.mean())]
    layer.eval()
    y_eval = layer(x2)
    eps = 1e-3
    # 公式は training=False かつ移動平均を更新しない．初期値 mean=0, var=1, eps=1e-3．
    gamma = torch.ones(1)
    beta = torch.zeros(1)
    official_like = gamma * x2 / np.sqrt(1.0 + eps) + beta
    return {
        "pytorch_momentum": float(layer.momentum),
        "pytorch_eps": float(layer.eps),
        "running_mean_after_two_train_batches": running_after,
        "running_mean_changed": abs(running_after) > 0.0,
        "train_batch_output_means": train_means,
        "eval_output_mean": float(y_eval.mean()),
        "official_frozen_affine_output_mean": float(official_like.mean()),
        "train_outputs_depend_on_batch": abs(train_means[0] - train_means[1]) < 1e-5,
    }


def check_l2_penalty() -> dict:
    """公式の kernel 正則化と現行の全パラメータ二乗和を同じ重みで比較する．

    Returns:
        dict: 二つのペナルティ値．
    """
    weight = torch.arange(4, dtype=torch.float32)
    conv_bias = torch.tensor([0.5, -0.5])
    bn_gamma = torch.tensor([1.2])
    bn_beta = torch.tensor([-0.3])
    sum_sq_kernel = float((weight ** 2).sum())
    # tf.nn.l2_loss = sum(t**2)/2．scale は論文の 0.001．
    official_scale_0001 = 0.001 * 0.5 * sum_sq_kernel
    flag_default = 0.0001 * 0.5 * sum_sq_kernel
    current = 0.001 * (
        sum_sq_kernel + float((conv_bias ** 2).sum()) + float(bn_gamma ** 2 + bn_beta ** 2)
    )
    return {
        "kernel_sum_of_squares": sum_sq_kernel,
        "official_form_scale_0.001": official_scale_0001,
        "official_flag_default_scale_0.0001": flag_default,
        "current_all_encoder_tensors_coeff_0.001": current,
    }


def main() -> None:
    """検証結果を JSON で保存する．"""
    result = {
        "vimco_formula": check_vimco_matches_formula(),
        "gradient_directions": check_gradient_directions(),
        "batch_norm": check_batch_norm(),
        "l2": check_l2_penalty(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "objective_checks.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print("saved", path)


if __name__ == "__main__":
    main()
