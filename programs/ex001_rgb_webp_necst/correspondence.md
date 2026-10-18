# 論文・公式実装との対応表（ex001 / Figure 2）

| 項目 | 論文 / Appendix | 公式実装（ermongroup/necst） | 本再実装 |
| :--- | :--- | :--- | :--- |
| 対象図 | Figure 2（CIFAR-10 / CelebA / SVHN のビット効率） | README例・CNN分岐 | `programs/ex001_rgb_webp_necst/` |
| チャネル | BSC | `--channel_model=bsc` | `noise`（学習=テスト） |
| 学習ノイズ ε | Figure 2 は概ね 0–0.4 | flags | `FIGURE2_NOISE_LEVELS=[0.0..0.4]`（ε=0.5 除外） |
| 潜在周辺化 | $p=\sigma(f)-2\sigma(f)\varepsilon+\varepsilon$ | `create_collapsed_computation_graph` | `NECST.noisy_bit_probs` |
| 学習目的 | 5-sample VIMCO | `vimco_loss` / `build_vimco_loss` | `build_vimco_loss` + 双 Adam |
| RGB歪み | Gaussian decoder（再構成誤差） | `tf.squared_difference` の空間和 | `((recon-x)**2).sum(dim=CHW)` |
| CIFAR-10 アーキ | A.5: Conv64/32/16 + MaxPool，m=500 | `cifar10_convolutional_*` | `CifarEncoder/Decoder` |
| SVHN アーキ | A.4: Conv128/256/512，m=500 | `convolutional_32_*` | `SvhnEncoder/Decoder` |
| CelebA アーキ | A.6: 5×Conv ELU，m=1000，64×64 | `complex_encoder/decoder` | `CelebAEncoder/Decoder` |
| エポック / batch / reg | 500 / 100 / 0.001 | flags 既定を上書き | `DATASET_DEFAULTS` |
| 学習率 | CIFAR/SVHN 1e-3，CelebA 1e-4 | flags | 同上 |
| WebP比較 | §5.2 / App.B.1: $f(d)/C$，$C=1-H_b(\varepsilon)$ | （評価スクリプト非同梱） | `webp_baseline.py` |
| ヘッダ除去 | ヘッダを無視してペイロード比較 | — | WebP サイズから 20B を控除 |
| 独自改良 | 禁止 | — | 行わない（STE/REINFORCE不使用） |

## 出力ディレクトリ

`outputs/ex001_rgb_webp_necst/{cifar10,svhn,celeba}/noise{ε}_bits{m}_lr{lr}_bs100/{seed}/`

## Figure 2 可視化（論文曲線 + 再現 mean±std）

| 系列 | 内容 | 実装 |
| :--- | :--- | :--- |
| Paper (Fig. 2) | 論文 PDF から数値化した追加ビット曲線 | `paper_figure2.py` |
| Reproduction | seed 間の `additional_bits_vs_m` の mean±std（エラーバー＋塗りつぶし） | `visualize_results.plot_figure2_overlay` |
| 出力 | `figure2_overlay_{dataset}.png`，`figure2_overlay_all.png` | `outputs/ex001_rgb_webp_necst/` |

既定 seed は `{0,1,2}`（`train.py --seeds`）．WebP 評価は完了済み seed をすべて走査する．
