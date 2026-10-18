# report_008: CIFAR-10 テスト歪みの可視化

## 概要

ex001 のうち完了済みの CIFAR-10（$ m = 500 $，500 epoch，seed $ \{0,1,2\} $，$ \varepsilon \in \{0.0,0.1,0.2,0.3,0.4\} $）について，テスト再構成歪みを seed 間の平均と標準偏差で可視化した．Figure 2 の縦軸である WebP 追加ビットは未計算である．

## 実施内容

`visualize_result.ipynb` に，比較対象の `DATASETS`，`NOISES`，`SEEDS`，`METRIC` を変数で指定するセルを追加した．`outputs/ex001_rgb_webp_necst/` の `test_metrics.json` を走査し，平均と標準偏差（エラーバーと塗りつぶし）を描画して同ディレクトリへ保存した．ノートブックは実行済みである．

## 結果

CIFAR-10 のテスト画素和二乗誤差（mean ± std，$ n = 3 $）は次のとおりである．

| $ \varepsilon $ | mean L2 | std |
| ---: | ---: | ---: |
| 0.0 | 38.44 | 0.41 |
| 0.1 | 46.61 | 0.33 |
| 0.2 | 56.79 | 0.05 |
| 0.3 | 74.70 | 0.23 |
| 0.4 | 112.91 | 0.11 |

ノイズの増加に対して歪みは単調に増大する．seed 間のばらつきは $ \varepsilon = 0.0 $ で最大でも標準偏差 0.41 であり，再現は安定している．

保存先は `outputs/ex001_rgb_webp_necst/notebook_cifar10_mean_l2_sum_mean_std.png` および `notebook_test_summary.csv` である．`webp_bits.json` は 0 件のため，論文曲線と再現の追加ビットの重ね描きはまだできない．

## 未解決と次の候補

WebP + 理想チャネル符号の追加ビットを CIFAR-10 の 15 ランについて計算し，論文 Figure 2 と同一軸に mean±std で重ねる．SVHN と CelebA は未学習である．
