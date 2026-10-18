# report_017: Experiment C（エンコーダカーネルの L2）

## 結論

正則化をエンコーダの畳み込みと全結合の weight だけに限り，係数 0.001 の \( \tfrac{1}{2}\lVert W\rVert_2^2 \) にした学習は，Baseline よりテスト再構成誤差が小さい．CIFAR-10 テスト 10000 枚の平均二乗和は 37.727 で，Baseline の 39.014 より 1.287 小さい．Experiment B の 35.823 よりは 1.905 大きい．最良 epoch は検証誤差で選んだ 123 である．

近づいた仕様は，公式実装の `l2_regularizer` と同じくカーネルだけの \( \mathrm{scale}\times\tfrac{1}{2}\sum W^2 \) である．係数は論文 Appendix A.5 の 0.001 であり，`main.py` の既定値 0.0001 は使っていない．Batch Normalization は Baseline と同じ `BatchNorm2d` のままである．

画像は依然として大きくぼけている．WebP 品質 1 の画像別歪みを上回る割合は，同じ 10000 枚で Baseline が 10000/10000，Experiment B が 9999/10000，Experiment C が 9998/10000 である．品質 1 の平均歪みは 14.044 で，37.727 との差の大部分は残る．

## 変更したコード

既定の L2 は，エンコーダの全パラメータの二乗和に 0.001 を掛ける処理のままである．`l2_mode='kernel_half'` のときだけ次式を使う．

$$
L_{\mathrm{reg}} = 0.001 \times \frac{1}{2} \sum_{W \in \mathcal{W}_{\mathrm{enc}}} \lVert W\rVert_2^2
$$

\( \mathcal{W}_{\mathrm{enc}} \) は `conv1.weight`，`conv2.weight`，`conv3.weight`，`fc.weight` である．bias，Batch Normalization の \( \gamma \) と \( \beta \)，Decoder のパラメータは和に入らない．この項は Encoder 側の損失にだけ加算する．`train.py` は `hyperparams['l2_mode']` をモデルへ渡す．既定値は `all` である．

学習手順は `programs/ex001_rgb_webp_necst/run_experiment_c.py` である．初期値は Experiment B の重みではなく，seed 0 の新規初期化である．VIMCO の K = 5，学習率 0.001，batch size 100，epoch 500，\( \varepsilon = 0.0 \)，\( m = 500 \)，`bn_mode='batch'` は Baseline と同じである．

## 実験条件

| 項目 | 値 |
| :--- | :--- |
| データ | CIFAR-10，学習 45000，検証 5000，テスト 10000 |
| \( m \) | 500 |
| \( \varepsilon \) | 0.0 |
| seed | 0 |
| epoch | 500 |
| batch size | 100 |
| 最適化 | Encoder と Decoder で別の Adam，学習率 0.001 |
| VIMCO | K = 5，正の二乗和を最小化 |
| L2 | 上式．係数 0.001 |
| 正規化 | `BatchNorm2d`．Experiment B の凍結正規化は使わない |
| チェックポイント | 検証二乗和が最小の epoch．テストでは選ばない |
| 保存先 | `outputs/ex001_rgb_webp_necst/compare_eps0_seed0/l2_kernel_half/` |

## 単体テスト

`tests/test_l2_kernel.py` の 4 件は学習前に成功した．確認した内容は次のとおりである．

- 正則化対象は `conv1.weight`，`conv2.weight`，`conv3.weight`，`fc.weight` だけであった．
- 対象外は各畳み込みの bias，`bn1` から `bn3` の weight と bias，Decoder の全パラメータであった．
- 人工テンソルでは，`conv1.weight` だけを 1 で埋め，bias，Batch Normalization，Decoder を大きな値にしても，ペナルティは \( 0.001\times\tfrac{1}{2}\times \) `conv1.weight` の要素数と一致した．
- 同じ seed の初期重みは `l2_mode='all'` の Baseline と一致し，`bn1` は `BatchNorm2d` であった．
- 正則化項は `phi_loss` にだけ加算され，`theta_loss` は変わらなかった．

## 3 条件の比較

テスト評価は，重みを読んだ後に `set_seed(0)` し，10000 枚を 1 標本で再構成した．同じ手続きで Baseline と Experiment B を測り直した値は，既報の 39.0142232758522 と 35.822516380405425 に一致した．学習ループ内のテスト平均は 37.728 で，seed を合わせた 37.727 とほぼ同じである．比較に使うのは後者である．

| モデル | 検証の最良 epoch | その検証 L2 | テスト平均 L2 |
| :--- | ---: | ---: | ---: |
| Baseline | 495 | 39.129 | 39.014 |
| Experiment B | 497 | 36.026 | 35.823 |
| Experiment C | 123 | 37.858 | 37.727 |

Baseline との差は \( 37.727 - 39.014 = -1.287 \) で，相対では約 3.3% の低下である．Experiment B との差は \( 37.727 - 35.823 = +1.905 \) である．代表 5 枚の表示標本では，test[1543]，test[2666]，test[4132] は C が Baseline より小さく，test[9254] と test[9957] は C が大きい．test[9254] は B の 30.18 に対して C は 37.45 である．平均の改善は全画像で一様ではない．

図は `l2_kernel_half/learning_curves.png` と `l2_kernel_half/learning_curves.pdf`，再構成は `l2_kernel_half/recon_comparison.png` である．原画像，Baseline，Experiment B，Experiment C はいずれも輪郭が強くぼけている．C が形をはっきり復元した，とは言えない．

## 収束

学習開始時の検証 L2 は約 200 で，epoch 123 までに 37.858 まで下がる．その後，検証 L2 は大きく上下し，100 を超える epoch もある．最終 epoch の訓練 L2 は 40.886，検証 L2 は 41.765，訓練目的は 41.513 である．epoch 450 から 500 の検証 L2 の変化は \( -0.759 \) であるが，この区間の値は最良点より高い．採用した重みは epoch 123 であり，最終 epoch の重みではない．

## WebP 品質 1

比較はテスト 10000 枚を同じ順で使い，画像ごとに NECST の二乗和と WebP 品質 1 の二乗和を比べた．WebP は品質 1 だけを新たに符号化し，既存の `webp_bits.json` は上書きしていない．品質 1 の平均二乗和は 14.044 である．report_013 の 13.560 は先頭 1000 枚の値であり，今回の 10000 枚とは母集団が異なる．

| モデル | 品質 1 を上回る枚数 | 割合 | 平均 L2 |
| :--- | ---: | ---: | ---: |
| Baseline | 10000 / 10000 | 1.0000 | 39.014 |
| Experiment B | 9999 / 10000 | 0.9999 | 35.823 |
| Experiment C | 9998 / 10000 | 0.9998 | 37.727 |

B で品質 1 以下になった画像は 1 枚，C では 2 枚である．どちらの実験も，ほぼ全画像で NECST の歪みは WebP 品質 1 より大きい．

## 未解決

- 他の \( \varepsilon \) と seed で同じ差が出るかは未測定である．
- Experiment B の凍結正規化と Experiment C の L2 を同時に変えた学習は行っていない．二つの差の加算は未測定である．
- 公式 `main.py` の既定係数 0.0001 で学習した場合の差は未測定である．今回の係数は 0.001 である．
- 品質 1 を下回った少数の画像の添字は保存していない．割合だけを記録した．
- Figure 2 の追加ビットが WebP の最小レートに張り付く状態は，この 1.287 の低下では解消していない．
