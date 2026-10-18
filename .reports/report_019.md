# report_019: Experiment B+C（凍結正規化とカーネル L2）

## 結論

凍結した Batch Normalization と，エンコーダの畳み込みおよび全結合の weight だけに掛ける \( 0.001\times\tfrac{1}{2}\lVert W\rVert_2^2 \) を同時に使った学習のテスト平均二乗和は 38.492 である．同じ評価で Baseline は 39.014，Experiment B は 35.823，Experiment C は 37.727 であった．この 1 つの seed では，B+C は Baseline より 0.522 小さく，B より 2.669 大きい．

検証 L2 が前の epoch から 10 を超えて増えた回数は 0 である．最大の増加は epoch 465 の 1.575 である．同じ定義で Baseline は 44 回，Experiment C は 62 回，Experiment B は 0 回である．B+C の検証曲線は B と同じく終盤まで大きく跳ねない．

近づいた仕様は，公式実装の `batch_normalization(training=False)` に相当する平均 0・分散 1・epsilon \( 10^{-3} \) の正規化と，カーネルだけの \( \mathrm{scale}\times\tfrac{1}{2}\sum W^2 \) を同時に使った学習である．係数は 0.001 である．`main.py` の既定値 0.0001 は使っていない．初期値は Experiment B と C の学習済み重みではなく，seed 0 の新規初期化である．

再構成は依然として大きくぼけている．WebP 品質 1 の歪みを上回る画像は 9999/10000 である．品質 1 の平均二乗和 14.044 との差は残る．この 1 seed の大小を，一般的な優劣としては扱わない．

## 単体テスト

`tests/test_bn_frozen_l2.py` の 6 件は学習前に成功した．確認した内容は次のとおりである．

- `bn_mode='frozen'` と `l2_mode='kernel_half'` が同じモデルに設定され，Encoder と Decoder の正規化は `FrozenBatchNorm2d` であった．
- 学習モードで順伝播しても移動平均は 0，移動分散は 1 のままで，epsilon は \( 10^{-3} \) であった．`train()` と `eval()` の再構成は一致した．
- 正則化対象は `conv1.weight`，`conv2.weight`，`conv3.weight`，`fc.weight` だけであった．人工テンソルでは \( 0.001\times\tfrac{1}{2}\times \) `conv1.weight` の要素数と一致し，bias，正規化の \( \gamma \) と \( \beta \)，Decoder は和に入らなかった．
- 正則化項は `phi_loss` にだけ加算された．
- 同じ seed で作った畳み込みと全結合の初期値は，`bn_mode='batch'` かつ `l2_mode='all'` の Baseline と一致した．
- その初期値は，Experiment B と Experiment C の `best_model.pth` の `encoder.conv1.weight` とは一致しなかった．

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
| 正規化 | 凍結．平均 0，分散 1，epsilon \( 10^{-3} \)．\( \gamma,\beta \) は学習 |
| L2 | エンコーダの畳み込みと全結合の weight に \( 0.001\times\tfrac{1}{2}\lVert W\rVert_2^2 \) |
| チェックポイント | 検証二乗和が最小の epoch．テストでは選ばない |
| 保存先 | `outputs/ex001_rgb_webp_necst/compare_eps0_seed0/bn_frozen_l2_kernel_half/` |

## 4 条件の比較

テスト評価は，各モデルの重みを読んだ後に `set_seed(0)` し，テスト 10000 枚を 1 標本で再構成した．Baseline，B，C の平均は既報の 39.0142232758522，35.822516380405425，37.72707655415535 と一致した．検証の跳ね上がりは，検証 L2 の隣接差が 10 を超えた回数である．

| 条件 | 変更内容 | 最良 epoch | その検証 L2 | テスト平均 L2 | 10 を超える増加 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Baseline | `BatchNorm2d`，全エンコーダパラメータの二乗和 | 495 | 39.129 | 39.014 | 44 |
| Experiment B | 凍結正規化，全エンコーダパラメータの二乗和 | 497 | 36.026 | 35.823 | 0 |
| Experiment C | `BatchNorm2d`，カーネルの \( \tfrac{1}{2}\lVert W\rVert_2^2 \) | 123 | 37.858 | 37.727 | 62 |
| Experiment B+C | 凍結正規化とカーネルの \( \tfrac{1}{2}\lVert W\rVert_2^2 \) | 499 | 38.670 | 38.492 | 0 |

B+C の最終 epoch の訓練 L2 は 38.509，訓練目的は 38.531，検証 L2 は 39.220 である．epoch 450 から 500 の検証 L2 の変化は \( +0.155 \) である．最良は epoch 499 で，最終 epoch との差は 0.549 である．

図は `bn_frozen_l2_kernel_half/comparison_curves.png` と `comparison_curves.pdf` である．左は 4 条件の訓練 VIMCO 目的，右は検証 L2 である．B と B+C の検証曲線は終盤まで滑らかで，B の方が低い．Baseline と C は epoch 150 以降に検証 L2 が大きく上下する．B+C 単独の曲線は `learning_curves.png` と `learning_curves.pdf` である．

代表 5 枚の表示標本では，test[1543]，test[9957]，test[4132] は B+C が 4 条件のうち最も小さい．test[9254] は 34.83 で，B の 30.18 より大きく C の 37.45 より小さい．test[2666] は 36.88 で，B の 34.05 より大きい．平均の差は全画像で一様ではない．再構成は `recon_comparison.png` である．4 条件とも輪郭は強くぼけている．

## WebP 品質 1

比較はテスト 10000 枚を同じ順で行い，画像ごとに NECST の二乗和と WebP 品質 1 の二乗和を比べた．既存の `webp_bits.json` は上書きしていない．品質 1 の平均二乗和は 14.044 である．

| 条件 | 品質 1 を上回る枚数 | 割合 | 平均 L2 | 最小の差 |
| :--- | ---: | ---: | ---: | ---: |
| Baseline | 10000 / 10000 | 1.0000 | 39.014 | 0.201 |
| Experiment B | 9999 / 10000 | 0.9999 | 35.823 | \( -0.371 \) |
| Experiment C | 9998 / 10000 | 0.9998 | 37.727 | \( -0.447 \) |
| Experiment B+C | 9999 / 10000 | 0.9999 | 38.492 | \( -0.213 \) |

差は NECST の二乗和から品質 1 の二乗和を引いた値である．B+C で品質 1 以下になった画像は 1 枚である．

## 未解決

- seed 0，\( \varepsilon = 0.0 \) の 1 条件だけである．他の seed と \( \varepsilon \) で同じ差が出るかは未測定である．
- この 1 条件では，凍結正規化だけの Experiment B のテスト誤差が 4 条件のうち最も小さい．組合せが B を上回るかは，この結果からは言えない．
- 公式 `main.py` の既定係数 0.0001 で同じ組合せを学習した結果は未測定である．
- 検証曲線の跳ね上がりは，凍結正規化を使った B と B+C では 0 回であった．これが他の seed でも続くかは未測定である．
