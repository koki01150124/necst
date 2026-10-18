# report_016: Experiment B（凍結 Batch Normalization）

## 結論

公式実装と同じく，平均 0・分散 1・epsilon \( 10^{-3} \) で正規化し，移動平均を更新しない学習は，Baseline より再構成誤差が小さい．CIFAR-10 テスト 10000 枚の平均二乗和は 35.823 で，Baseline の 39.014 より 3.192 小さい．最良 epoch は検証誤差で選んだ 497 である．画像は依然として大きくぼけており，report_013 の WebP 品質 1 の平均歪み 13.56 には届いていない．

次は Experiment C を，B とは独立に実施するのがよい．L2 正則化の差は別の確認済みの不一致であり，今回の 3.192 の低下だけでは Figure 2 の評価範囲の問題は残る．

## 変更したコード

既定の学習は `BatchNorm2d` のままである．`bn_mode='frozen'` のときだけ `FrozenBatchNorm2d` を使う．

`programs/ex001_rgb_webp_necst/model.py` の `FrozenBatchNorm2d` は次式だけを計算する．

$$
y = \gamma \frac{x}{\sqrt{1 + 10^{-3}}} + \beta
$$

移動平均は 0，移動分散は 1 のバッファで，forward は書き換えない．`train()` と `eval()` で分岐しない．CIFAR-10 の Encoder 3 層と Decoder 4 層に適用する．`train.py` は `hyperparams['bn_mode']` をモデルへ渡す．既定値は `batch` である．

学習手順は `programs/ex001_rgb_webp_necst/run_experiment_b.py` である．VIMCO，L2 正則化，学習率 0.001，batch size 100，epoch 500，ε = 0.0，seed 0，m = 500 は Baseline と同じである．

## 実験条件

| 項目 | 値 |
| :--- | :--- |
| データ | CIFAR-10，学習 45000，検証 5000，テスト 10000 |
| m | 500 |
| ε | 0.0 |
| seed | 0 |
| epoch | 500 |
| batch size | 100 |
| 最適化 | Encoder と Decoder で別の Adam，学習率 0.001 |
| VIMCO | K = 5，正の二乗和を最小化 |
| L2 | エンコーダ全パラメータの二乗和に 0.001 |
| 正規化 | 凍結．epsilon \( 10^{-3} \)．\( \gamma,\beta \) のみ学習 |
| チェックポイント | 検証二乗和が最小の epoch．テストでは選ばない |
| 保存先 | `outputs/ex001_rgb_webp_necst/compare_eps0_seed0/bn_frozen/` |

## 単体テスト

`tests/test_frozen_bn.py` の 5 件と，既存の `tests/test_necst_rgb.py` の 5 件は成功した．確認した内容は次のとおりである．

- 順伝播は \( \gamma x / \sqrt{1+10^{-3}} + \beta \) と最大差 \( 10^{-6} \) 未満で一致した．
- \( \gamma \) と \( \beta \) に非零の勾配が届き，SGD の更新後も移動平均は 0，移動分散は 1 のままであった．
- `train()` と `eval()` の出力は一致した．
- 同じ seed で初期化したとき，畳み込みと全結合の重みは Baseline と一致し，正規化層のクラスだけが異なった．
- Encoder と Decoder の forward は学習モードと評価モードで一致し，移動統計は初期値のままであった．

## Baseline との比較

テスト評価は，重みを読んだ後に `set_seed(0)` し，10000 枚を 1 標本で再構成した．Baseline の 39.014 は report_014 の同じ手続きの値である．

| モデル | 検証の最良 epoch | その検証 L2 | テスト平均 L2 |
| :--- | ---: | ---: | ---: |
| Baseline | 495 | 39.129 | 39.014 |
| Experiment B | 497 | 36.026 | 35.823 |

差は \( 35.823 - 39.014 = -3.192 \) である．相対では約 8.2% の低下である．代表 5 枚の表示標本では，test[1543]，test[2666]，test[4132] は B が小さく，test[9254] と test[9957] は B が大きい．平均の改善は全画像で一様ではない．

図は `bn_frozen/learning_curves.png` と `bn_frozen/recon_comparison.png` である．原画像，Baseline，Experiment B はいずれも輪郭が強くぼけている．B が形をはっきり復元した，とは言えない．

## 収束

学習開始時の検証 L2 は約 200 で，100 epoch 付近までに 40 前後まで下がる．その後の低下は遅い．epoch 450 から 500 の検証 L2 の変化は \( -0.238 \) である．最良は epoch 497 で，最終 epoch の検証 L2 36.327 との差は 0.301 である．末期に発散してはいない．低下は続いているが，残りは小さい．500 epoch の範囲では，検証誤差最小の重みが学習の終端付近にある．

## Batch Normalization の影響

確認できた影響は，この 1 条件でテスト二乗和が 3.192 下がったことである．公式グラフに合わせた凍結正規化は，現行のバッチ統計より悪い，という結果にはならなかった．原因の切り分けとして，正規化の違いが再構成誤差を変えることは事実である．WebP 品質 1 の平均歪み 13.56 との差の大部分は残る．画像ごとに品質 1 を上回るかは，この実験では測っていない．

## Experiment C

実施する．B で変えたのは正規化だけなので，L2 の対象と \( \tfrac{1}{2} \) の効果はまだ分かっていない．C は B の重みを初期値にせず，Baseline と同じ初期化から，正則化だけを変えて別に学習する．B と C を同時に変えたモデルは作らない．C が 3 程度しか動かなくても，その値をそのまま次の判断に使う．

## 未解決

- 他の ε と seed で同じ差が出るかは未測定である．
- 凍結正規化が公式の学習結果そのものか，論文の batch normalization の文言どおりかは，report_015 のとおりコードと文言が分かれたままである．
- Experiment B の歪みが WebP の品質 1〜100 の範囲に入る画像の割合は未測定である．
