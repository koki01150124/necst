# order_016

## ユーザー指示

`report_015.md` に基づき Experiment B を実施する．CIFAR-10，m = 500，ε = 0.0，seed = 0，500 epoch，batch size 100，学習率 0.001．VIMCO と L2 正則化とその他の条件は現行のまま．Batch Normalization のみを TensorFlow 1.15 の `tf.layers.batch_normalization(training=False)` と同等にする．学習時もミニバッチ統計を使わず，移動平均 0，移動分散 1，epsilon 1e-3，gamma と beta は学習する．学習と推論で同じ正規化．Encoder と Decoder の両方．`model.train()` で挙動が変わらないようにする．

学習前に，BN 以外が Baseline と同じこと，順伝播の数値一致，gamma と beta の勾配，移動統計が更新されないこと，train/eval で結果が変わらないことを単体テストで確認する．その後 500 epoch 学習し，検証損失で最良 epoch を選び，テスト 10000 枚の二乗 L2 を Baseline 39.014 と比較する．保存先は `outputs/ex001_rgb_webp_necst/compare_eps0_seed0/bn_frozen/`．既存モデルは上書きしない．結果は `report_016.md` にまとめ，Experiment C を次に行うか判断する．

## 解釈

- 既定の `bn_mode` は現行の `BatchNorm2d` のままにし，Experiment B の学習だけ `frozen` を使う．
- チェックポイント選択は検証データの再構成誤差の最小とする．
- テスト評価の乱数は重み読み込み後に seed 0 を再設定する．
