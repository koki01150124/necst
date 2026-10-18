# report_015: VIMCO・Batch Normalization・L2 正則化の検証

## 結論

現行の VIMCO は公式実装と同じ式を最小化している．原論文の式 (6) とは一致しない．最小化と最大化を考慮しても，二つの目的関数は符号を反転した関係にはならない．式 (6) を実装するにはガウス復号の分散が必要だが，論文に数値がない．そのため VIMCO だけを「論文どおり」に直す実験は，今回は提案しない．

Batch Normalization は，公式コードが `training` を渡していない．TensorFlow 1.15 の `tf.layers.batch_normalization` の既定は `training=False` で，移動平均の初期値 0 と移動分散の初期値 1 を使い，更新もしない．現行の PyTorch は学習時にバッチ統計を使い，移動平均を更新する．この差は確認できたので，最初の比較実験にする．

L2 正則化も公式の式と異なる．カーネルだけに $ \mathrm{scale}\times \tfrac{1}{2}\lVert W\rVert^2 $ を掛ける形へ変える実験を，Batch Normalization とは別に行う．500 epoch の再学習はまだ実行していない．

## VIMCO

論文 5.1 節の式 (6) は次である．

$$
\mathcal{L}_K(\phi,\theta;x,\epsilon)
= \mathbb{E}_{y_{1:K}}
\left[
\log \frac{1}{K}\sum_{i=1}^{K} p_{\mathrm{dec}}(x\mid y_i;\theta)
\right]
$$

3.1 節は実数画像の復号を，固定で等方的な共分散 $ \sigma^2 I $ のガウス分布とする．対数尤度は二乗和に対して次の形になる．

$$
\log p_{\mathrm{dec}}(x\mid y)
= -\frac{1}{2\sigma^2}\sum (x-\hat x)^2 + c(\sigma)
$$

$ \sigma^2 $ と $ c(\sigma) $ は論文に数値が無い．$ 2\sigma^2=1 $ と置くと比較用の数値は作れるが，それは論文の指定ではない．

公式 `necst.py` の `vimco_loss` は，CIFAR-10 では `tf.squared_difference` の和を `build_vimco_loss` に渡す．渡る値は正の二乗和である．`build_vimco_loss` はそれを $ \ell $ として次を計算する．

$$
\hat L = \mathrm{logsumexp}(\ell) - \log K,
\quad
w = \mathrm{softmax}(\ell),
\quad
\ell^{(-i)} = \mathrm{logsumexp}(\ell_{\setminus i}) - \log K
$$

$ \ell_{\setminus i} $ は $ i $ 番目を残りの算術平均で置き換えたベクトルである．エンコーダ項は $ (\hat L - \hat L^{(-i)}) \log q $，デコーダ項は $ w \odot \ell $ である．最適化は `AdamOptimizer.minimize` で，両方を最小化する．論文の式 (6) は最大化である．

正の二乗和の logsumexp を最小化した値は，$ -\mathrm{logsumexp}(-\mathrm{二乗和}) $ と一致しない．人工データ $ \theta=0 $，目標 $ [0,0,0,0,3] $ では，公式側の目的は 8.996，後者は 0.223 であった．

現行 `train.py` の `build_vimco_loss` と `loss_func` は，この公式と同じく正の二乗和を入れ，同じ leave-one-out と $ \mathrm{softmax} $ を作り，Adam で最小化する．K = 5 は `sample((K,))` で，公式の `q.sample(self.vimco_samples)` と同じ個数である．数値確認では，重みの総和の誤差は $ 2.4\times 10^{-7} $，leave-one-out の最大差は 0 であった．

勾配の数値確認は `programs/ex001_rgb_webp_necst/diagnose_objective.py` で，結果は `outputs/ex001_rgb_webp_necst/diagnostics/specification/objective_checks.json` にある．チェックポイントは使っていない．

デコーダのスカラー $ \theta $ を，5 標本の目標 $ [0,0,0,0,3] $ に対して $ \theta=0 $ で微分した．公式の重みは最悪標本に 0.9995，残り 4 標本にそれぞれ $ 1.23\times 10^{-4} $ である．最小化の更新幅は $ +5.997 $ で，$ \theta $ は外れ値 3 の方向へ動く．中心差分との差は 0.040 で，差分幅 $ 10^{-4} $ に対する softmax の曲率による．$ \log p = -\mathrm{二乗和} $ と仮置きした式 (6) の重みは，良い 4 標本に 0.250，最悪標本に $ 3.09\times 10^{-5} $ である．その境界を最大化する更新幅は $ +1.85\times 10^{-4} $ で，方向は同じだが大きさは約 3 万倍小さい．この仮置きは $ 2\sigma^2=1 $ であり，論文の値ではない．

エンコーダは，二乗和 5 の標本だけビット 1，他の 4 標本は二乗和 0.2 でビット 0 とした．logit の初期値は 0 である．公式の代理目的を最小化する更新は logit を 1.648 下げる．悪い標本の確率が減る．同じ仮置きの式 (6) を最大化する更新も logit を 0.494 下げる．方向は同じで，大きさは異なる．エンコーダ勾配の中心差分との差は 0.004 であった．

したがって，公式と現行実装の勾配は，その代理目的の微分として正しい．式 (6) の勾配とは，分散を決めない限り一致させられない．最悪標本へ重みが集中するデコーダ更新は，平均二乗和を下げる方向とは限らない．これは確認できた計算であり，既存 15 モデルの誤差 38.45 の原因だと断定はできない．

再現対象は公式実装の目的関数とする．論文の図がこの公開コードから作られたかは，論文と README からは確認できない．式 (6) に合わせるには $ \sigma^2 $ が必要で，根拠なく選べない．

## Batch Normalization

TensorFlow 1.15 の `tf.layers.batch_normalization` の既定は，`momentum=0.99`，`epsilon=1e-3`，`training=False`，移動平均の初期値 0，移動分散の初期値 1 である．`training=False` のときは現在のバッチ統計を使わず，移動平均も更新しない．更新演算は `tf.GraphKeys.UPDATE_OPS` に入り，学習演算と別に実行する必要がある．

公式 `cifar10_convolutional_encoder` と `cifar10_convolutional_decoder` の `tf.layers.batch_normalization(...)` は入力テンソルだけで，`training` を渡していない．`self.training = True` は Python 属性の代入であり，層には接続されていない．`UPDATE_OPS` を実行する処理も無い．したがって公式グラフの正規化は，学習中も次式である．

$$
y = \gamma \frac{x - 0}{\sqrt{1 + 10^{-3}}} + \beta
$$

$ \gamma $ と $ \beta $ は学習される．移動平均は初期値のままである．論文 Appendix A.5 は畳み込みの後に batch normalization と書くが，学習時にバッチ統計を使うとは書いていない．

現行の `BatchNorm2d` は PyTorch の既定で，`momentum=0.1`，`eps=1e-5` である．`iteration` は学習時に `model.train()`，評価時に `model.eval()` を呼ぶ．数値確認では，入力平均 0 のバッチも入力平均 4 のバッチも，学習時の出力平均は 0 であった．2 バッチ後の移動平均は 0.400 であり，更新されている．評価時の出力平均は 4.000，公式と同じ凍結アフィンの出力平均は 3.998 であった．学習時の順伝播が違う．

`momentum=0.99` だけを PyTorch に写しても，学習時にバッチ統計を使う点は残る．公式の実行とも，単なる既定値の翻訳とも一致しない．この変更は実験に入れない．

## L2 正則化

論文 Appendix A.5 は，エンコーダ重みの L2 正則化の係数を 0.001 とする．対象テンソルと $ \tfrac{1}{2} $ の有無は書いていない．

公式 `main.py` の `reg_param` の既定は 0.0001 である．CIFAR-10 の実行時に 0.001 を渡したかは確認できない．`tf.contrib.layers.l2_regularizer(scale)` は `scale * tf.nn.l2_loss` で，`tf.nn.l2_loss` は $ \tfrac{1}{2}\sum t^2 $ である．`kernel_regularizer` は CIFAR-10 エンコーダの畳み込みカーネルと最後の全結合カーネルに付く．畳み込みのバイアスと Batch Normalization の $ \gamma,\beta $ には付かない．この項は `phi_loss` にだけ加わる．

現行 `encoder_l2_penalty` は，エンコーダの全パラメータの二乗和に `reg_param=0.001` を掛け，バイアスと Batch Normalization を含む．$ \tfrac{1}{2} $ は無い．デコーダには掛けない点は公式と同じである．

同じ人工テンソルで式の違いを計算すると，カーネルの二乗和 14 に対し，公式の形で scale = 0.001 のペナルティは 0.007，フラグ既定 scale = 0.0001 では 0.0007，現行の式にバイアスと Batch Normalization を足すと 0.0160 であった．これは実ネットワークの比ではない．

公式に忠実な正則化は，カーネルだけに $ \mathrm{scale}\times \tfrac{1}{2}\lVert W\rVert^2 $ を掛けることである．scale を論文の 0.001 にするかフラグ既定の 0.0001 にするかは，CIFAR-10 の実行引数が残っていないため一方に決められない．論文の記述に忠実な範囲で決められるのは係数 0.001 までで，対象と $ \tfrac{1}{2} $ は論文からは不明である．

## その他の差異

重み初期化は，TensorFlow 1.15 の `add_weight` が `initializer=None` のとき Glorot 一様である．PyTorch の `Conv2d` と `Linear` は Kaiming 一様である．論文に初期化の記載は無い．再構成誤差への影響は未測定である．

データ分割は，公式 `generate_cifar10_tfrecords.py` が data_batch 1〜4 を学習，data_batch 5 を検証，test_batch をテストとする．現行は学習 50000 枚を seed ごとに 45000 と 5000 に分ける．テスト 10000 枚は公式のテスト集合である．論文は分割数を書いていない．影響は仮説である．

検証損失は，公式が各 epoch の検証を 1 バッチだけ計算し，その最小のチェックポイントを戻す．現行は検証集合全体の平均二乗和が最小の `best_model.pth` をテストに使う．選択の意図はどちらも検証誤差の最小である．1 バッチか全件かは不一致で，選ばれる epoch が変わり得る．既存ログでは ε = 0，seed 2 の最良 epoch が 118 であり，手続きの違いが選択に影響し得る例である．どちらが論文の図に近いかは未測定である．

## 優先順位

1. Batch Normalization の学習時の統計．順伝播そのものが公式グラフと違う．分散の未知数に依存しない．
2. L2 正則化の対象と $ \tfrac{1}{2} $．式の差は確認できた．係数 0.001 は論文にあり，フラグ既定 0.0001 は別条件なので同時に変えない．
3. VIMCO．公式とは一致し，式 (6) とは一致しない．修正先が一意でないため，今回の再学習候補から外す．
4. 初期化，分割，検証の 1 バッチ．差はあるが，再構成誤差への影響は仮説である．最初の切り分けには入れない．

WebP 品質 1 より誤差が大きいことは，この順位の根拠に使っていない．

## 比較実験

既存の ε = 0.0，seed = 0，m = 500 の `best_model.pth` をベースラインとする．再学習しない．テスト 10000 枚の平均二乗和は 39.014 である．

Experiment A は行わない．VIMCO を式 (6) に合わせるには $ \sigma^2 $ が必要で，論文に無い．

Experiment B は Batch Normalization だけを変える．学習時も評価時も，公式と同じく平均 0，分散 1，`epsilon=1e-3` で正規化し，$ \gamma $ と $ \beta $ だけを学習する．移動平均は更新しない．momentum は変えない．他の損失，初期化，分割，epoch，学習率，正則化は現行のままにする．期待する効果の符号は未知である．バッチ統計を外すと最適化が不安定になる可能性と，公式グラフに近づくことの両方がある．計算は現行の CIFAR-10 1 条件の 500 epoch と同じである．評価は，学習損失と検証損失の曲線，最良 epoch，テスト 10000 枚の平均二乗和，ベースラインと同じ 5 枚の再構成比較である．評価乱数は重み読み込み後に seed 0 を再設定する．

Experiment C は L2 だけを変える．畳み込みカーネルと最後の全結合カーネルに限り，ペナルティを $ 0.001 \times \tfrac{1}{2}\lVert W\rVert^2 $ とする．バイアスと Batch Normalization は含めない．scale は論文の 0.001 とし，フラグ既定の 0.0001 にはしない．Batch Normalization の動作は現行のままである．期待される効果は，エンコーダの重みの縮小が弱くなることである．再構成誤差が下がるかは未測定である．計算と評価は Experiment B と同じにする．

出力先は既存の 15 条件とは別にする．`outputs/ex001_rgb_webp_necst/compare_eps0_seed0/bn_frozen/` と `l2_kernel_half/` を使う．既存の `best_model.pth` と `test_metrics.json` は上書きしない．二つの実験は同時に設定を変えない．B の結果を見てから C を始める必要はなく，別ディレクトリで独立に比較できる．

## 推奨

最初に Experiment B を実行する．公式コードと現行コードの順伝播の差が，確認できた中で学習の各ステップに入るからである．次に Experiment C を，B とは独立に実行する．VIMCO の符号，Glorot への変更，data_batch 1〜4 への変更，検証 1 バッチへの変更は，この 2 本が終わるまで入れない．式 (6) 用の分散は置かない．

## 未解決

- 公開コードの VIMCO と Batch Normalization のまま論文 Figure 2 が作られたかは確認できない．
- $ \sigma^2 $ が不明なため，式 (6) の重要度重みは数値化できない．
- CIFAR-10 学習時の `reg_param` が 0.001 か 0.0001 かは確認できない．
- Experiment B と C を実行した後のテスト誤差は，まだ無い．
