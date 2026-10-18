# report_020: Binary MNIST Figure 3（左）の Phase 1

## 結論

Static Binarized MNIST 上の NECST と VAE+LDPC は，ε = 0.1，seed = 0，2 epoch の動作確認まで実行した．損失は有限で，エンコーダとデコーダに勾配が届き，テスト 10,000 枚の評価まで完了した．200 epoch，ε 6 点，seed 3 つの本学習は開始していない．

2 epoch 時点のテスト画素平均ハミング率は，NECST が 0.0759，VAE+LDPC が 0.0819 である．論文 Figure 3 の同じ ε は 0.052 と 0.064 である．この差は学習不足の範囲であり，論文の再現とは扱わない．

VAE+LDPC では，レート 1/2，符号長 100 の belief propagation が検査方程式を満たさなかったブロックが 7,340 / 10,000 であった．先頭 1,000 枚では，送信前の 50 ビットに対する復号後のビット誤り率が 0.082 で，チャネルの反転率 0.102 よりは小さい．短い符号長での訂正は弱く，この失敗率を隠したまま全条件の学習へ進む判断はできない．

## 実装

プログラムは `programs/ex003_binary_mnist_figure3/` に置いた．CIFAR-10 の `ex001_rgb_webp_necst` は変更していない．仕様の対応表は `correspondence.md` である．

データは Larochelle の `binarized_mnist_{train,valid,test}.amat` で，枚数は 50,000 / 10,000 / 10,000，画素は 0 または 1 である．SHA-256 は train が `ad693b29f94c14277b095f5238ddefbbdaaae0939789dd2f4f0205278cee3e4d`，valid が `1de3d397c40fe8eeb33dafd4099a1f665ec01e96d9be234aaeeac8a34930e2e2`，test が `e6687bfea3f820c174f33b7865140b2a2dd2930ef786f35d45795fc193b5ab2c` である．先頭 1,000 枚を通常 MNIST の 0.5 閾値と比べた不一致率は 0.01 を超えており，閾値二値化の置き換えではない．

エンコーダは 784→500→符号長の MLP，デコーダは符号長→500→500→784 の MLP である．活性化は公式コードの Leaky ReLU（負の傾き 0.2）で，論文 A.1 の ReLU とは異なる．デコーダは全層バイアスなしで，出力は Bernoulli のロジットである．Batch Normalization は無い．L2 はエンコーダの kernel に対する 0.001 × 1/2 × Σ W^2 である．論文の係数は 0.001，公式フラグの既定 scale は 0.0001 なので，係数は論文，式は公式を採った．

VIMCO は K = 5 で，公式実装と同じく画素交差エントロピーの和を学習信号にして最小化する．論文の多標本下界は対数尤度を最大化する．二値でもこの向きは逆である．符号を論文側へ反転させる調整はしていない．

VAE の潜在符号長は 50，送信長は LDPC 後の 100 である．学習目的は同じ VIMCO に，BSC 周辺化後のビット分布と Bern(0.5) の KL を足したものである．ε が目的に入るため，本学習では ε ごとに VAE を学習する想定である．LDPC は学習中には通さない．テストでは，チャネル前の 50 ビットを 1 本サンプリングし，符号化，BSC，belief propagation，情報ビットの抽出，ニューラル復号の順に接続した．

LDPC は列重み 3，4-cycle 除去，dense 生成行列，`prprp` の最大 50 反復である．50 反復は Figure 3 右からの仮定で，A.1 と B.3 には無い．ε = 0 では Neal の `decode` が誤り率 0 を拒否するため，符号語から情報ビットを直接抽出する．無雑音の 4 ブロックでは情報ビットが一致した．検査を満たさないブロックもビットは破棄していない．

Figure 3 の再構成誤差は，ロジットを 0 以上で 1 にした硬判定の画素平均ハミング率である．画像あたり二乗和は同じ誤りの個数で，ε = 0.1 の NECST では 59.53 になる．論文の 0.052 と同じ桁ではない．画素平均 BCE，画像あたり BCE 和，確率値の平均二乗誤差は別指標として残した．

## 単体テスト

`tests/test_binary_mnist_figure3.py` の 8 件は学習前に成功し，評価パスの修正後にも成功した．確認した内容は，公式分割と 0/1 画素，通常 MNIST の閾値との不一致，MLP の幅とバイアスと Batch Normalization の不在，BSC の反転率，VIMCO 重みの総和と有限勾配，VAE の KL，符号長 100 の LDPC 往復，Adam の 1 ステップ更新である．

## Phase 1 の条件

| 項目 | 値 |
| :--- | :--- |
| ε | 0.1．学習とテストで同じ |
| seed | 0 |
| epoch | 2．本学習の 200 ではない |
| batch size | 100 |
| 最適化 | Encoder と Decoder で別の Adam，学習率 0.001 |
| チェックポイント | 検証集合全体の画素平均 BCE が最小の epoch |
| ピーク VRAM | NECST 95 MB，VAE 160 MB |
| 保存先 | `outputs/ex003_binary_mnist_figure3/phase1/{NECST,VAE_LDPC}/eps0.1/0/` |

検証は公式実装の 1 バッチではなく全 10,000 枚である．初期化時の画素平均 BCE は約 0.693 で，公平な硬判定のハミング率 0.5 に近い．2 epoch 後の検証 BCE は NECST が 0.165，VAE が 0.177 である．

保存済み `log.json` の `train_loss` は，この実行では epoch 0 が画素平均 BCE，epoch 1 以降が VIMCO 境界である．図は両者で定義が揃う `train_mean_bce` と `val_mean_bce` を描いた．評価時の `loss` も以後は VIMCO 境界を返すようにコードを直したが，この Phase 1 のログは再計算していない．

## テスト指標

評価は最良チェックポイントを読んだあと `set_seed` し，テスト 10,000 枚を 1 標本で測った．評価 seed を 0 と 1 にした差は，学習 seed の差ではない．

| 手法 | 指標 | 評価 seed 0 | 評価 seed 1 | 論文 |
| :--- | :--- | ---: | ---: | ---: |
| NECST | 画素平均ハミング率 | 0.07593 | 0.07585 | 0.052 |
| NECST | 画素平均 BCE | 0.1636 | 0.1635 | |
| NECST | 硬判定の画像あたり二乗和 | 59.53 | | |
| VAE，LDPC なし | 画素平均ハミング率 | 0.08280 | 0.08277 | |
| VAE+LDPC | 画素平均ハミング率 | 0.08185 | 0.08190 | 0.064 |
| VAE+LDPC | 無効ブロック | 7340 / 10000 | 7312 / 10000 | |
| VAE+LDPC | 観測した反転率 | 0.1002 | | 0.1 |

seed が 1 つなので，学習 seed 間の標本標準偏差は計算していない．`eval_mean_std.csv` の標準偏差は空である．評価サンプルを変えたハミング率の差は 0.0001 未満で，論文値との差 0.018 から 0.024 より小さい．

図は `figure3_left_hamming.png`，`learning_curves.png`，`reconstructions.png` である．破線は論文の表，ε = 0.1 の点だけが今回の 2 epoch である．再構成図の上段は原画像，中段は NECST，下段は VAE+LDPC で，いずれもテスト先頭 8 枚の硬判定である．データにクラスラベルは無い．

![Phase 1 と論文のハミング率](../outputs/ex003_binary_mnist_figure3/figure3_left_hamming.png)

![2 epoch の BCE](../outputs/ex003_binary_mnist_figure3/learning_curves.png)

![先頭 8 枚の再構成](../outputs/ex003_binary_mnist_figure3/reconstructions.png)

## 未解決

- 200 epoch と seed 0，1，2 の結果は無い．2 epoch の 0.076 と 0.082 を論文の 0.052 と 0.064 と比べて再現の成否は判断できない．
- 符号長 100，ε = 0.1 で無効ブロックが約 73% ある．反復数 50，列重み 3，早期停止あり，という仮定を変えると失敗率は変わり得る．論文はこの失敗率を書いていない．
- 学習中の VAE は周辺化した 50 ビットを復号し，テストは LDPC 後の 50 ビットを復号する．デコーダが見る分布は同じではない．
- 活性化は Leaky ReLU であり，論文 A.1 の ReLU ではない．L2 の scale は 0.001 であり，公式フラグの既定 0.0001 ではない．
- 公式 VIMCO は交差エントロピー和を最小化し，論文の対数尤度最大化とは向きが逆である．
- プロジェクトルートに `tokens.json` が無い．この学習には不要である．

全条件の学習は，上の LDPC 失敗率を見たうえで開始するかどうかを決めてからにする．開始する場合のコマンドは次である．

```bash
.venv_pytorch/bin/python programs/ex003_binary_mnist_figure3/train.py --full
```

Phase 1 の 1 プロセスのピーク VRAM は 160 MB であった．24 GB の GPU では 8 プロセスでも余裕がある．DRAM の計測はしていない．
