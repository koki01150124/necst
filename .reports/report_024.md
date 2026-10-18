# 報告書 024: Omniglot 条件，Figure 3（右）の復号時間

## 目的

Choi et al.，ICML 2019 の Figure 3（右）にならい，送信長 200 bit で NECST デコーダの forward と LDPC の確率伝播（Belief Propagation，BP）の復号時間を比べる．$` \varepsilon \in \{0.0, 0.1, 0.2, 0.3, 0.4, 0.5\} `$ の各点で 10 回計測し，平均と標本標準偏差（ddof = 1）を求めた．

NECST の重みは未学習である．以下の NECST の数値は，すべて**未学習モデルによるアーキテクチャの速度測定**であり，500 epoch 学習した Omniglot モデルの完全な再現ではない．

## 計測の設計

### 論文との条件対応

論文に記載がない条件は実装上の仮定として決めた．同じ表を `outputs/ex004_omniglot_decode_time/condition_mapping.csv` に保存した．

| 項目 | 論文 | 再現実装 | 区分 |
| :--- | :--- | :--- | :--- |
| データ | Static binarized Omniglot（A.2） | 一様な 100 bit の情報を LDPC で符号化し，BSC を通した 200 bit を両手法に同じく入れる | 仮定．全結合層と BP の時間は入力値にほぼ依存しない |
| 送信長 | 200 bit | 200 bit | 一致 |
| NECST デコーダ | MNIST と同じ構造（A.2），公式 `dec_arch=500,500` | 200→500→500→784，バイアスなし，Leaky ReLU（傾き 0.2），出力は logits | 公式 `necst.py` と一致 |
| NECST の重み | 500 epoch 学習済み | 未学習（Glorot 一様） | 相違 |
| LDPC 符号 | rate 1/2，Neal の手順（B.2） | `make-ldpc` n = 200，検査 100，`evenboth 3 no4cycle`，seed 1，`make-gen dense` | 報告書 023 の 100 bit 符号と同じ方針で，符号長だけを変えた |
| LDPC 反復 | 50 iterations | 主結果は最大 50 回の早期停止．固定 50 回も計測 | 仮定（後述） |
| LDPC 実装 | Neal の C 実装 | Neal の `dec.c` などをリンクした計測プログラム `ldpc_time.c` | 復号結果は `decode` と一致 |
| 繰り返し | 10 runs の平均（§5.4） | 10 runs．平均と標本標準偏差 | 一致 |
| 1 run の処理量 | 記載なし | 10,000 ブロック（両手法で同じ受信語） | 仮定 |
| batch size | バッチあり・なしの双方に言及．主図の値は記載なし | 1 と 100 | 100 は本実装の比較条件であり，論文の値とは断定しない |
| 縦軸 | Time (s)．何ブロック分かは記載なし | batch 100 は 100 ブロックを 1 回で復号する時間，batch 1 は 1 ブロックの時間 | 仮定 |
| ハードウェア | 記載なし | Intel Core i7-14700KF，NVIDIA GeForce RTX 3090，WSL2 | 相違．絶対時間は参考値 |
| ライブラリ | TensorFlow（公式コード） | PyTorch 2.5.1，CUDA 12.4，eager，float32 | 相違 |

### 200 bit の LDPC 符号

`datasets/ex004_omniglot_decode_time/ldpc/n200_m100_s1.pchk` と `.gen` を新たに生成した．検査行列は 100 × 200，GF(2) 上の階数 100，列重みはすべて 3，行重みは 4 から 7（平均 6.0），4-cycle は 0 個である．`make-ldpc` は生成時に 24 個の 4-cycle を除いた．ex003 の 100 bit 符号 `n100_m50_s1` から変えたのは $` n `$ と検査数だけであり，構成法，乱数 seed，生成行列の作り方は同じである．ex003 の `ldpc.py` は読み込むだけで，変更していない．

### 計測区間

| 系列 | 計測区間 | 除外したもの |
| :--- | :--- | :--- |
| LDPC | C プログラム内で，1 呼び出し分のブロックについて尤度比の計算，`prprp_decode`，検査の合計．`clock_gettime(CLOCK_MONOTONIC)` | プロセス起動，検査行列の読み込み，受信語と結果の入出力 |
| NECST CPU | `model.eval()`，`torch.inference_mode()` の下で forward 1 回ごとに `time.perf_counter_ns()` | モデル生成，重みの読み込み，入力の生成 |
| NECST GPU | モデルと入力を事前に GPU へ置き，100 呼び出し分を `torch.cuda.Event` で挟む | ホストとデバイスの転送 |
| NECST GPU（転送込み，参考） | 1 呼び出しごとに，非 pinned メモリからの H2D 転送，forward，784 logits の D2H 転送を同期して計測 | なし |

ウォームアップは，NECST が計測前に 100 呼び出し，LDPC が 1,000 ブロックである．CPU のスレッド数は PyTorch の既定値 14（論理 CPU 28）に固定した．参考に 1 スレッドも計測した．実行方式は PyTorch eager，float32，`torch.compile` なし，TF32 なし，cuDNN benchmark なしである．計測プログラムと Neal のオブジェクトはどちらも gcc 11.4.0 の `-O` でコンパイルした．環境の全記録は `environment.json` にある．

ex003 の `set_seed` が設定する `CUBLAS_WORKSPACE_CONFIG=:4096:8` は，この環境で GPU の forward を約 3.4 倍遅くする．復号時間の主結果ではこの環境変数を cuBLAS の初回使用前に外した．設定したままの計測も `NECST_GPU_DET` と `NECST_GPU_TRANSFER_DET` として残した．

### ε = 0 の扱い

ex003 の評価では $` \varepsilon = 0 `$ で復号器を通さず情報ビットを取り出していたが，この時間は計測に使っていない．Neal の `decode` コマンドは $` \varepsilon \le 0 `$ を受け付けないため，計測プログラムは $` \varepsilon = 0 `$ の尤度比（無限大）を直接与えて BP を呼ぶ．このとき早期停止では反復前の検査が成立して反復回数は 0 回となり，固定 50 回では 50 回の反復を行ったうえで正しい符号語を返す．他の $` \varepsilon `$ の値で代用はしていない．

論文の図では $` \varepsilon = 0 `$ の LDPC だけが他より 1 桁以上短い．固定 50 回なら $` \varepsilon `$ によらずほぼ同じ時間になるはずなので，論文の LDPC は早期停止で計測されたと推定し，最大 50 回の早期停止を主結果とした．これは推定であり，論文に明記はない．

## Phase 1: 計測方法の確認

ex003 の 100 bit 符号と，ex003 の学習済み NECST（$` \varepsilon = 0.1 `$，seed 0）を読み取り専用で使い，$` \varepsilon \in \{0.0, 0.1, 0.5\} `$ で確認した．結果は `outputs/ex004_omniglot_decode_time/phase1/` にあり，Figure 3（右）の正式な結果には含めない．

- **復号結果の一致**: 計測プログラムの復号ビット，反復回数，検査の成否は，Neal の `decode -t` と全ブロックで一致した．Phase 2 の 200 bit 符号でも，$` \varepsilon \in \{0.1, \dots, 0.5\} `$ の各 1,000 ブロック，早期停止と固定 50 回の双方で一致した（`phase2_ldpc_verification.json`）．$` \varepsilon = 0 `$ では復号結果が送信した符号語と一致した．
- **プロセス起動の除外**: プロセス全体の壁時計は内部計測の 1.56 から 1.58 倍（50 回反復），$` \varepsilon = 0 `$ の早期停止では 5.2 倍であった．CLI の `decode` を 1 回起動した時間は，$` \varepsilon = 0.1 `$ で 1 ブロックあたり 8.4 × 10⁻⁵ s であり，内部計測の 5.3 × 10⁻⁵ s より長い．内部計測はこの差を含まない．
- **ウォームアップ**: ウォームアップ前の初回呼び出しは，定常の 1 呼び出しの約 1 から 685 倍かかった．$` \varepsilon = 0.0 `$，batch 1 の条件で特に大きく，ウォームアップは必要である．
- **安定性**: 10 runs の変動係数（Coefficient of Variation，CV）は，LDPC で 5 % 以下，NECST CPU で 14 % 以下であった．NECST GPU の batch 100 は最大 0.44 と大きい．これは 10 runs のうち一部の run で全体が遅くなる変動による（後述）．
- **重みの影響**: 学習済み重みと未学習重みの CPU 時間の比は 0.89 から 1.17 で，CV と同程度である．速度計測には未学習の重みで足りると判断した．
- **単位**: 「1 run の合計時間」「1 呼び出しの時間」「1 ブロックの時間」を別の列で保存し，ブロック数と呼び出し数から換算した．

重大な問題はなかったため，Phase 2 に進んだ．

## Phase 2: 200 bit の結果

`benchmark.py --phase 2` の 72 条件と，`--deterministic` の 24 条件を実行した．エラーは発生していない．

### batch 100（主図）

100 ブロックを 1 回で復号する時間（s）である．値は 10 runs の平均 ± 標本標準偏差である．

| $` \varepsilon `$ | LDPC 早期停止（主） | LDPC 固定 50 回 | NECST CPU | NECST GPU | 論文 LDPC | 論文 CPU | 論文 GPU |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 2.33e-4 ± 0.06e-4 | 1.364e-2 ± 0.006e-2 | 4.61e-4 ± 0.38e-4 | 9.6e-5 ± 2.6e-5 | 3.3e-4 | 2.2e-4 | 1.3e-5 |
| 0.1 | 1.208e-2 ± 0.010e-2 | 1.371e-2 ± 0.021e-2 | 4.60e-4 ± 0.16e-4 | 7.8e-5 ± 0.4e-5 | 1.16e-2 | 2.2e-4 | 2.8e-5 |
| 0.2 | 1.377e-2 ± 0.009e-2 | 1.359e-2 ± 0.008e-2 | 4.59e-4 ± 0.21e-4 | 8.6e-5 ± 1.6e-5 | 1.13e-2 | 2.2e-4 | 2.0e-5 |
| 0.3 | 1.393e-2 ± 0.028e-2 | 1.362e-2 ± 0.022e-2 | 4.58e-4 ± 0.30e-4 | 8.0e-5 ± 0.5e-5 | 1.17e-2 | 2.1e-4 | 2.8e-5 |
| 0.4 | 1.384e-2 ± 0.013e-2 | 1.363e-2 ± 0.027e-2 | 4.76e-4 ± 0.41e-4 | 8.1e-5 ± 0.4e-5 | 1.18e-2 | 2.2e-4 | 2.8e-5 |
| 0.5 | 1.469e-2 ± 0.016e-2 | 1.462e-2 ± 0.034e-2 | 4.55e-4 ± 0.42e-4 | 9.3e-5 ± 3.5e-5 | 7.95e-3 | 2.2e-4 | 2.7e-5 |

論文の値は，原論文 PDF の Figure 3（右）を 400 dpi で画像化し，縦軸の目盛から読み取った近似値である（`paper_figure3_right_digitized.csv`）．

![Figure 3（右），batch 100](../outputs/ex004_omniglot_decode_time/figure3_right_batch100.png)

![論文値との重ね描き](../outputs/ex004_omniglot_decode_time/figure3_right_vs_paper.png)

実線と丸が再現値，破線とバツ印が論文値である．

NECST GPU の batch 100 では，$` \varepsilon = 0.0 `$ と 0.5 の標準偏差が大きい．10 runs のうち 1 回だけ，中央値の 1.9 倍（$` \varepsilon = 0.0 `$）と 2.4 倍（$` \varepsilon = 0.5 `$）に遅くなったためである．1 ブロックあたりの中央値は $` \varepsilon `$ によらず 7.7 × 10⁻⁷ から 8.8 × 10⁻⁷ s に収まる．WSL2 上の GPU 実行で起きる揺らぎと考えているが，原因は特定していない．主の統計量は平均と標準偏差のままとし，中央値は `summary.csv` の `per_block_median_s` に記録した．

### LDPC の反復回数

| $` \varepsilon `$ | 早期停止の平均反復回数 | 早期停止の検査成立率 | 固定 50 回の検査成立率 |
| ---: | ---: | ---: | ---: |
| 0.0 | 0.00 | 1.0000 | 1.0000 |
| 0.1 | 43.21 | 0.1769 | 0.1764 |
| 0.2 | 50.00 | 0.0000 | 0.0000 |
| 0.3 | 50.00 | 0.0000 | 0.0000 |
| 0.4 | 50.00 | 0.0000 | 0.0000 |
| 0.5 | 50.00 | 0.0000 | 0.0000 |

$` \varepsilon \ge 0.2 `$ では検査が一度も成立せず，早期停止でも 50 回すべて反復する．このため早期停止と固定 50 回の差は $` \varepsilon = 0.0 `$ と 0.1 にしか現れない．$` \varepsilon = 0.1 `$ の固定 50 回では，一度成立した検査が反復を続けるうちに崩れたブロックが 5 個あった．反復回数が同じでも，$` \varepsilon = 0.5 `$ は 0.2 から 0.4 より 1 ブロックあたり約 6 % 遅い．原因は確認していない．全記録は `ldpc_iterations.csv` にある．

### batch 1 と batch 100

1 ブロックあたりの時間（s）である．

| $` \varepsilon `$ | LDPC 早期停止 | NECST CPU，batch 1 | NECST CPU，batch 100 | NECST GPU，batch 1 | NECST GPU，batch 100 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 2.30e-6 | 3.72e-5 | 4.61e-6 | 7.51e-5 | 9.6e-7 |
| 0.1 | 1.219e-4 | 3.84e-5 | 4.60e-6 | 7.38e-5 | 7.8e-7 |
| 0.2 | 1.391e-4 | 3.87e-5 | 4.59e-6 | 7.55e-5 | 8.6e-7 |
| 0.3 | 1.391e-4 | 3.92e-5 | 4.58e-6 | 7.45e-5 | 8.0e-7 |
| 0.4 | 1.380e-4 | 3.89e-5 | 4.76e-6 | 7.40e-5 | 8.1e-7 |
| 0.5 | 1.491e-4 | 3.89e-5 | 4.55e-6 | 7.40e-5 | 9.3e-7 |

表の LDPC は batch 1 の値である．LDPC はブロックを 1 個ずつ復号するため，batch 100 の 1 ブロックあたりの時間との差は 2 % 以内であり，その 100 倍が主図の値になる．NECST は batch 100 で 1 ブロックあたり CPU が約 8 倍，GPU が約 90 倍速くなる．batch 1 の GPU は CPU より遅い．3 層の小さな全結合層では，GPU の計算そのものよりカーネル起動などの固定費が支配的になるためである．

![batch 1 と batch 100](../outputs/ex004_omniglot_decode_time/batch_comparison.png)

![Figure 3（右）と同じ形式，batch 1](../outputs/ex004_omniglot_decode_time/figure3_right_batch1.png)

## Phase 3: 評価

### 速度比

LDPC の時間を NECST の時間で割った値である．batch 100 と論文の比は，同じ処理量（100 ブロック）どうしの比になっている．

| $` \varepsilon `$ | LDPC / CPU，batch 100 | LDPC / GPU，batch 100 | 論文 LDPC / CPU | 論文 LDPC / GPU | LDPC / CPU，batch 1 | LDPC / GPU，batch 1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 0.50 | 2.4 | 1.5 | 25 | 0.06 | 0.03 |
| 0.1 | 26.3 | 156 | 54 | 416 | 3.2 | 1.7 |
| 0.2 | 30.0 | 160 | 52 | 557 | 3.6 | 1.8 |
| 0.3 | 30.4 | 175 | 55 | 416 | 3.5 | 1.9 |
| 0.4 | 29.1 | 171 | 54 | 426 | 3.6 | 1.9 |
| 0.5 | 32.3 | 158 | 36 | 291 | 3.8 | 2.0 |

LDPC は最大 50 回の早期停止である．固定 50 回にすると，$` \varepsilon = 0.0 `$ の比は CPU が 29.6，GPU が 142 になり，他の $` \varepsilon `$ はほぼ変わらない（`speed_ratios.csv`）．参考系列での batch 100 の LDPC / NECST 比は，$` \varepsilon \ge 0.1 `$ で次のとおりである．

- CPU 1 スレッド: 9.3 から 11.3
- GPU 転送込み: 37 から 49
- 決定論的設定の GPU: 44 から 53

### 絶対時間

- **LDPC**: $` \varepsilon \ge 0.1 `$ では，100 ブロックの再現値 1.21 × 10⁻² から 1.47 × 10⁻² s が，論文の 7.95 × 10⁻³ から 1.18 × 10⁻² s と同じ桁にある．$` \varepsilon \le 0.4 `$ では 1.04 から 1.23 倍である．$` \varepsilon = 0.0 `$ の早期停止も 2.33 × 10⁻⁴ s に対して論文は 3.3 × 10⁻⁴ s である．論文の $` \varepsilon = 0.5 `$ だけが他より短いが，再現では短くならなかった．
- **NECST CPU**: 4.6 × 10⁻⁴ s で，論文の約 2.1 倍である．
- **NECST GPU**: 7.8 × 10⁻⁵ から 9.6 × 10⁻⁵ s で，論文の 3 から 7 倍である．GPU の時間は計算量ではなく 1 呼び出しの固定費で決まっており，batch 1 でもほぼ同じ 7.4 × 10⁻⁵ s であった．

ハードウェアとライブラリが論文と異なるため，絶対時間は参考値である．LDPC の絶対時間が論文とほぼ一致することは，縦軸を 100 ブロック分の時間とした仮定と矛盾しない．ただし，仮定を裏づけるものではない．

### 論文の主張との対応

- **batch 100 で CPU が 1 桁速い**: 再現できた．$` \varepsilon \ge 0.1 `$ で LDPC / CPU は 26 から 32 である．論文の約 54 より小さいのは，NECST CPU の絶対時間が論文より長いためである．
- **batch 100 で GPU が 2 桁速い**: 再現できた．$` \varepsilon \ge 0.1 `$ で LDPC / GPU は 156 から 175 である．論文の 291 から 557 より小さい．
- **$` \varepsilon = 0.0 `$**: 早期停止の LDPC は反復せずに終わるため，CPU（比 0.50）より速く，GPU との比は 2.4 である．論文でも $` \varepsilon = 0.0 `$ の比は CPU 1.5，GPU 25 と他の $` \varepsilon `$ より小さく，傾向は同じである．
- **バッチ処理なしでも 1 桁速い（§5.4）**: この環境では再現できなかった．batch 1 の LDPC / CPU は 3.2 から 3.8，LDPC / GPU は 1.7 から 2.0 である．batch 1 の NECST CPU は 1 呼び出し 3.8 × 10⁻⁵ s で，batch 100 の 1 呼び出し 4.6 × 10⁻⁴ s と比べて処理量は 1/100 なのに時間は 1/12 にしかならない．eager 実行の呼び出しの固定費が支配的になっている．論文の「バッチ処理なし」の具体的な条件は記載がなく，比較の前提が一致しているかは分からない．

![全系列，batch 100（1 ブロックあたり）](../outputs/ex004_omniglot_decode_time/all_methods_batch100.png)

## 500 epoch 学習の必要性

速度の比較だけなら必要ない．NECST の forward の計算量は重みの値に依存せず，Phase 1 でも学習済みと未学習の時間差は計測の揺らぎと同程度であった．学習済みモデルが必要になるのは，「学習済み Omniglot モデルで Figure 3（右）を再現した」と言う場合と，同じモデルで復号品質も示す場合である．

計算時間の見積もりを示す．報告書 023 の Binary MNIST（学習 50,000 枚，評価込み）は 1 モデル 200 epoch で約 14 分（1 epoch 約 4.3 s）であった．Omniglot の学習集合を約 24,000 枚とすると 1 epoch は約 2 s で，500 epoch は 1 モデル約 20 分と見込まれる．時間計測には 1 モデルあれば足りる．ただし Omniglot のデータは `datasets/` にまだない．これらは見積もりであり，学習は開始していない．

## 出力

`outputs/ex004_omniglot_decode_time/` に次を保存した．

- 測定回ごとの時間: `runs.csv`，各条件の `{手法}/bs{batch}_eps{ε}/0/timing.json`
- 平均と標準偏差: `summary.csv`
- 速度比: `speed_ratios.csv`
- LDPC の反復回数と時間: `ldpc_iterations.csv`
- 条件対応表: `condition_mapping.csv`
- 実行環境: `environment.json`，`phase2_conditions.json`，`phase2_conditions_deterministic.json`
- LDPC の復号結果の照合: `phase2_ldpc_verification.json`
- 論文図の読み取り値: `paper_figure3_right_digitized.csv`，`paper_figure3_right.png`
- 図: `figure3_right_batch100.png`，`figure3_right_batch1.png`，`figure3_right_vs_paper.png`，`batch_comparison.png`，`all_methods_batch100.png`，`all_methods_batch1.png`
- Phase 1: `phase1/`

テスト `tests/test_omniglot_decode_time.py` の 5 件と `tests/test_binary_mnist_figure3.py` の 10 件は通った．このテストでは，計測プログラムの復号結果が Neal の `decode` と一致すること，$` \varepsilon = 0 `$ の反復回数と復号結果，batch size で復号結果が変わらないこと，デコーダの構造が公式実装と一致すること，条件数と単位の換算を確かめている．

## 残った論点と次の候補

1. 論文の縦軸が何ブロック分の時間か，論文の LDPC が早期停止かは仮定のままである．公式リポジトリに計測コードがあれば照合する．
2. batch 1 で NECST が 1 桁速いという主張は再現できていない．`torch.compile` や TorchScript で呼び出しの固定費を減らすと比は変わりうるが，論文の実行方式が分からないため，今回は最適化を加えていない．比較するなら別系列として記録する．
3. GPU の時間は WSL2 の起動の固定費と揺らぎの影響を受けている．ネイティブ Linux で計測すると，GPU の絶対時間と変動が変わる可能性がある．
4. 学習済み Omniglot モデルが必要な場合は，データを用意し，1 モデル（約 20 分の見込み）を学習してから同じ計測を繰り返す．
