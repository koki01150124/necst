# 報告書 028: 学習済み NECST デコーダによる Figure 3（右）の復号時間

## 目的

Choi et al., ICML 2019 の Figure 3（右）は，送信長 200 bit の Omniglot 条件で，LDPC の確率伝播（Belief Propagation，BP）復号と NECST デコーダの CPU，GPU の復号時間を比べている．ex004 では未学習の NECST デコーダでこの図を測った．本実験では，ex005 で 500 epoch 学習した Binary Omniglot の NECST 18 モデル（$` \varepsilon \in \{0.0, 0.1, \dots, 0.5\} `$ × 学習 seed 0，1，2）のデコーダを使い，ex004 と同じ入力，計測関数，設定で復号時間を測り直した．新たな学習は行っていない．

結論は次のとおりである．batch 100 で $` \varepsilon \ge 0.1 `$ のとき，LDPC / NECST CPU は 27.9〜33.1 倍，LDPC / NECST GPU は 138〜167 倍であり，「CPU は約 1 桁，GPU は約 2 桁速い」という論文の傾向は学習済みデコーダでも再現された．ただし速度比の大きさは論文の概算値（CPU 36〜55 倍，GPU 291〜557 倍）より小さい．batch 1 では CPU 3.2〜3.9 倍，GPU 1.5〜1.9 倍にとどまった．学習済みと未学習の時間差は，GPU では全条件で有意でなく，CPU の batch 1 でも有意でなかった．CPU の batch 100 だけで学習済みが 4〜11 % 速く，$` \varepsilon = 0.1 `$〜0.4 では 3 seed すべての対応のある t 検定で $` p < 0.05 `$ であった．この差は，前日の ex004 と本日の再計測の間の差（未学習どうしで 2〜10 %）と同程度の大きさであり，速度比の結論は変わらない．

## 計測の設計

ex004 の計測方法をそのまま使った．仕様の対応は `programs/ex007_omniglot_decode_time_trained/correspondence.md` にある．

| 項目 | 本実験 | ex004 との関係 |
| :--- | :--- | :--- |
| NECST デコーダ | 200 → 500 → 500 → 784，バイアスなし，Leaky ReLU（0.2），ロジット出力 | 同じクラス（ex003 の `BinaryDecoder`） |
| 重み | ex005 の `NECST/eps{ε}/{seed}/best_model.pth` の `decoder.*`．各 $` \varepsilon `$ にその $` \varepsilon `$ で学習した 3 モデルを使う．比較用に ex004 と同じ未学習（seed 0 の Glorot 一様）も測る | 学習済みを追加 |
| 入力 | ex004 が保存した受信語（一様な 100 bit を LDPC で符号化し BSC を通した 200 bit，10,000 ブロック，seed 0 + 1000 × 10ε）．学習済み，未学習，LDPC に同じ受信語を与える | 同じファイル |
| LDPC | `n200_m100_s1`（100 × 200，階数 100，列重み 3，4-cycle 0），Neal の `prprp`，最大 50 反復，検査成立で停止．ex004 の C 計測プログラム `build/ldpc_time` を再ビルドせずに使う | 同じ |
| 計測区間 | NECST はデコーダの forward のみ．CPU は呼び出しごとに `time.perf_counter_ns()`，GPU はモデルと入力を事前に GPU に置き，呼び出し列を `torch.cuda.Event` で挟む．LDPC は C プログラム内の尤度比計算，BP，検査のみ | 同じ関数（`time_necst_cpu`，`time_necst_gpu`） |
| 除外 | モデルの読み込み，GPU への転送，入力の生成，プロセス起動，ファイル入出力，初回呼び出し | 同じ |
| 繰り返し | 各条件 10 回，1 回 10,000 ブロック．batch 1 は 10,000 呼び出し，batch 100 は 100 呼び出し | 同じ |
| ウォームアップ | NECST 100 呼び出し，LDPC 1,000 ブロック | 同じ |
| 実行設定 | CPU 14 スレッド，PyTorch eager，float32，`model.eval()`，`torch.inference_mode()`，`CUBLAS_WORKSPACE_CONFIG` なし，決定論的アルゴリズム無効 | ex004 の主結果と同じ |
| 計測順序 | （デバイス，batch，ε）ごとに，測定番号の各回で未学習と seed 0〜2 を続けて測る．順序は回ごとに 1 つずつ巡回させる | 学習済みと未学習の比較のために追加 |

ex003 の `set_seed` は `CUBLAS_WORKSPACE_CONFIG=:4096:8` と決定論的アルゴリズムを有効にする．ex004 では，この設定で GPU の forward が約 3.4 倍遅くなった．そこで本実験では，19 個のデコーダをすべて読み込んだ後，cuBLAS を初めて使う前に ex004 の `configure_runtime(False)` を適用した．各計測の直前にも，決定論的アルゴリズムが無効で環境変数が未設定であることを確認した．計測終了時も同じ設定であった（`runtime_at_end.json`）．GPU を使うチェックポイントの検証は，設定が混ざらないように別プロセスで行った．

## Phase 1: 学習済みモデルと計測方法の確認

18 個のチェックポイントをすべて確かめた（`outputs/ex007_omniglot_decode_time_trained/checkpoint_check.json`）．

| 確認項目 | 結果 |
| :--- | :--- |
| 18 個の `best_model.pth` の存在と読み込み | 18 / 18 |
| `config.json` の手法，ビット数，ε | NECST，200 bit，ディレクトリ名の ε と一致 |
| デコーダのクラスとパラメータ形状 | ex004 の未学習デコーダと同じ（74.2 万パラメータ） |
| 入力ビット数と出力ロジット数 | 200 と 784 |
| 重みの反映 | 全パラメータがチェックポイントの `decoder.*` と一致し，未学習の重みとは異なる |
| 出力形状 | 学習済み，未学習とも (100, 784) |
| CPU と GPU の forward | 両方で実行でき，出力の最大差は 6.1 × 10⁻⁵ |

LDPC は，$` \varepsilon `$ 6 点と batch 1，100 の 12 条件で，計測プログラムの復号語が ex004 の復号語と全ブロックで一致し，平均反復回数と検査成立率も一致した（`phase1/ldpc_check.json`）．$` \varepsilon = 0.0 `$ でも実際の BP を通しており，10,000 ブロックすべてで反復 0 回で検査が成立した．

$` \varepsilon = 0.1 `$，seed 0 と未学習で，CPU，GPU，batch 1，100 を 2 回ずつ測った（`phase1/`）．値は ex004 と同じ桁であった．初回呼び出しは定常の 1 呼び出しの 1〜8 倍かかり，ウォームアップで計測から除かれていることを確認した．最初の試行では各回で未学習を常に最初に測っていた．このため順序の影響と重みの影響を区別できないと判断し，計測順序を回ごとに巡回させる方式に改めて Phase 1 をやり直した．Phase 1 の最初の試行の結果は集計に含めていない．

## Phase 2: 全条件の計測

NECST の 96 条件（CPU，GPU × batch 2 種 × $` \varepsilon `$ 6 点 × 学習済み 3 seed と未学習）と，LDPC の 12 条件を各 10 回測った．エラーはなく，壁時計は 7 分 26 秒であった．LDPC は学習 seed に依存しないため，1 系列だけを測った．LDPC は 120 回すべての計測で，復号語が ex004 と一致した．

計算機には本実験と無関係のプロセスが常駐しており，計測中の 1 分平均ロードアベレージは 5.0〜16.2（平均 10.0）であった．これには本実験の 14 スレッドも含まれる．各回のロードアベレージは `figures/runs.csv` に記録した．

### batch 100（主図）

100 ブロックを 1 回で復号する時間（s）である．NECST は学習済み 3 seed の平均 ± seed 間の標準偏差（ddof = 1）であり，括弧内は 10 回の繰り返しの標準偏差（3 seed の二乗平均の平方根）である．LDPC は 10 回の平均 ± 繰り返しの標準偏差である．

| $` \varepsilon `$ | LDPC | NECST CPU | NECST GPU | 論文 LDPC | 論文 CPU | 論文 GPU |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 2.08e-4 ± 0.04e-4 | 4.25e-4 ± 0.25e-4（0.21e-4） | 8.32e-5 ± 0.19e-5（0.75e-5） | 3.3e-4 | 2.2e-4 | 1.3e-5 |
| 0.1 | 1.126e-2 ± 0.028e-2 | 4.04e-4 ± 0.03e-4（0.19e-4） | 8.14e-5 ± 0.07e-5（0.68e-5） | 1.16e-2 | 2.2e-4 | 2.8e-5 |
| 0.2 | 1.247e-2 ± 0.032e-2 | 4.03e-4 ± 0.03e-4（0.23e-4） | 8.30e-5 ± 0.41e-5（1.03e-5） | 1.13e-2 | 2.2e-4 | 2.0e-5 |
| 0.3 | 1.270e-2 ± 0.016e-2 | 4.11e-4 ± 0.02e-4（0.22e-4） | 8.26e-5 ± 0.24e-5（0.94e-5） | 1.17e-2 | 2.1e-4 | 2.8e-5 |
| 0.4 | 1.280e-2 ± 0.012e-2 | 4.09e-4 ± 0.04e-4（0.21e-4） | 8.62e-5 ± 0.59e-5（1.46e-5） | 1.18e-2 | 2.2e-4 | 2.8e-5 |
| 0.5 | 1.370e-2 ± 0.031e-2 | 4.14e-4 ± 0.11e-4（0.20e-4） | 8.21e-5 ± 0.27e-5（1.06e-5） | 7.95e-3 | 2.2e-4 | 2.7e-5 |

![Figure 3（右）の再現，学習済みデコーダ，batch 100](../outputs/ex007_omniglot_decode_time_trained/figures/figure3_right_trained_batch100.png)

横軸は BSC のビット反転確率 $` \varepsilon `$，縦軸は 100 ブロックを復号する時間（対数目盛）である．NECST の誤差棒は 3 seed 間の標準偏差である．LDPC には seed 間の標準偏差はない．

NECST の seed 間の標準偏差は，$` \varepsilon = 0.0 `$ の CPU，batch 100（比 1.18）を除き，10 回の繰り返しの標準偏差より小さい（`figures/summary_trained_seeds.csv` の `seed_sd_over_run_sd` は他の 23 条件で 0.02〜0.63）．学習 seed による重みの違いは，復号時間にほとんど影響しない．

### 論文との比較

![論文の概算値との比較](../outputs/ex007_omniglot_decode_time_trained/figures/figure3_right_vs_paper.png)

実線が本実験の学習済みデコーダ（batch 100），破線が論文の値である．論文の値は，ex004 で論文 PDF の Figure 3（右）を画像化し，縦軸の目盛から読み取った概算値であり，論文の実測 CSV ではない（`figures/paper_figure3_right_digitized.csv`）．

| 系列 | 本実験 / 論文（$` \varepsilon \ge 0.1 `$） | 本実験 / 論文（$` \varepsilon = 0.0 `$） |
| :--- | :---: | :---: |
| LDPC | 0.97〜1.10（$` \varepsilon \le 0.4 `$），1.72（$` \varepsilon = 0.5 `$） | 0.62 |
| NECST CPU | 1.85〜1.95 | 1.95 |
| NECST GPU | 2.9〜4.1 | 6.3 |

LDPC の絶対時間は $` \varepsilon = 0.1 `$〜0.4 で論文とほぼ同じである．論文の $` \varepsilon = 0.5 `$ だけが他より短い点は，ex004 と同じく再現されなかった．NECST は CPU が論文の約 1.9 倍，GPU が約 3〜6 倍遅い．論文との条件差は次のとおりである．

| 条件 | 論文 | 本実験 |
| :--- | :--- | :--- |
| ハードウェア | 記載なし | Intel Core i7-14700KF，NVIDIA GeForce RTX 3090，WSL2 |
| フレームワーク | TensorFlow（公式実装） | PyTorch 2.5.1，CUDA 12.4，eager，float32 |
| CPU スレッド数 | 記載なし | 14（論理 CPU 28） |
| batch size | 主図の値は記載なし | 1 と 100．batch 100 を主図としたが，論文と同じ条件とは断定できない |
| LDPC の検査行列 | rate 1/2，Neal の手順のみ記載 | `n200_m100_s1`（`make-ldpc evenboth 3 no4cycle`，seed 1） |
| BP の停止条件 | 50 iterations とだけ記載 | 最大 50 反復，検査成立で早期停止（論文の $` \varepsilon = 0 `$ が短いことからの推定） |
| 入力 | Omniglot の符号 | 一様な情報ビットの LDPC 符号語に BSC を掛けた 200 bit |

### 速度比

LDPC と NECST の 1 ブロックあたりの時間の比である．同じブロック数どうしに換算してから割った．括弧内は 3 seed の範囲である．

| $` \varepsilon `$ | LDPC / CPU，batch 100 | LDPC / GPU，batch 100 | 論文 LDPC / CPU | 論文 LDPC / GPU | LDPC / CPU，batch 1 | LDPC / GPU，batch 1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 0.49（0.46〜0.51） | 2.5（2.5〜2.6） | 1.5 | 25 | 0.07 | 0.03 |
| 0.1 | 27.9（27.8〜28.1） | 138（137〜140） | 54 | 416 | 3.2 | 1.5 |
| 0.2 | 30.9（30.7〜31.2） | 150（143〜157） | 52 | 557 | 3.8 | 1.7 |
| 0.3 | 30.9（30.7〜31.0） | 154（149〜158） | 55 | 416 | 3.6 | 1.8 |
| 0.4 | 31.3（31.0〜31.6） | 149（139〜160） | 54 | 426 | 3.5 | 1.8 |
| 0.5 | 33.1（32.1〜33.7） | 167（161〜170） | 36 | 291 | 3.9 | 1.9 |

`figures/speed_ratios.csv` には，同じ計測で測った未学習デコーダの比と，ex004 の比も並べた．$` \varepsilon \ge 0.1 `$，batch 100 の LDPC / CPU は，学習済みが 27.9〜33.1，本日の未学習が 25.5〜31.6，ex004 が 26.3〜32.3 である．LDPC / GPU は，学習済みが 138〜167，本日の未学習が 142〜161，ex004 が 156〜175 である．学習済み重みに変えても，速度比の桁と傾向は変わらなかった．

論文の主な傾向との対応は次のとおりである．

- **NECST CPU は LDPC より約 1 桁速いか**: batch 100，$` \varepsilon \ge 0.1 `$ で 28〜33 倍であり，再現された．論文の約 54 倍よりは小さい．
- **NECST GPU は LDPC より約 2 桁速いか**: batch 100，$` \varepsilon \ge 0.1 `$ で 138〜167 倍であり，再現された．論文の 291〜557 倍よりは小さい．
- **$` \varepsilon = 0.0 `$**: LDPC は反復 0 回で終わるため CPU より速く（比 0.49），GPU との比は 2.5 である．論文でも $` \varepsilon = 0.0 `$ の比は CPU 1.5，GPU 25 と他より小さく，傾向は同じである．
- **batch 1 でも高速化が維持されるか**: $` \varepsilon \ge 0.1 `$ で CPU 3.2〜3.9 倍，GPU 1.5〜1.9 倍であり，NECST はなお速い．ただし 1 桁には届かない．batch 1 の GPU は CPU より遅い．論文の「バッチ処理なし」の具体的な条件は記載がないため，同じ前提での比較かは分からない．

## 未学習と学習済みの比較

![未学習と学習済みの比較](../outputs/ex007_omniglot_decode_time_trained/figures/trained_vs_untrained.png)

縦軸は 1 ブロックあたりの時間である．灰色の点線が ex004（2026-10-18）の未学習，赤の破線が本実験で同じ計測の中で測り直した未学習，実線が学習済みの 3 seed の平均である．未学習の誤差棒は 10 回の繰り返しの標準偏差，学習済みの誤差棒は seed 間の標準偏差である．

学習済みと，本日測り直した未学習の比（学習済み / 未学習）と検定の結果を示す．Welch の p 値は学習済み 30 回（3 seed × 10 回）と未学習 10 回の比較である．「有意な seed 数」は，同じ測定番号どうしで対応を取った t 検定で $` p < 0.05 `$ となった seed の数である．

| デバイス | batch | 学習済み / 未学習（6 点の範囲） | Welch の p 値の範囲 | 有意な seed 数 |
| :--- | :---: | :---: | :---: | :---: |
| CPU | 1 | 0.971〜1.023 | 0.23〜0.81 | 全 ε で 0 / 3 |
| CPU | 100 | 0.889〜0.957 | 0.0001〜0.059 | ε = 0.1〜0.4 で 3 / 3，ε = 0.0，0.5 で 2 / 3 |
| GPU | 1 | 0.985〜1.002 | 0.25〜0.99 | ε = 0.0 で 1 / 3，他は 0 / 3 |
| GPU | 100 | 0.967〜1.069 | 0.06〜0.92 | 全 ε で 0 / 3 |

- **GPU**: batch 1，100 とも学習済みと未学習の差は有意でなく，比の向きも $` \varepsilon `$ によってばらつく．学習済み重みによる時間差は，繰り返し計測の変動に埋もれる大きさである．
- **CPU，batch 1**: 差は有意でない．
- **CPU，batch 100**: 学習済みが 4〜11 % 速い．$` \varepsilon = 0.1 `$〜0.4 では 3 seed すべてで有意であり，順序を巡回させた計測でも同じ向きであったため，計測順序の偏りでは説明できない．浮動小数点のサブノーマル数は，学習済み，未学習とも重みと中間出力に含まれていなかった．全結合層の演算量は重みの値によらないため，この差の原因は特定できていない．

ex004 との比較では，同じ未学習デコーダでも本日の再計測が ex004 より CPU で 2〜10 % 速かった（batch 1 は 0.90〜0.94 倍，batch 100 は 0.95〜0.98 倍）．LDPC も本日が ex004 の 0.89〜0.93 倍（$` \varepsilon = 0.0 `$，batch 1 のみ 1.05 倍）であった．計測日や計算機の負荷による変動は，学習済み重みの効果と同程度の大きさである．このため，ex004 の未学習の値と本日の学習済みの値を直接比べた差（CPU で 0.86〜0.95 倍）を，重みの効果とみなすことはできない．同じ計測の中で交互に測った比較を主とした．

## batch size の比較

![batch 1 と batch 100](../outputs/ex007_omniglot_decode_time_trained/figures/batch_comparison.png)

左は 1 回の呼び出し（batch 全体）の時間，右は 1 ブロックあたりの時間（batch 全体の時間を batch size で割った値）である．batch 1 の値は 1 ブロックの復号遅延であり，batch 100 の右図の値は 1 ブロックあたりの平均処理時間である．両者は意味が異なる．

| 系列 | batch 1 の 1 ブロック（遅延） | batch 100 の 1 呼び出し（100 ブロック） | batch 100 の 1 ブロック平均 | batch 100 による 1 ブロックあたりの短縮 |
| :--- | :---: | :---: | :---: | :---: |
| LDPC（$` \varepsilon \ge 0.1 `$） | 1.12e-4〜1.36e-4 s | 1.13e-2〜1.37e-2 s | 1.13e-4〜1.37e-4 s | 約 1 倍（逐次処理のため） |
| NECST CPU | 3.40e-5〜3.68e-5 s | 4.03e-4〜4.25e-4 s | 4.03e-6〜4.25e-6 s | 約 8.5 倍 |
| NECST GPU | 7.25e-5〜7.56e-5 s | 8.14e-5〜8.62e-5 s | 8.1e-7〜8.6e-7 s | 約 89 倍 |

GPU は 1 呼び出しの時間が batch 1 と 100 でほぼ同じであり，小さな 3 層の全結合層ではカーネル起動などの固定費が時間を決めている．batch 1 で GPU が CPU より遅いのはこのためである．この傾向は ex004 と同じである．

## LDPC の反復回数

| $` \varepsilon `$ | 平均反復回数 | 反復 0 回のブロック | 検査成立率 | ex004 との復号語の一致 |
| ---: | ---: | ---: | ---: | :---: |
| 0.0 | 0.00 | 10,000 | 1.0000 | 全 20 回一致 |
| 0.1 | 43.21 | 0 | 0.1769 | 全 20 回一致 |
| 0.2〜0.5 | 50.00 | 0 | 0.0000 | 全 80 回一致 |

一致の回数は batch 1，100 の合計である．$` \varepsilon \ge 0.2 `$ では検査が一度も成立せず，早期停止でも 50 回すべて反復した．検査未成立のブロックも除外せずに時間を測った．全記録は `figures/ldpc_iterations.csv` にある．

## 計測の変動

10 回の繰り返しの変動係数（Coefficient of Variation，CV）は，NECST CPU が 0.035〜0.10，NECST GPU の batch 1 が 0.011〜0.058，batch 100 が 0.020〜0.23，LDPC が 0.010〜0.043 であった（`figures/summary_by_condition.csv`）．GPU の batch 100 は 1 回の計測が約 8 × 10⁻³ s と短く，一部の回だけが遅くなる揺らぎで CV が大きくなる．この傾向は ex004 と同じである．

## 出力

| 種類 | パス |
| :--- | :--- |
| プログラム | `programs/ex007_omniglot_decode_time_trained/`（`model.py`，`benchmark.py`，`visualize_results.py`，`correspondence.md`） |
| 単体テスト | `tests/test_omniglot_decode_time_trained.py`（11 件，すべて通過） |
| 読み込み検証 | `outputs/ex007_omniglot_decode_time_trained/checkpoint_check.json` |
| Phase 1 | `outputs/ex007_omniglot_decode_time_trained/phase1/`（`ldpc_check.json`，短い計測，`phase1_conditions.json`） |
| 条件ごとの計測 | `outputs/ex007_omniglot_decode_time_trained/{NECST_CPU,NECST_GPU,NECST_CPU_UNTRAINED,NECST_GPU_UNTRAINED,LDPC_EARLY50}/bs{batch}_eps{ε}/{seed}/timing.json` |
| 計測環境と条件 | `phase2_conditions.json`（CPU，GPU，ライブラリ，計測プログラムと符号の SHA-256，ロードアベレージ），`runtime_at_end.json` |
| 進捗 | `bench_status.txt`，`progress.log`，`phase2_stdout.log` |
| 計測回ごとの CSV | `figures/runs.csv`（ex004 の計測回も含む） |
| 平均・標準偏差 | `figures/summary_by_condition.csv`（10 回の平均と SD），`figures/summary_trained_seeds.csv`（3 seed の平均，seed 間 SD，run 間 SD） |
| 速度比 | `figures/speed_ratios.csv` |
| 未学習との比較 | `figures/trained_vs_untrained.csv` |
| LDPC | `figures/ldpc_iterations.csv` |
| 図（PNG） | `figures/figure3_right_trained_batch100.png`，`figure3_right_trained_batch1.png`，`figure3_right_vs_paper.png`，`trained_vs_untrained.png`，`batch_comparison.png` |

`visualize_result.ipynb` に ex007 のセルを追加し，ノートブック全体を実行した．この実行で ex001〜ex006 の集計 CSV と PNG は保存済みの結果から再生成されたが，チェックポイント，`timing.json`，受信語，符号ファイルは変更されていないことを確認した．

## 残った論点と次の候補

- CPU の batch 100 で，学習済みデコーダが未学習より 4〜11 % 速い．同じ計測の中で順序を巡回させても再現し，サブノーマル数は原因ではなかった．演算量は同じであり，原因は未特定である．速度比の結論には影響しない大きさである．
- 計測中のロードアベレージは平均 10 であり，本実験と無関係の常駐プロセスがあった．同じ未学習デコーダでも ex004 との差が 2〜10 % あった．絶対時間をより厳密に比べるには，負荷のない状態で ex004 と ex007 を同じ日に連続して測る必要がある．
- 論文との速度比の差（CPU で約 1/2，GPU で約 1/3）は，NECST の絶対時間が論文より長いことによる．フレームワーク（TensorFlow と PyTorch eager）やハードウェアの違いが候補であるが，切り分けていない．
- 論文の $` \varepsilon = 0.5 `$ の LDPC だけが短い点は，ex004 と同じく再現されなかった．論文の検査行列や停止条件が分からないため，原因は不明である．
- 論文の主図の batch size と「バッチ処理なし」の条件は記載がない．batch 100 を主図としたのは仮定である．
