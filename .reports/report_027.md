# 報告書 027: Random bits，Figure 3（左）の再構成誤差

## 目的

Choi et al., ICML 2019 "Neural Joint Source-Channel Coding" の Figure 3（左）のうち，Random bits の再構成誤差を PyTorch で再現した．長さ 100 のランダムビット列を，50 bit の符号を出力する NECST と，25 bit の潜在符号をレート 1/2 の低密度パリティ検査（Low-Density Parity-Check，LDPC）符号で 50 bit にする離散 VAE（VAE+LDPC）で二元対称通信路（Binary Symmetric Channel，BSC）越しに送り，100 bit 平均のハミング率を比べた．ビット反転確率は $` \varepsilon \in \{0.0, 0.1, 0.2, 0.3, 0.4, 0.5\} `$，学習 seed は 0，1，2，手法は 2 つで，合計 36 モデルを 200 epoch 学習した．36 モデルはすべて完了し，失敗と再開は 0 件である．Phase 4 の再評価では 36 モデルすべてで保存値とビット単位で一致した．

主な結果は次のとおりである．NECST の 3 seed 平均は論文値と 0.003 から 0.024 の差で一致した．一方，VAE+LDPC は全 $` \varepsilon `$ でハミング率が約 0.50 となり，潜在符号が入力の情報を運ばない解（事後分布の崩壊）に収束した．この結果，論文で VAE+LDPC が優位とされた $` \varepsilon = 0.3, 0.4 `$ でも，再現では NECST が 3 seed すべてで優位であった．

## 仕様の対応

原論文，公式実装，本実装の対応は `programs/ex006_random_bits_figure3/correspondence.md` に表としてまとめ，同じ内容を `outputs/ex006_random_bits_figure3/condition_mapping.csv` に保存した．主な点を以下に示す．

| 項目 | 本実装 | 根拠 |
| :--- | :--- | :--- |
| データ | 公式 `gen_random_bits.py` と同じく `np.random.seed(1234)` の後に Train → Validation → Test の順で `randint(0, 2, ·)`．5,000 / 1,000 / 1,000，100 bit | A.3，公式実装 |
| NECST | 100 → 500 → 50，50 → 500 → 500 → 100，Leaky ReLU（0.2），エンコーダ出力層とデコーダはバイアスなし，Bernoulli ロジット出力 | A.3（MNIST と同じ構造），公式 `necst.py` |
| VAE | 100 → 500 → 25，25 → 500 → 500 → 100．周辺化後のビット確率 $` q_{\mathrm{noisy}} `$ と Bern(0.5) の KL をエンコーダ損失に加える | B.3 |
| 学習 | 200 epoch，batch 100，Adam（学習率 0.001，エンコーダ用とデコーダ用の 2 つ），VIMCO $` K = 5 `$，エンコーダ kernel の L2 0.001 | A.3，公式実装 |
| LDPC | 新規の 25 × 50 符号（列重み 3，4-cycle 0，階数 25），`prprp` で最大 50 反復，検査成立で停止 | B.2，ex003〜ex005 と同じ方針 |
| 評価 | 復号器ロジットを 0 以上で 1 とした硬判定の 100 bit 平均ハミング率．チェックポイントは検証 BCE 最小の epoch | ex003，ex005 と同じ定義 |

ハミング率は，テスト入力 $` x_{ij} `$ と復元 $` \hat{x}_{ij} `$ に対して

```math
D = \frac{1}{N \times 100} \sum_{i=1}^{N} \sum_{j=1}^{100} \mathbb{1}\left[ x_{ij} \neq \hat{x}_{ij} \right]
```

と定義する．ここで $` N = 1000 `$ はテストサンプル数である．補助指標として，ロジットとビットのシグモイド交差エントロピーのビット平均（以下 BCE）も記録した．

公式実装と異なる点は次の 3 つである．第 1 に，公式 `necst.py` は `input_dim == 100` のとき `img_dim = 100` とし，入力 placeholder を `[None, 100, 100, 3]` とする分岐に進む．このため公式コードは Random bits のバッチ (B, 100) をそのままでは受け付けない．本実装は公式コードを改変せず，入力を常に (B, 100) とした．第 2 に，公式の活性化は Leaky ReLU であり，論文 A.1 の ReLU とは異なる．本実装は公式に合わせた．第 3 に，公式のチェックポイント選択は検証の先頭 1 バッチの損失であるが，本実装は検証 1,000 サンプル全体の BCE を用い，テスト集合は選択に使わない．

## データセットの生成と検証

公式 `gen_random_bits.py` を実際に実行した出力（`datasets/ex006_random_bits_figure3/official/`）と，本実装の再生成（`datasets/ex006_random_bits_figure3/random/`）を比べた．結果は `outputs/ex006_random_bits_figure3/dataset/dataset_check.json` にある．

| 分割 | 形状 | 値 | ビット 1 の割合 | 位置ごとの割合の範囲 | 公式との一致 | SHA-256（.npy） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Train | (5000, 100) | 0, 1 | 0.50041 | 0.480〜0.519 | 一致 | `7e8058ac…301d41fb8` |
| Validation | (1000, 100) | 0, 1 | 0.50111 | 0.465〜0.546 | 一致 | `cc617a14…5511036f29` |
| Test | (1000, 100) | 0, 1 | 0.50271 | 0.458〜0.558 | 一致 | `65181458…dbd5b6634ffa` |

3 分割とも公式出力と全要素および dtype（int64）が一致し，.npy ファイルの SHA-256 も一致した．公式 `convert_to_records.py` の float32 化とバイト列の往復を再現した値も一致した．分割内の重複行，分割間の共通行はいずれも 0 であり，7,000 行はすべて異なる．学習 seed を 0，1，2 と変えて作った DataLoader の中身（順序を除く）は同一であり，データ生成 seed 1234 と学習 seed は独立している．

## LDPC 符号

`make-ldpc 25 50 seed evenboth 3 no4cycle` は，ex003 と同じ seed 1 では 4-cycle が 20 個残り，除去が完了しなかった．符号長 50 では seed によって除去が終わらないため，「seed 1 から昇順に試し，列重み 3，4-cycle 0，GF(2) 上の階数 25 をすべて満たす最初の seed」を採用する規則とした．この規則は検査行列の構造だけで決まり，再構成誤差は参照しない．seed 1 から 19 はすべて 4-cycle が 4〜33 個残り，seed 20 が最初に条件を満たした（`datasets/ex006_random_bits_figure3/ldpc/seed_scan.json`）．`make-ldpc` は 4-cycle を除くために列内の 1 を移動するため，行重みは 4〜9（平均 6）の不均一となる．

| 検証項目 | 結果 |
| :--- | :--- |
| 検査行列 H の形状 | 25 × 50 |
| GF(2) 上の階数 | H は 25，G は 25 |
| 列重み，4-cycle | 3，0 |
| $` \mathbf{H} \mathbf{G}^{\top} = \mathbf{0} `$ | 成立 |
| 1,000 個のランダムな情報ビットの符号語で $` \mathbf{H} \mathbf{c} = \mathbf{0} `$ | 成立 |
| $` \varepsilon = 0 `$ の完全復元 | 1,000 ブロックすべて一致 |
| 受信ビットに対する尤度比の符号 | 受信 1 で 1 より大，受信 0 で 1 より小 |
| 検査未成立ブロックの情報ビット | 破棄せず，復号語の情報ビット位置の値をそのまま返す |

結果は `datasets/ex006_random_bits_figure3/ldpc/code_check.json` にあり，符号ファイルの SHA-256 は `code_fingerprint.json` に固定した．全 36 モデルで同じ符号を使った．

## 実装とテスト

実験ディレクトリは `programs/ex006_random_bits_figure3/` である．`model.py` は ex003 の `BinaryJSCC`（BSC の周辺化，サンプリング，L2）を継承し，入力次元だけを 100 にしたエンコーダとデコーダを持つ `RandomBitsJSCC` を定義する．`ldpc.py` は ex003 の LDPC 処理を読み込み，50 bit 符号の生成と往復を行う．`train.py` は ex005 と同じ学習，再開，評価の処理を Random bits 用にしたものである．ex001〜ex005 のプログラムは変更していない．

`tests/test_random_bits_figure3.py` の 18 件はすべて通過した．データの件数，値，公式系列との一致，学習 seed 非依存，モデルの層構成とバイアス，入力が (B, 100) 以外なら例外となること，BSC 周辺化の式と $` \varepsilon = 0.5 `$ で確率が常に 0.5 となること，損失・評価指標・Adam の 1 回更新が ex003 とビット単位で一致すること，VIMCO の重み和と勾配，ハミング率の定義，BSC の反転率，LDPC の 8 項目，ジョブ構成，乱数状態の保存と復元を確認した．

## Phase 1: スモークテストと再開

$` \varepsilon = 0.1 `$，seed 0 の 2 モデルを 3 epoch 学習し，テスト評価まで通した（`outputs/ex006_random_bits_figure3/phase1_smoke/`，本学習とは別ディレクトリ）．同じ条件を epoch 2 で中断して再開した run と比べると，重みの最大差は 0，Adam の 1 次モーメント，`log.json`，テストのハミング率がすべて一致した（`resume_check.json`）．損失はすべて有限であった．

## Phase 2: $` \varepsilon = 0.1 `$，seed 0

| 項目 | NECST | VAE+LDPC |
| :--- | :--- | :--- |
| テストのハミング率 | 0.3451 | 0.4999 |
| 論文値 | 0.357 | 0.375 |
| 最良 epoch | 199 | 135 |
| 学習時間 | 73.8 秒 | 78.8 秒 |
| 1 epoch の平均 | 0.369 秒 | 0.394 秒 |
| テスト評価 | 0.2 秒 | 0.6 秒 |
| ピーク VRAM（予約） | 80 MB | 100 MB |
| プロセスのピーク RSS | 1.16 GB | 1.17 GB |

![Phase 2 の学習曲線](../outputs/ex006_random_bits_figure3/phase2/learning_curves_eps0.1_seed0.png)

VAE の検証 BCE は epoch 1 から $` \ln 2 \approx 0.6931 `$ に張り付き，潜在符号を使わない解に収束した．数値の発散やチェックポイントの破損はなく，損失と勾配の実装は ex003 と一致することをテストで確認済みであるため，論文値との差を理由には停止せず Phase 3 に進んだ．この崩壊の原因は「考察」で述べる．2 モデルの実測から，残り 34 モデルは逐次実行で 17 × 74.0 秒 + 17 × 79.4 秒 = 2,608 秒（約 43 分），36 モデル全体で約 46 分と見積もった（`phase2/remaining_estimate.json`）．1 モデルあたり DRAM 約 1.2 GB，VRAM 約 0.1 GB であり，空き DRAM 約 26 GB，空き VRAM 約 23 GB に対して十分小さいため，Phase 3 は 4 並列で実行した．

## 全 36 モデルの再構成誤差

![Figure 3（左）Random bits の再現](../outputs/ex006_random_bits_figure3/figure3/figure3_left_random_bits.png)

横軸は BSC のビット反転確率 $` \varepsilon `$，縦軸は 100 bit 平均のハミング率である．実線とマーカーが再現（3 seed の平均），帯が平均 ± 標本標準偏差（ddof = 1），破線が論文の値である．

| $` \varepsilon `$ | NECST 平均 ± SD | 論文 | 差 | VAE+LDPC 平均 ± SD | 論文 | 差 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.0 | 0.2883 ± 0.0009 | 0.291 | −0.0027 | 0.4976 ± 0.0021 | 0.352 | +0.1456 |
| 0.1 | 0.3439 ± 0.0011 | 0.357 | −0.0131 | 0.4986 ± 0.0012 | 0.375 | +0.1236 |
| 0.2 | 0.3892 ± 0.0021 | 0.407 | −0.0178 | 0.4990 ± 0.0009 | 0.411 | +0.0880 |
| 0.3 | 0.4319 ± 0.0004 | 0.456 | −0.0241 | 0.4983 ± 0.0006 | 0.442 | +0.0563 |
| 0.4 | 0.4809 ± 0.0118 | 0.500 | −0.0191 | 0.4997 ± 0.0011 | 0.470 | +0.0297 |
| 0.5 | 0.5000 ± 0.0013 | 0.498 | +0.0020 | 0.4991 ± 0.0003 | 0.502 | −0.0029 |

seed ごとの値は `figure3/eval_by_seed.csv`，平均と標準偏差は `figure3/eval_mean_std.csv`，論文値は `figure3/paper_values.csv` にある．NECST の $` \varepsilon = 0.4 `$ の標準偏差が大きいのは，seed 1 が 0.4945 と他の 2 seed（0.4746，0.4736）より悪いためである．補助指標の BCE（ビット平均）は，NECST が $` \varepsilon = 0.0 `$ から順に 0.5586，0.6173，0.6533，0.6781，0.6900，0.6932，VAE+LDPC は全 $` \varepsilon `$ で 0.6932 から 0.6933 であった．

$` \varepsilon = 0.5 `$ では BSC の通信路容量が 0 であり，両手法とも 0.500 と 0.499 で，情報が届かない場合の期待値 0.5 と一致した．NECST の $` \varepsilon = 0.5 `$ のエンコーダは，周辺化後の確率が入力によらず 0.5 となる．

### 手法間の優劣

| $` \varepsilon `$ | 再現の差（NECST − VAE+LDPC） | seed 対の差の SD | 再現で優位 | 論文の差 | 論文で優位 | 順位の一致 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.0 | −0.2092 | 0.0017 | NECST（3 seed すべて） | −0.061 | NECST | 一致 |
| 0.1 | −0.1547 | 0.0009 | NECST（3 seed すべて） | −0.018 | NECST | 一致 |
| 0.2 | −0.1098 | 0.0030 | NECST（3 seed すべて） | −0.004 | NECST | 一致 |
| 0.3 | −0.0664 | 0.0004 | NECST（3 seed すべて） | +0.014 | VAE+LDPC | 不一致 |
| 0.4 | −0.0188 | 0.0116 | NECST（3 seed すべて） | +0.030 | VAE+LDPC | 不一致 |
| 0.5 | +0.0009 | 0.0012 | 差は評価の揺らぎ程度 | −0.004 | ほぼ同等 | 同等 |

`figure3/method_gap.csv` に同じ表がある．$` \varepsilon = 0.0 `$ から 0.2 で NECST が優位という順位は論文と一致したが，差の大きさは論文の 3〜27 倍である．$` \varepsilon = 0.3, 0.4 `$ で VAE+LDPC が優位という論文の傾向は再現されなかった．

### 評価乱数による変動

主評価の評価 seed は 1000 であり，学習 seed（0，1，2）およびデータ生成 seed（1234）と分けた．同じ最良チェックポイントを評価 seed 1000〜1004 で 5 回評価したときの標本標準偏差は，条件ごとの平均で 0.0005〜0.0013 であった（`figure3/eval_sampling_variation.csv`）．学習 seed 間の標準偏差は NECST の $` \varepsilon = 0.4 `$（0.0118）を除いて 0.0003〜0.0021 であり，評価サンプリングの揺らぎと同程度である．したがって，この 1 条件を除けば seed 間の差の多くは評価時のサンプリングで説明できる大きさである．VAE+LDPC の $` \varepsilon = 0.5 `$ は 5 つの評価 seed で値が完全に同じであった．これはエンコーダもデコーダも入力によらない出力となり，さらに受信語が送信語と独立になるためである．評価 seed を変えた結果は学習 seed の独立試行として集計していない．

## 学習曲線

![検証 BCE の学習曲線](../outputs/ex006_random_bits_figure3/figure3/learning_curves_val_bce.png)

横軸は epoch，縦軸は検証 1,000 サンプルのビット平均 BCE である．線は 3 seed の平均，帯は標準偏差，点線は $` \ln 2 `$（入力について何も知らない場合の値）である．NECST の $` \varepsilon = 0.0 `$ は epoch 40〜46 で検証 BCE が最小（約 0.557）となった後に増え続け，epoch 200 では 0.75 と $` \ln 2 `$ を上回る．このとき学習 BCE は 0.266 まで下がっており，5,000 サンプルの学習データへの過学習である．チェックポイントは検証 BCE 最小の epoch を使うため，テストのハミング率はこの過学習の影響を受けていない．$` \varepsilon \ge 0.1 `$ の NECST は epoch 200 まで緩やかに改善し，最良 epoch は多くが 120〜200 であった．VAE+LDPC は全 $` \varepsilon `$ で epoch 1 から $` \ln 2 `$ に張り付き，最良 epoch は 1〜135 と散らばった．検証 BCE の最小値と最終値の差は 0.0003 未満であり，最良 epoch の違いに意味はない．36 モデルとも損失は有限で，発散はなかった（`figure3/learning_stability.csv`）．

## ビット列の復元

![ビット列の復元比較](../outputs/ex006_random_bits_figure3/figure3/bit_reconstructions.png)

テスト集合の先頭 8 サンプル（index 0〜7）を，手法の成績を見ずに選んだ．各パネルの最上行が入力，その下が seed 0 の NECST の $` \varepsilon = 0.0 `$ から 0.5，さらに下が VAE+LDPC の $` \varepsilon = 0.0 `$ から 0.5 である．黒が正しい 1，白が正しい 0，濃い赤が誤った 1，薄い赤が誤った 0 であり，括弧内は誤りビット数である（`figure3/bit_reconstructions_errors.csv`）．NECST は $` \varepsilon = 0.0 `$ で 23〜38 bit の誤りであり，$` \varepsilon `$ が増えるほど誤りが増える．VAE+LDPC の復元は $` \varepsilon `$ によらずほぼ同じ列となり，誤りは 38〜54 bit である．これは，デコーダが受信ビットにほとんど依存しない出力を返していることと整合する．

## LDPC の復号性能

![LDPC の復号性能](../outputs/ex006_random_bits_figure3/figure3/ldpc_performance.png)

| $` \varepsilon `$ | 送信ビットの反転率 | 検査方程式の未成立率 | 復号後の情報ビット誤り率 | 平均反復回数 |
| :---: | :---: | :---: | :---: | :---: |
| 0.0 | 0.000 | 0.000 | 0.000 | 0.0 |
| 0.1 | 0.103 | 0.682 | 0.086 | 35.6 |
| 0.2 | 0.200 | 0.998 | 0.199 | 49.9 |
| 0.3 | 0.298 | 1.000 | 0.298 | 50.0 |
| 0.4 | 0.399 | 1.000 | 0.398 | 50.0 |
| 0.5 | 0.499 | 1.000 | 0.501 | 50.0 |

符号長 50 のレート 1/2 符号は，$` \varepsilon = 0.1 `$ でもブロックの 68.2% で検査方程式が成立せず，情報ビット誤り率は 0.086 と反転率 0.103 からわずかに下がるだけであった．$` \varepsilon \ge 0.2 `$ ではほぼすべてのブロックが 50 反復で停止し，情報ビット誤り率は反転率とほぼ等しい．レート 1/2 の BSC の通信路容量が 1/2 を下回るのは $` \varepsilon > 0.110 `$ であるため，$` \varepsilon \ge 0.2 `$ での復号失敗は符号長によらず避けられない．検査未成立のブロックも除外せずに評価した．LDPC の統計は 3 seed で完全に同じ値となった（`figure3/ldpc_mean_std.csv`）．BSC の反転パターンは評価 seed だけで決まり，線形符号の BSC 上の BP 復号は送信符号語によらず誤りパターンだけで結果が決まるためである．

## 時間と計算資源

| 項目 | 値 |
| :--- | :--- |
| 学習時間の合計（36 モデル） | 4,558.1 秒（1 時間 15 分 58 秒） |
| テスト評価の合計 | 24.5 秒 |
| Phase 1 の壁時計 | 7 秒 |
| Phase 2 の壁時計（2 モデル，逐次） | 2 分 34 秒 |
| Phase 3 の壁時計（34 モデル，4 並列） | 19 分 15 秒 |
| Phase 4 の再評価 | 15 秒，不一致 0 |
| NECST の 1 モデルの学習時間 | 平均 122.3 秒（逐次 73.8 秒，4 並列時 最大 128.3 秒） |
| VAE+LDPC の 1 モデルの学習時間 | 平均 130.9 秒（逐次 78.8 秒，4 並列時 最大 143.2 秒） |
| ピーク VRAM（割り当て / 予約） | 77 MB / 100 MB |
| プロセスのピーク RSS | 1.23 GB |
| GPU | NVIDIA GeForce RTX 3090 |

4 並列では 1 モデルあたりの時間が逐次の約 1.7 倍となったが，壁時計は逐次の見積もり 43 分に対して 19 分であった．モデルごとの時間，最良 epoch，資源は `figure3/timing_resources.csv` と `figure3/timing_totals.json` にある．

## 考察

### NECST は論文とよく一致した

NECST の 3 seed 平均は 6 条件すべてで論文値から 0.025 以内であり，$` \varepsilon = 0.0 `$ と 0.5 では 0.003 以内であった．$` \varepsilon = 0.1 `$ から 0.4 では再現値が論文値より 0.013〜0.024 低い．論文のチェックポイント選択が検証の先頭 1 バッチの損失であることや，学習データのシャッフル方法の違いが寄与している可能性があるが，本実験ではその切り分けをしていない．

参考として，学習を伴わない解析的な値を `figure3/theoretical_reference.csv` に示す．100 bit の Bern(0.5) 源を 50 回の BSC 使用で送るときの Shannon 限界は，$` 100 (1 - H(D)) \le 50 (1 - H(\varepsilon)) `$ を満たす最小の $` D `$ であり，$` \varepsilon = 0.0 `$ から順に 0.110，0.206，0.284，0.358，0.429，0.500 である．ここで $` H `$ は 2 値エントロピーである．一方，100 bit のうち 50 bit をそのまま送り残りを推測する符号化なしの方式は $` 0.25 + 0.5 \varepsilon `$ であり，0.25，0.30，0.35，0.40，0.45，0.50 となる．再現した NECST と論文の NECST はともに，全 $` \varepsilon < 0.5 `$ でこの符号化なしの方式より誤りが大きい．圧縮できない Random bits では，NECST が学習した符号が単純な方式に及ばないことを示している．

### VAE+LDPC の崩壊は B.3 の目的関数の性質である

VAE の損失は，再構成の交差エントロピーの和と，周辺化後の潜在ビット分布 $` q_{\mathrm{noisy}}(\mathbf{y} \mid \mathbf{x}) `$ と一様事前分布 $` p(\mathbf{y}) `$ の KL の和である．Random bits は $` \mathbf{x} `$ が 100 bit の一様分布であり，エントロピーは $` H(\mathbf{x}) = 100 \ln 2 `$ nats である．任意のデコーダについて再構成項の期待値は $` H(\mathbf{x} \mid \mathbf{y}) = 100 \ln 2 - I(\mathbf{x}; \mathbf{y}) `$ 以上であり，KL 項の期待値は $` I(\mathbf{x}; \mathbf{y}) `$ 以上である．ここで $` I(\mathbf{x}; \mathbf{y}) `$ は入力と受信潜在ビットの相互情報量である．したがって

```math
\mathbb{E}\left[ -\log p(\mathbf{x} \mid \mathbf{y}) \right] + \mathbb{E}\left[ \mathrm{KL}\left( q_{\mathrm{noisy}}(\mathbf{y} \mid \mathbf{x}) \,\|\, p(\mathbf{y}) \right) \right] \ge 100 \ln 2
```

が成り立ち，下限 $` 100 \ln 2 \approx 69.31 `$ は潜在ビットが入力の情報を運ばない解で達成される．潜在ビットを使う解は理想的でも同点であり，有限の表現力と確率的な最適化のもとでは KL の分だけ不利になる．実測でも VAE の学習損失は 69.31 に収束し，最良チェックポイントのエンコーダのビット確率は 0.5 からの偏りが平均 0.0001〜0.022，KL はビットあたり $` 10^{-9} `$〜$` 1.6 \times 10^{-3} `$ nats であった（`figure3/latent_diagnostics.csv`）．NECST の偏りは 0.36〜0.49 であり，潜在ビットを使っている．NECST の目的関数には KL 項がないため，この下限の制約を受けない．Binary MNIST（ex003）と Binary Omniglot（ex005）で同じ VAE が機能したのは，画像が圧縮可能であり，相互情報量の分だけ再構成項を KL 以上に下げられるためと考えられる．

以上から，VAE+LDPC の結果は実装不具合ではなく，B.3 の記述どおりの目的関数を圧縮できない源に適用した帰結と判断した．$` \varepsilon = 0 `$ で 0.352 という論文の VAE+LDPC の値は，潜在ビットが入力の情報を運んでいることを意味する．公式実装に VAE は含まれておらず，論文がどのような目的関数の重み付けや学習手順で VAE を学習したかは確認できない．

### 論文との性能関係の一致度

| 観点 | 論文 | 再現 | 判定 |
| :--- | :--- | :--- | :--- |
| NECST の値 | 0.291〜0.500 | 0.288〜0.500，差は 0.025 以内 | 一致 |
| VAE+LDPC の値 | 0.352〜0.502 | 全 $` \varepsilon `$ で 0.498〜0.500 | 不一致（$` \varepsilon \le 0.4 `$） |
| $` \varepsilon = 0.0 \sim 0.2 `$ で NECST が優位 | 差 0.004〜0.061 | 差 0.110〜0.209，3 seed すべて | 順位は一致，差の大きさは不一致 |
| $` \varepsilon = 0.3, 0.4 `$ で VAE+LDPC が優位 | 差 0.014，0.030 | NECST が優位（差 0.066，0.019） | 不一致 |
| $` \varepsilon = 0.5 `$ で両者がほぼ 0.5 | 0.498，0.502 | 0.500，0.499 | 一致 |

論文の「Random bits では統計的構造を利用できないため NECST の優位が小さい」という主張のうち，NECST 側の値は再現できた．VAE+LDPC 側は再現できず，差の主因は VAE が潜在符号を使わない解に収束したことである．仮に VAE が潜在符号を使えたとしても，符号長 50 の LDPC は $` \varepsilon \ge 0.2 `$ で情報ビット誤り率を反転率以下に下げられないことを本実験で確認した．

## 出力

| 種類 | パス |
| :--- | :--- |
| プログラム | `programs/ex006_random_bits_figure3/`（`data.py`，`verify_dataset.py`，`model.py`，`ldpc.py`，`train.py`，`visualize_results.py`，`correspondence.md`） |
| 単体テスト | `tests/test_random_bits_figure3.py` |
| データと LDPC 符号 | `datasets/ex006_random_bits_figure3/{random,official,ldpc}/` |
| データの検証 | `outputs/ex006_random_bits_figure3/dataset/dataset_check.json` |
| 仕様対応表 | `outputs/ex006_random_bits_figure3/condition_mapping.csv` |
| 各モデル | `outputs/ex006_random_bits_figure3/{NECST,VAE_LDPC}/eps{ε}/{seed}/` |
| 進捗 | `outputs/ex006_random_bits_figure3/train_status.txt`，`train_progress.log`，各 run の `progress.jsonl`，`phase3_stdout.log`，`phase4_stdout.log` |
| Phase 1，Phase 2 | `outputs/ex006_random_bits_figure3/phase1_smoke/`，`phase2/` |
| 評価結果 CSV | `figure3/eval_by_seed.csv`，`eval_mean_std.csv`，`method_gap.csv`，`paper_values.csv`，`eval_sampling_variation.csv` |
| LDPC の集計 | `figure3/ldpc_by_seed.csv`，`ldpc_mean_std.csv` |
| 診断 | `figure3/learning_stability.csv`，`latent_diagnostics.csv`，`theoretical_reference.csv` |
| 時間と資源 | `figure3/timing_resources.csv`，`timing_totals.json`，`phase2/remaining_estimate.json` |
| 図（PNG） | `figure3/figure3_left_random_bits.png`，`learning_curves_val_bce.png`，`bit_reconstructions.png`，`ldpc_performance.png`，`phase2/learning_curves_eps0.1_seed0.png` |
| 再評価の照合 | `outputs/ex006_random_bits_figure3/reeval_check.json` |

`visualize_result.ipynb` に ex006 のセルを追加し，ノートブック全体を実行した．この実行で ex001〜ex005 の集計 CSV と PNG（および `outputs/ex004_omniglot_decode_time/environment.json`）が保存済みの結果から再生成されたが，各実験の重み，ログ，テスト指標のファイルは変更されていない．

## 残った論点と次の候補

- VAE+LDPC の事後分布の崩壊は，B.3 の目的関数を Random bits に適用した場合の理論的な帰結であると判断した．論文の VAE+LDPC の値を得るには，KL 項の重みや学習手順に論文に書かれていない要素があった可能性がある．公式実装に VAE がないため，著者への確認や論文の他の記述の再確認が候補である．ただし，KL 重みの変更は論文の仕様からの逸脱となるため，実施する場合は追加実験として明示する必要がある．
- NECST の $` \varepsilon = 0.1 `$ から 0.4 の値は論文より 0.013〜0.024 低い．公式と同じ「検証の先頭 1 バッチによるチェックポイント選択」や「バッチ単位のシャッフル」に揃えた場合に差が縮むかは未検証である．
- NECST の $` \varepsilon = 0.0 `$ は epoch 40 前後から強く過学習する．最終 epoch の重みで評価した場合のハミング率は計算していない．論文がどのチェックポイントを報告したかによって値が変わりうる．
- NECST の $` \varepsilon = 0.4 `$，seed 1 は他の seed より約 0.02 悪く，エンコーダのビット確率がほぼ決定的（偏り 0.49）であった．seed を増やした場合の分布は未確認である．
- 再現した NECST は，全 $` \varepsilon < 0.5 `$ で「50 bit をそのまま送る」符号化なしの方式（解析値）より誤りが大きい．これは論文値にも当てはまる．本実験の範囲外であるが，Random bits の結果の解釈に関わる論点である．
- 符号長 50 の LDPC 符号は採用規則により seed 20 となった．seed 1（4-cycle が残る）を使った場合の比較は行っていないが，VAE が崩壊しているため Figure 3 の値には影響しない．
