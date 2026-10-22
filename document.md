# NECST 再現実装プロジェクト

Choi et al., ICML 2019 "Neural Joint Source-Channel Coding"（NECST）の PyTorch 再実装である．

## 概要

NECSTは，有限ビット長のジョイント・ソース・チャネル符号化を，離散潜在変数付きオートエンコーダとして学習する手法である．学習時に Binary Symmetric Channel (BSC) のビット反転ノイズを潜在符号へ注入し，圧縮と誤り訂正を同時に最適化する．離散潜在変数の勾配推定には VIMCO（K=5）を用いる．本リポジトリの主実験（ex001）は論文 Figure 2（WebP + 理想チャネル符号とのビット効率比較）の再現である．

## ディレクトリ構成

```text
./
├── .ai/                          # AIコーディング用キット・エージェント
├── .orders/                      # 作業指示
├── .reports/                     # 実行レポート
├── programs/
│   ├── ex001_rgb_webp_necst/     # Figure 2: CIFAR/SVHN/CelebA + WebP比較
│   │   ├── data.py
│   │   ├── model.py
│   │   ├── train.py
│   │   ├── webp_baseline.py
│   │   ├── visualize_results.py
│   │   ├── diagnose_reconstruction.py
│   │   ├── diagnose_objective.py
│   │   ├── diagnose_val_spike.py
│   │   ├── run_experiment_b.py
│   │   ├── run_experiment_c.py
│   │   ├── run_experiment_bc.py
│   │   └── correspondence.md
│   ├── ex002_omniglot_decode_timing/ # デコード時間比較（Figure 3 右）
│   │   ├── model.py
│   │   ├── ldpc_setup.py
│   │   ├── benchmark.py
│   │   └── visualize_results.py
│   ├── ex003_binary_mnist_figure3/   # Figure 3 左: Binary MNIST
│   │   ├── data.py
│   │   ├── model.py
│   │   ├── ldpc.py
│   │   ├── diagnose_ldpc.py
│   │   ├── train.py
│   │   ├── visualize_results.py
│   │   └── correspondence.md
│   ├── ex004_omniglot_decode_time/   # Figure 3 右: 200 bit の復号時間
│   │   ├── ldpc_time.c
│   │   ├── ldpc_bench.py
│   │   ├── model.py
│   │   ├── benchmark.py
│   │   └── visualize_results.py
│   ├── ex005_binary_omniglot_figure3/ # Figure 3 左: Binary Omniglot
│   │   ├── data.py
│   │   ├── verify_dataset.py
│   │   ├── model.py
│   │   ├── ldpc.py
│   │   ├── train.py
│   │   ├── visualize_results.py
│   │   └── correspondence.md
│   ├── ex006_random_bits_figure3/    # Figure 3 左: Random bits
│   │   ├── data.py
│   │   ├── verify_dataset.py
│   │   ├── model.py
│   │   ├── ldpc.py
│   │   ├── train.py
│   │   ├── visualize_results.py
│   │   └── correspondence.md
│   ├── ex007_omniglot_decode_time_trained/ # Figure 3 右: 学習済みデコーダの復号時間
│   │   ├── model.py
│   │   ├── benchmark.py
│   │   ├── visualize_results.py
│   │   └── correspondence.md
│   └── ex008_mnist_latent_interpolation/   # Figure 4: 潜在空間の補間
│       ├── data.py
│       ├── model.py
│       ├── interpolate.py
│       ├── visualize_results.py
│       └── correspondence.md
├── third_party/
│   ├── LDPC-codes/               # Radford Neal LDPC C 実装
│   └── necst_official/           # 公式 TF 実装（参照用クローン）
├── datasets/
├── outputs/
├── tests/
├── visualize_result.ipynb
├── requirements_pytorch.txt
└── .venv_pytorch/
```

## 環境構築

```bash
uv venv .venv_pytorch --python 3.11
uv pip install --python .venv_pytorch/bin/python -r requirements_pytorch.txt
.venv_pytorch/bin/python -m ipykernel install --user --name=venv_pytorch --display-name='Python (.venv_pytorch)'
```

GPU（CUDA）が利用可能であることを確認する．

```bash
.venv_pytorch/bin/python -c "import torch; print(torch.cuda.is_available(), torch.__version__)"
```

注意: プロジェクトルートに `tokens.json` が無い場合，`.ai/ai-agent/` の実行には Gemini API キーが必要である．本実験の学習自体には不要である．

## プログラムの依存関係

### ex001（Figure 2）

```text
train.py
  ├── data.load_dataloader / load_test_dataloader
  ├── model.NECST / load_model
  └── machine_learning_utils (set_seed, ResultLogger)

webp_baseline.py
  ├── 学習済み NECST の歪み d を計測
  ├── WebP で同歪みに必要なペイロードビット f(d) を探索
  └── 理想チャネル符号ビット = f(d) / C, C=1-H_b(ε)

visualize_results.py
  └── outputs 集計 → Figure 2 形式の折れ線

visualize_result.ipynb
  └── 完了ランのテスト歪みを seed 間 mean±std で描画し outputs に保存
```

### ex002（デコード時間）

```text
benchmark.py
  ├── model.load_omniglot_decoder
  └── ldpc_setup.run_ldpc_decode → third_party/LDPC-codes/decode
```

### ex004（200 bit の復号時間）

```text
benchmark.py
  ├── model.load_model → ex003 model.BinaryDecoder（読み取りのみ）
  └── ldpc_bench
        ├── ex003 ldpc.py（読み取りのみ）で符号の生成と符号化
        └── ldpc_time.c + Neal の dec.c など → 復号器の呼び出しだけを計測

visualize_results.py
  └── timing.json の集計 → CSV と PNG
```

### ex005（Binary Omniglot の Figure 3 左）

```text
train.py
  ├── data.load_dataloader / load_test_dataloader（chardata.mat → 公式分割 → round 二値化）
  ├── model.load_model → ex003 model.BinaryJSCC（読み取りのみ）
  ├── ldpc → ex003 ldpc.py（読み取りのみ）と ex004 の 200 bit 符号（SHA-256 照合のみ）
  └── machine_learning_utils (set_seed)

verify_dataset.py
  └── data.py と公式変換スクリプトの h5 を照合 → dataset_verification.json

visualize_results.py
  └── 各 run の test_metrics.json，log.json，timing.json の集計 → CSV と PNG
```

### ex006（Random bits の Figure 3 左）

```text
train.py
  ├── data.load_dataloader / load_test_dataloader（公式 gen_random_bits.py と同じ seed 1234 の 100 bit 列）
  ├── model.load_model → RandomBitsJSCC（ex003 model.BinaryJSCC を継承し，入力次元だけ 100）
  ├── ldpc.prepare_code / ldpc_roundtrip → ex003 ldpc.py（読み取りのみ）と新規の 50 bit 符号
  └── machine_learning_utils (set_seed, ResultLogger)

verify_dataset.py
  └── 公式 gen_random_bits.py を実行し，data.py の再生成と照合 → outputs/.../dataset/dataset_check.json

ldpc.py（単体実行）
  └── 符号 seed の走査，H・G の検証 → datasets/ex006_random_bits_figure3/ldpc/{seed_scan,code_check,code_fingerprint}.json

visualize_results.py
  └── 各 run の test_metrics.json，eval_sampling.json，log.json，timing.json，best_model.pth の集計 → CSV と PNG
```

### ex007（学習済みデコーダによる Figure 3 右）

```text
benchmark.py
  ├── model.load_all_decoders → ex005 の NECST/eps{ε}/{seed}/best_model.pth（読み取りのみ）と ex004 と同じ未学習デコーダ
  ├── model.ex004_benchmark（time_necst_cpu / time_necst_gpu / configure_runtime / environment，読み取りのみ）
  ├── model.ex004_ldpc_bench（run_harness，outputs/ex004_omniglot_decode_time/build/ldpc_time を再ビルドせずに使用）
  └── datasets/ex004_omniglot_decode_time/{ldpc,phase2/received}（ex004 の符号と受信語，読み取りのみ）

model.py（単体実行）
  └── 18 チェックポイントの構造・重み・CPU/GPU forward の検証 → outputs/.../checkpoint_check.json

visualize_results.py
  └── ex007 と ex004 の timing.json，論文の読み取り値 → figures/ の CSV と PNG
```

### ex008（Figure 4 の潜在空間の補間）

```text
interpolate.py
  ├── data.build_test_labels / select_pair（ex003 の data.py で amat を読み，torchvision MNIST テストとの対応でラベルを付ける）
  ├── model.load_model / encode_bits / decode_probs → ex003 model.BinaryJSCC と NECST/eps0.1/0/best_model.pth（読み取りのみ）
  └── flip_order / interpolation_path（最短 Hamming 経路）

visualize_results.py
  └── 各ペア・順序 seed の interpolation.npz と steps.csv → figures/ の PNG と CSV
```

## 実験の実行

### ex001: Figure 2（WebP + 理想チャネル符号）

| データセット | m | epochs | lr | アーキテクチャ |
| :--- | :---: | :---: | :---: | :--- |
| CIFAR-10 | 500 | 500 | 1e-3 | Conv+MaxPool（A.5） |
| SVHN | 500 | 500 | 1e-3 | strided Conv（A.4） |
| CelebA | 1000 | 500 | 1e-4 | 5×Conv ELU（A.6） |

```bash
# CIFAR-10 のみ（推奨: まずここから）
.venv_pytorch/bin/python programs/ex001_rgb_webp_necst/train.py --datasets cifar10 --sequential

# 全データセット
.venv_pytorch/bin/python programs/ex001_rgb_webp_necst/train.py --sequential

# WebP比較と可視化
.venv_pytorch/bin/python programs/ex001_rgb_webp_necst/webp_baseline.py
.venv_pytorch/bin/python programs/ex001_rgb_webp_necst/visualize_results.py
```

結果: `outputs/ex001_rgb_webp_necst/{cifar10,svhn,celeba}/noise{ε}_bits{m}_lr{lr}_bs100/{seed}/`

論文・公式実装との対応は `programs/ex001_rgb_webp_necst/correspondence.md` を参照する．

正規化だけを凍結した比較は `run_experiment_b.py`，エンコーダカーネルだけの L2 比較は `run_experiment_c.py`，その両方を同時に変える比較は `run_experiment_bc.py` である．結果は `outputs/ex001_rgb_webp_necst/compare_eps0_seed0/` の `bn_frozen/`，`l2_kernel_half/`，`bn_frozen_l2_kernel_half/` にあり，15 本の Baseline チェックポイントとは別ディレクトリである．検証曲線の変動の診断は `diagnose_val_spike.py` で，結果は `outputs/ex001_rgb_webp_necst/diagnostics/val_spike/` に保存する．既存のチェックポイントは読み取るだけで更新しない．

### ex002: Omniglot デコード時間（Figure 3 右）

```bash
git clone --depth 1 https://github.com/radfordneal/LDPC-codes.git third_party/LDPC-codes
make -C third_party/LDPC-codes -j
.venv_pytorch/bin/python programs/ex002_omniglot_decode_timing/benchmark.py
.venv_pytorch/bin/python programs/ex002_omniglot_decode_timing/visualize_results.py
```

### ex003: Binary MNIST（Figure 3 左）

Static Binarized MNIST 上で，符号長 100 の NECST と，潜在 50 bit をレート 1/2 LDPC で 100 bit にする離散 VAE を比較する．CIFAR-10 の畳み込み実装とは独立である．仕様の対応は `programs/ex003_binary_mnist_figure3/correspondence.md` にまとめた．

```bash
.venv_pytorch/bin/python -m pytest tests/test_binary_mnist_figure3.py tests/test_ldpc_channel.py -v
# Phase 1: ε=0.1，seed=0，2 epoch．全条件は走らない
.venv_pytorch/bin/python programs/ex003_binary_mnist_figure3/train.py
# ε=0.1，seed 0，1，2，NECST と VAE+LDPC，200 epoch．進捗は標準出力に出る
.venv_pytorch/bin/python -u programs/ex003_binary_mnist_figure3/train.py --eps01
# 残り ε=0.0，0.2，0.3，0.4，0.5．完了済みの ε=0.1 は再学習しない
.venv_pytorch/bin/python -u programs/ex003_binary_mnist_figure3/train.py --rest
# 承認後の全条件（ε 6 点 × seed 3 × 2 手法，200 epoch）
.venv_pytorch/bin/python programs/ex003_binary_mnist_figure3/train.py --full
.venv_pytorch/bin/python programs/ex003_binary_mnist_figure3/visualize_results.py
```

Phase 1 の結果は `outputs/ex003_binary_mnist_figure3/phase1/` に置く．全条件は `outputs/ex003_binary_mnist_figure3/{NECST,VAE_LDPC}/eps{ε}/{seed}/` に置く．ε = 0.1 の 200 epoch 集計は `outputs/ex003_binary_mnist_figure3/eps01/` に置く．ε = 0.0 から 0.5 の 6 条件をまとめた Figure 3（左），学習曲線，再構成，LDPC の集計表は `outputs/ex003_binary_mnist_figure3/figure3/` に置く．学習中の状態は `outputs/ex003_binary_mnist_figure3/train_status.txt`，失敗したモデルは `errors.jsonl` に記録する．ニューラルネットワークを通さない LDPC の検査は `programs/ex003_binary_mnist_figure3/diagnose_ldpc.py` で行い，結果は `outputs/ex003_binary_mnist_figure3/ldpc_verify/` に置く．

### ex004: Omniglot 条件の復号時間（Figure 3 右）

符号長 200 bit で，NECST デコーダ（200→500→500→784，バイアスなし，Leaky ReLU 0.2）の forward と，Neal の LDPC 確率伝播（n = 200，k = 100，最大 50 回）の復号時間を比べる．NECST の重みは未学習であり，結果は未学習モデルによるアーキテクチャの速度測定である．計測区間は復号の呼び出しだけで，初期化，ファイル入出力，プロセス起動，ホストとデバイスの転送（`NECST_GPU_TRANSFER` を除く）は含まない．

```bash
.venv_pytorch/bin/python -m pytest tests/test_omniglot_decode_time.py -v
# Phase 1: ex003 の 100 bit 符号と学習済みデコーダで計測方法を確かめる（正式結果ではない）
.venv_pytorch/bin/python -u programs/ex004_omniglot_decode_time/benchmark.py --phase 1
# Phase 2: 200 bit，ε 6 点，batch 1 と 100，10 runs
.venv_pytorch/bin/python -u programs/ex004_omniglot_decode_time/benchmark.py --phase 2
# 参考: 決定論的設定（CUBLAS_WORKSPACE_CONFIG あり）の GPU だけを *_DET として計測
.venv_pytorch/bin/python -u programs/ex004_omniglot_decode_time/benchmark.py --phase 2 --deterministic
.venv_pytorch/bin/python programs/ex004_omniglot_decode_time/visualize_results.py
```

計測は完了済みの条件を飛ばす．進捗は標準出力と `outputs/ex004_omniglot_decode_time/bench_status.txt`，`progress.log` に出る．各条件の結果は `outputs/ex004_omniglot_decode_time/{手法}/bs{batch}_eps{ε}/0/timing.json` に置く．集計は同じディレクトリの `runs.csv`，`summary.csv`，`speed_ratios.csv`，`ldpc_iterations.csv`，`condition_mapping.csv`，`environment.json` で，図は `figure3_right_batch100.png`，`figure3_right_batch1.png`，`figure3_right_vs_paper.png`，`batch_comparison.png`，`all_methods_batch{1,100}.png` である．Phase 1 は `phase1/` に置く．200 bit の LDPC 符号は `datasets/ex004_omniglot_decode_time/ldpc/` に生成する．

### ex005: Binary Omniglot（Figure 3 左）

Burda らの IWAE 版 `chardata.mat` を公式変換スクリプトと同じ分割（train 23,845 枚，valid は train の先頭 500 枚，test 8,070 枚）で読み，0.5 を境に丸めて二値化する．符号長 200 の NECST と，潜在 100 bit をレート 1/2 LDPC（ex004 の `n200_m100_s1`）で 200 bit にする離散 VAE を比べる．500 epoch，batch 100，Adam（学習率 0.001），VIMCO（K = 5），エンコーダ L2 0.001 である．仕様の対応は `programs/ex005_binary_omniglot_figure3/correspondence.md` にまとめた．データの読み込みには `h5py` を使う（`requirements_pytorch.txt` に記載）．

```bash
.venv_pytorch/bin/python -m pytest tests/test_binary_omniglot_figure3.py tests/test_random_bits_figure3.py tests/test_omniglot_decode_time_trained.py tests/test_mnist_latent_interpolation.py -v
# データの取得と検証（chardata.mat の SHA-256，公式 h5 との一致，重複，向き）
.venv_pytorch/bin/python programs/ex005_binary_omniglot_figure3/verify_dataset.py
# Phase 1: ε=0.1，seed=0，3 epoch のスモークテストと中断再開の確認（phase1_smoke/ に保存し，本学習には使わない）
.venv_pytorch/bin/python -u programs/ex005_binary_omniglot_figure3/train.py --smoke
# Phase 2: ε=0.1，seed=0 の NECST と VAE+LDPC を 500 epoch
.venv_pytorch/bin/python -u programs/ex005_binary_omniglot_figure3/train.py --phase2
# Phase 3: 全 36 モデル（完了済みは飛ばし，中断したモデルは last_checkpoint.pth から再開）
.venv_pytorch/bin/python -u programs/ex005_binary_omniglot_figure3/train.py --full
# Phase 4: 全モデルの best_model.pth を読み直してテスト値の再現を確かめる
.venv_pytorch/bin/python -u programs/ex005_binary_omniglot_figure3/train.py --reeval
.venv_pytorch/bin/python programs/ex005_binary_omniglot_figure3/visualize_results.py
```

各モデルは `outputs/ex005_binary_omniglot_figure3/{NECST,VAE_LDPC}/eps{ε}/{seed}/` に置く．学習中の状態は `outputs/ex005_binary_omniglot_figure3/train_status.txt`，時刻付きの進捗は `train_progress.log`，失敗したモデルは `errors.jsonl` に記録する．データ検証の結果は `dataset/`，Phase 2 の集計と残り時間の見積もりは `phase2/`，Figure 3（左）の再現図，学習曲線，再構成，LDPC の図と CSV は `figure3/` に置く．仕様の対応表の CSV は `condition_mapping.csv`，再評価の照合は `reeval_check.json` である．データは `datasets/ex005_binary_omniglot_figure3/` に置く．

### ex006: Random bits（Figure 3 左）

公式 `gen_random_bits.py` と同じく `np.random.seed(1234)` で 100 bit 列を Train 5,000，Validation 1,000，Test 1,000 だけ生成する．データ生成 seed（1234）は学習 seed（0，1，2）と独立で，全モデルが同じデータを使う．符号長 50 の NECST と，潜在 25 bit をレート 1/2 LDPC（新規の 25 × 50 符号，列重み 3，4-cycle 0）で 50 bit にする離散 VAE を比べる．200 epoch，batch 100，Adam（学習率 0.001），VIMCO（K = 5），エンコーダ L2 0.001 である．仕様の対応は `programs/ex006_random_bits_figure3/correspondence.md` にまとめた．

```bash
# データの生成と検証（公式スクリプトとの一致，ビット 1 の割合，重複，SHA-256，学習 seed 非依存）
.venv_pytorch/bin/python programs/ex006_random_bits_figure3/verify_dataset.py
# 50 bit LDPC 符号の生成と検証（seed 走査，階数，H G^T = 0，ε = 0 の完全復元）
.venv_pytorch/bin/python programs/ex006_random_bits_figure3/ldpc.py
# Phase 1: ε=0.1，seed=0，3 epoch のスモークテストと中断再開の確認（phase1_smoke/ に保存）
.venv_pytorch/bin/python -u programs/ex006_random_bits_figure3/train.py --smoke
# Phase 2: ε=0.1，seed=0 の NECST と VAE+LDPC を 200 epoch
.venv_pytorch/bin/python -u programs/ex006_random_bits_figure3/train.py --phase2
# Phase 3: 全 36 モデル（完了済みは飛ばす）．--workers で並列数を指定する
.venv_pytorch/bin/python -u programs/ex006_random_bits_figure3/train.py --full --workers 4
# Phase 4: 全モデルの best_model.pth を読み直してテスト値の再現を確かめる
.venv_pytorch/bin/python -u programs/ex006_random_bits_figure3/train.py --reeval
.venv_pytorch/bin/python programs/ex006_random_bits_figure3/visualize_results.py
```

各モデルは `outputs/ex006_random_bits_figure3/{NECST,VAE_LDPC}/eps{ε}/{seed}/` に置く．run ごとに `config.json`，`log.json`（epoch 0 からの学習・検証指標），`progress.jsonl`，`best_model.pth`，`last_checkpoint.pth`（Adam と乱数状態を含む），`test_metrics.json`，`eval_sampling.json`（評価 seed 1000〜1004 の再測定），`preview.npz`，`timing.json` を保存する．学習中の最新状態は `outputs/ex006_random_bits_figure3/train_status.txt`，時刻付きの各 epoch の 1 行は `train_progress.log`，失敗は `errors.jsonl` に記録する．データ検証は `dataset/`，Phase 2 の集計と時間の見積もりは `phase2/`，Figure 3（左）の再現図，学習曲線，ビット列の比較，LDPC の図と CSV は `figure3/` に置く．データと LDPC 符号は `datasets/ex006_random_bits_figure3/` に置く．

### ex007: 学習済み NECST デコーダの復号時間（Figure 3 右）

ex005 で学習した NECST（200 bit）の 18 モデルのデコーダと，ex004 と同じ未学習デコーダ，ex004 の LDPC（`n200_m100_s1`，最大 50 反復・早期停止）を，ex004 と同じ受信語・計測関数・設定（CPU 14 スレッド，`CUBLAS_WORKSPACE_CONFIG` なし）で測る．新たな学習は行わない．仕様の対応は `programs/ex007_omniglot_decode_time_trained/correspondence.md` にある．

```bash
# Phase 1: チェックポイント検証（別プロセス），LDPC の ex004 との照合，ε=0.1・seed 0 の短い計測（phase1/）
.venv_pytorch/bin/python -u programs/ex007_omniglot_decode_time_trained/benchmark.py --phase 1
# Phase 2: ε 6 点 × seed 3 × batch 1/100 × CPU/GPU と未学習，LDPC を各 10 回（完了済みは飛ばす）
.venv_pytorch/bin/python -u programs/ex007_omniglot_decode_time_trained/benchmark.py --phase 2
# Phase 3: 集計と図
.venv_pytorch/bin/python programs/ex007_omniglot_decode_time_trained/visualize_results.py
```

結果は `outputs/ex007_omniglot_decode_time_trained/{NECST_CPU,NECST_GPU,NECST_CPU_UNTRAINED,NECST_GPU_UNTRAINED,LDPC_EARLY50}/bs{batch}_eps{ε}/{seed}/timing.json` に，集計 CSV と図は `figures/` に，計測条件と環境は `phase2_conditions.json` に置く．進捗は `bench_status.txt`（最新 1 行）と `progress.log` に記録する．

### ex008: Figure 4（潜在空間の補間）

ex003 の Binary MNIST NECST（100 bit，200 epoch，ε = 0.1，seed 0）を再学習せずに使い，6 → 3 と 8 → 4 の補間を行う．開始・終了画像は各クラスでテスト集合の最初の画像，潜在ビットはエンコーダ確率の最頻値，開始と終了で異なるビットだけを順序 seed（0，1，2）のランダムな順で 1 bit ずつ反転し，デコーダの画素確率を表示する．仕様の対応は `programs/ex008_mnist_latent_interpolation/correspondence.md` にある．

```bash
.venv_pytorch/bin/python programs/ex008_mnist_latent_interpolation/interpolate.py
.venv_pytorch/bin/python programs/ex008_mnist_latent_interpolation/visualize_results.py
```

結果は `outputs/ex008_mnist_latent_interpolation/{6to3,8to4}/eps0.1_seed0/order{0,1,2}/`（`interpolation.npz`：入力画像，潜在ビット，反転順序，各ステップの潜在ビットと復号画像．`steps.csv`，`summary.json`），図は `figures/`，チェックポイントとラベル対応の検証は `checkpoint_check.json` と `label_check.json`，ログは `run.log` と `pytest.log` にある．テスト画像のラベル対応は `datasets/ex008_mnist_latent_interpolation/test_labels.npz` にキャッシュする．

## テスト

```bash
.venv_pytorch/bin/python -m pytest tests/test_necst_rgb.py tests/test_frozen_bn.py tests/test_l2_kernel.py tests/test_bn_frozen_l2.py tests/test_decode_timing.py tests/test_binary_mnist_figure3.py tests/test_ldpc_channel.py tests/test_omniglot_decode_time.py tests/test_binary_omniglot_figure3.py -v
```

## AIエージェントの推奨実行

実験レポート作成後，次の実験計画を検討する場合の例:

```bash
.ai/ai-agent/.venv_agent/bin/python .ai/ai-agent/cli.py --agent machine_learning --progress
.ai/ai-agent/.venv_agent/bin/python .ai/ai-agent/cli.py --agent documentation --progress
```
