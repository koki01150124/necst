# NECST 再現実装

本リポジトリは，Choi et al., ICML 2019 "Neural Joint Source-Channel Coding"（NECST）の PyTorch による再現実装である．論文は `reference/2019_Choi_NECST_ICML.pdf` に置いている．

## 概要

Neural Error Correcting and Source Trimming (NECST) は，有限長のジョイント・ソース・チャネル符号化を，離散潜在変数をもつオートエンコーダとして学習する手法である．学習時に二元対称通信路 (Binary Symmetric Channel，BSC) のビット反転ノイズを潜在符号へ加えることで，圧縮と誤り訂正を同時に最適化する．BSC のビット反転確率は $` \varepsilon `$ で表す．離散潜在変数の勾配推定には Variational Inference for Monte Carlo Objectives (VIMCO) をサンプル数 $` K = 5 `$ で用いる．本リポジトリでは，論文の Figure 2，Figure 3（左・右），Figure 4 を実験 ex001 から ex008 として再現している．

## 実験一覧

| 実験 | 再現対象 | 内容 | レポート |
| :--- | :--- | :--- | :--- |
| ex001 | Figure 2 | CIFAR-10，SVHN，CelebA における NECST と WebP + 理想チャネル符号のビット効率比較 | `.reports/report_001.md`，`.reports/report_008.md`〜`.reports/report_019.md` |
| ex002 | Figure 3 右 | Omniglot デコーダと LDPC の復号時間（初期版） | `.reports/report_002.md` |
| ex003 | Figure 3 左 | Binary MNIST における NECST（100 bit）と VAE+LDPC の比較 | `.reports/report_020.md`〜`.reports/report_023.md` |
| ex004 | Figure 3 右 | 200 bit 条件での未学習 NECST デコーダと LDPC の復号時間 | `.reports/report_024.md` |
| ex005 | Figure 3 左 | Binary Omniglot における NECST（200 bit）と VAE+LDPC の比較 | `.reports/report_026.md` |
| ex006 | Figure 3 左 | Random bits における NECST（50 bit）と VAE+LDPC の比較 | `.reports/report_027.md` |
| ex007 | Figure 3 右 | ex005 の学習済み NECST デコーダによる復号時間の再計測 | `.reports/report_028.md` |
| ex008 | Figure 4 | Binary MNIST の潜在空間における 1 bit ずつの補間 | `.reports/report_029.md` |

ここで，VAE+LDPC は離散変分オートエンコーダ (Variational Autoencoder，VAE) の潜在符号をレート 1/2 の低密度パリティ検査 (Low-Density Parity-Check，LDPC) 符号で符号化して送る比較手法である．各実験の論文・公式実装との対応は，各実験ディレクトリの `correspondence.md` にまとめている．

## 再現結果

以下の図はいずれも `outputs/` 以下に保存された再現実装の結果である．破線は原著論文の図から読み取った値，実線は本リポジトリの再現値を表す．各図の実験条件と考察は，実験一覧の表に示したレポートに記載している．

### Figure 2: WebP + 理想チャネル符号とのビット効率比較（ex001）

縦軸は，NECST と同じ歪みを達成するために WebP + 理想チャネル符号が NECST より余分に必要とするビット数であり，横軸は BSC のビット反転確率 $` \varepsilon `$ である．再現値は CIFAR-10 のみで，seed 間の平均と標準偏差を示す．CelebA と SVHN は論文の値のみを表示している．

![Figure 2 の再現](outputs/ex001_rgb_webp_necst/figure2_overlay_all.png)

### Figure 3 左: 再構成誤差（ex003，ex005，ex006）

横軸は $` \varepsilon `$，縦軸は再構成誤差（ハミング率）である．NECST と VAE+LDPC を，Binary MNIST（100 bit），Binary Omniglot（200 bit），Random bits（100 bit の入力を 50 bit で送信）の 3 条件で比較している．Random bits の VAE+LDPC は，再現値がすべての $` \varepsilon `$ でおよそ 0.5 となり，論文の値と一致していない．

| Binary MNIST | Binary Omniglot | Random bits |
| :---: | :---: | :---: |
| ![Binary MNIST](outputs/ex003_binary_mnist_figure3/figure3/figure3_left.png) | ![Binary Omniglot](outputs/ex005_binary_omniglot_figure3/figure3/figure3_left_omniglot.png) | ![Random bits](outputs/ex006_random_bits_figure3/figure3/figure3_left_random_bits.png) |

### Figure 3 右: 復号時間（ex007）

送信長 200 bit の Omniglot 条件において，LDPC の確率伝播復号と，ex005 で学習した NECST デコーダの CPU，GPU での復号時間（batch 100）を比較している．縦軸は対数軸の復号時間である．未学習デコーダによる計測（ex004）の図は `outputs/ex004_omniglot_decode_time/figure3_right_vs_paper.png` にある．

![Figure 3 右の再現](outputs/ex007_omniglot_decode_time_trained/figures/figure3_right_vs_paper.png)

### Figure 4: 潜在空間の補間（ex008）

Binary MNIST で学習した NECST（100 bit，$` \varepsilon = 0.1 `$）において，開始画像と終了画像の潜在符号の間で異なるビットを 1 bit ずつ反転したときの復号画像である．

![Figure 4 (a) 6 から 3 への補間](outputs/ex008_mnist_latent_interpolation/figures/figure4a_6to3.png)

![Figure 4 (b) 8 から 4 への補間](outputs/ex008_mnist_latent_interpolation/figures/figure4b_8to4.png)

## ディレクトリ構成

```text
./
├── programs/            # 実験プログラム（ex001〜ex008）
├── tests/               # pytest によるテスト
├── third_party/         # Neal の LDPC C 実装，公式 TensorFlow 実装（参照用）
├── reference/           # 原著論文
├── datasets/            # データセット（Git 管理外）
├── outputs/             # 学習結果，計測結果，図
├── .reports/            # 実験ごとのレポート
├── .orders/             # 作業指示
├── .ai/                 # AI コーディング用キット（サブモジュール）
├── document.md          # プログラムの依存関係と実行方法の詳細
├── visualize_result.ipynb
└── requirements_pytorch.txt
```

## セットアップ

サブモジュールを含めてクローンした後，`uv` で Python 3.11 の仮想環境を構築する．

```bash
git submodule update --init --recursive
uv venv .venv_pytorch --python 3.11
uv pip install --python .venv_pytorch/bin/python -r requirements_pytorch.txt
.venv_pytorch/bin/python -c "import torch; print(torch.cuda.is_available(), torch.__version__)"
```

LDPC を用いる実験（ex002〜ex007）では，Neal の LDPC 実装をビルドする．公式 TensorFlow 実装は参照用であり，実行には不要である．

```bash
git clone --depth 1 https://github.com/radfordneal/LDPC-codes.git third_party/LDPC-codes
make -C third_party/LDPC-codes -j
```

## 実行例

学習スクリプトは段階的な実行（スモークテスト，単一条件，全条件，再評価）に対応しており，完了済みの条件は飛ばして再開できる．以下は代表的なコマンドであり，全実験のオプションは `document.md` に記載している．

```bash
# ex001: CIFAR-10 の学習，WebP 比較，可視化
.venv_pytorch/bin/python programs/ex001_rgb_webp_necst/train.py --datasets cifar10 --sequential
.venv_pytorch/bin/python programs/ex001_rgb_webp_necst/webp_baseline.py
.venv_pytorch/bin/python programs/ex001_rgb_webp_necst/visualize_results.py

# ex003: Binary MNIST の全条件（ε 6 点 × seed 3 × 2 手法）と可視化
.venv_pytorch/bin/python programs/ex003_binary_mnist_figure3/train.py --full
.venv_pytorch/bin/python programs/ex003_binary_mnist_figure3/visualize_results.py

# ex005: Binary Omniglot のデータ検証，全 36 モデルの学習，可視化
.venv_pytorch/bin/python programs/ex005_binary_omniglot_figure3/verify_dataset.py
.venv_pytorch/bin/python -u programs/ex005_binary_omniglot_figure3/train.py --full
.venv_pytorch/bin/python programs/ex005_binary_omniglot_figure3/visualize_results.py

# ex007: 学習済みデコーダによる復号時間の計測と集計
.venv_pytorch/bin/python -u programs/ex007_omniglot_decode_time_trained/benchmark.py --phase 2
.venv_pytorch/bin/python programs/ex007_omniglot_decode_time_trained/visualize_results.py

# ex008: 潜在空間の補間
.venv_pytorch/bin/python programs/ex008_mnist_latent_interpolation/interpolate.py
.venv_pytorch/bin/python programs/ex008_mnist_latent_interpolation/visualize_results.py
```

結果は `outputs/{実験名}/` 以下に，手法，$` \varepsilon `$，seed ごとのディレクトリとして保存される．

## テスト

```bash
.venv_pytorch/bin/python -m pytest tests/ -v
```

## 注意事項

- `datasets/`，`third_party/` 以下のクローン，モデルの重み（`*.pth` 等），ログ（`*.log`）は Git 管理の対象外である．`outputs/` は Git で管理するが，`outputs/` 内のモデルの重みとログは含まれない．
- `.ai/ai-agent/` を実行する場合はプロジェクトルートに `tokens.json`（Gemini API キー）が必要である．実験の学習と計測には不要である．
- プログラム間の依存関係，各出力ファイルの内容，実験条件の詳細は `document.md` を参照する．
