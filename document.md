# NECST 再現実装プロジェクト

Choi et al., ICML 2019 "Neural Joint Source-Channel Coding"（NECST）の PyTorch 再実装である．

## 概要

NECSTは，有限ビット長のジョイント・ソース・チャネル符号化を，離散潜在変数付きオートエンコーダとして学習する手法である．学習時に Binary Symmetric Channel (BSC) のビット反転ノイズを潜在符号へ注入し，圧縮と誤り訂正を同時に最適化する．離散潜在変数の勾配推定には VIMCO（K=5）を用いる．

## ディレクトリ構成

```text
./
├── .ai/                          # AIコーディング用キット・エージェント
├── .orders/                      # 作業指示
├── .reports/                     # 実行レポート
├── programs/
│   ├── ex001_binary_mnist_necst/ # Binary MNIST + NECST（Figure 3 左）
│   │   ├── data.py
│   │   ├── model.py
│   │   ├── train.py
│   │   └── visualize_results.py
│   └── ex002_omniglot_decode_timing/ # デコード時間比較（Figure 3 右）
│       ├── model.py
│       ├── ldpc_setup.py
│       ├── benchmark.py
│       └── visualize_results.py
├── third_party/LDPC-codes/       # Radford Neal LDPC C 実装（git clone + make）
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

### LDPC C 実装（ex002 用）

```bash
git clone --depth 1 https://github.com/radfordneal/LDPC-codes.git third_party/LDPC-codes
make -C third_party/LDPC-codes -j
```

## プログラムの依存関係

### ex001（学習）

```text
train.py
  ├── data.load_dataloader / load_test_dataloader
  ├── model.NECST / load_model
  └── .ai/ai-dev-kit/src/machine_learning_utils.py
        ├── set_seed
        └── ResultLogger
```

### ex002（デコード時間）

```text
benchmark.py
  ├── model.load_omniglot_decoder  →  ex001.NECSTDecoder
  └── ldpc_setup.run_ldpc_decode   →  third_party/LDPC-codes/decode
```

## 実験の実行

### ex001: Binary MNIST 再構成誤差（Figure 3 左）

```bash
.venv_pytorch/bin/python programs/ex001_binary_mnist_necst/train.py
.venv_pytorch/bin/python programs/ex001_binary_mnist_necst/visualize_results.py
```

| 項目 | 値 |
| :--- | :--- |
| データ | Binary MNIST（784次元） |
| 符号長 m | 100 |
| チャネル | BSC，$\varepsilon \in \{0.0,\ldots,0.5\}$ |
| VIMCO K | 5 |
| epoch / batch / lr | 200 / 100 / 0.001 |
| seed | 0, 1, 2 |

結果: `outputs/ex001_binary_mnist_necst/{手法}/{hp}/{seed}/`

### ex002: デコード時間比較（Figure 3 右）

```bash
.venv_pytorch/bin/python programs/ex002_omniglot_decode_timing/benchmark.py
.venv_pytorch/bin/python programs/ex002_omniglot_decode_timing/visualize_results.py
```

| 項目 | 値 |
| :--- | :--- |
| 設定 | Omniglot 200-bit アーキテクチャ |
| NECST | MLP デコーダ $200\to500\to500\to784$ |
| LDPC | rate-1/2，N=200，BP 50 反復（C） |
| ノイズ $\varepsilon$ | 0.0〜0.5 |
| batch | 1，100（主図は 100） |
| 計測 | 10 run 平均（ウォームアップ 20） |
| 図形式 | 横軸ノイズ・縦軸 Time (s) 対数・系列 LDPC/CPU/GPU |

結果: `outputs/ex002_omniglot_decode_timing/{手法}/bits200_bp50_bs{B}_noise{ε}_runs10/0/`
主図: `outputs/ex002_omniglot_decode_timing/figure3_right_decode_time.png`

## 可視化

```bash
.venv_pytorch/bin/python programs/ex001_binary_mnist_necst/visualize_results.py
.venv_pytorch/bin/python programs/ex002_omniglot_decode_timing/visualize_results.py
# または
.venv_pytorch/bin/jupyter nbconvert --to notebook --execute visualize_result.ipynb --inplace
```

## テスト

```bash
.venv_pytorch/bin/python -m pytest tests/test_necst.py tests/test_decode_timing.py -v
```

## レポート

- `.reports/report_001.md`: Figure 3（左）Binary MNIST BER
- `.reports/report_002.md`: Figure 3（右）デコード時間
- `document.md`: 本ファイル

## APIトークン

`tokens.json` はプロジェクトルートに配置する（`.gitignore` 済み）．学習・デコード時間計測自体には不要だが，`.ai/ai-agent/` の実行には `gemini` キーが必要である．現状 `tokens.json` は未配置のため，エージェント実行前に用意すること．

## 参考文献

- Choi, K., Tatwawadi, K., Grover, A., Weissman, T., & Ermon, S. (2019). Neural Joint Source-Channel Coding. ICML.
- 公式実装: https://github.com/ermongroup/necst
- LDPC-codes: https://github.com/radfordneal/LDPC-codes
