# report_001: NECST（Neural Joint Source-Channel Coding）再現実装

## 概要

Choi et al., ICML 2019 "Neural Joint Source-Channel Coding" の中核手法 NECST を PyTorch で再実装し，論文 Figure 3（左）の Binary MNIST・100-bit・BSC 設定における再構成誤差を再現した．公式実装（TensorFlow，https://github.com/ermongroup/necst）のアーキテクチャ・VIMCO 目的・ハイパーパラメータを踏襲した．

## 実施内容

### 環境
- Python 3.11，PyTorch 2.5.1+cu124，GPU: NVIDIA GeForce RTX 3090
- 仮想環境: `.venv_pytorch/`（`requirements_pytorch.txt`）
- 注意: プロジェクトルートに `tokens.json` が存在しない．本実験の学習には不要だが，`.ai/ai-agent/` 実行時には `gemini` キーが必要である．

### 実装
| ファイル | 役割 |
| :--- | :--- |
| `programs/ex001_binary_mnist_necst/data.py` | Larochelle 静的二値化 MNIST の取得と DataLoader |
| `programs/ex001_binary_mnist_necst/model.py` | NECST（MLP encoder/decoder，BSC 周辺化） |
| `programs/ex001_binary_mnist_necst/train.py` | VIMCO（K=5）学習，ノイズ×シードのグリッド実行 |
| `programs/ex001_binary_mnist_necst/visualize_results.py` | 結果集計とグラフ出力 |
| `tests/test_necst.py` | VIMCO・前方計算の単体テスト |

モデルの要点は次のとおりである．
- エンコーダ: Dense(500, LeakyReLU) → Dense(m, biasなし)
- デコーダ: Dense(500)→Dense(500)→Dense(784)，いずれも biasなし，最終層は Bernoulli ロジット
- チャネル: BSC．潜在ビット周辺化確率 $ p = \sigma(f_\phi(x)) - 2\sigma(f_\phi(x))\varepsilon + \varepsilon $
- 学習: VIMCO マルチサンプル目的（K=5），encoder/decoder を別 Adam で更新
- 評価指標: BER（sigmoid 後 0.5 閾値のハミング距離率），mean BCE，mean L1

### 実験条件（ex001）
| 項目 | 値 |
| :--- | :--- |
| データ | Binary MNIST（train 50k / valid 10k / test 10k） |
| 符号長 $ m $ | 100 |
| BSC ノイズ $ \varepsilon $ | 0.0, 0.1, 0.2, 0.3, 0.4, 0.5（学習=テスト） |
| epoch / batch / lr | 200 / 100 / 0.001 |
| seed | 0, 1, 2 |
| 並列 | VRAM 計測（約 0.09 GB/job）に基づき最大 8 プロセス |

結果保存先: `outputs/ex001_binary_mnist_necst/NECST/{hp}/{seed}/`

## 実験結果

テスト BER（3 seed の平均±標準偏差）と論文 Figure 3 の 100-bit NECST 値を比較する．

| $ \varepsilon $ | 本再実装 BER | 論文 NECST | 差分 | 論文 VAE+LDPC |
| :---: | :---: | :---: | :---: | :---: |
| 0.0 | 0.0415 ± 0.0001 | 0.039 | +0.0025 | 0.047 |
| 0.1 | 0.0522 ± 0.0001 | 0.052 | +0.0002 | 0.064 |
| 0.2 | 0.0677 ± 0.0001 | 0.066 | +0.0017 | 0.094 |
| 0.3 | 0.0945 ± 0.0005 | 0.091 | +0.0035 | 0.120 |
| 0.4 | 0.1276 ± 0.0001 | 0.125 | +0.0026 | 0.144 |
| 0.5 | 0.1313 ± 0.0000 | 0.131 | +0.0003 | 0.150 |

全ノイズレベルで論文値との差はおおむね 0.004 以内であり，論文の報告傾向（ノイズ増加に伴う歪みの単調増加，および VAE+LDPC より低い歪み）を再現できた．seed 間のばらつきは極めて小さい．

![BER vs noise](../outputs/ex001_binary_mnist_necst/distortion_ber_vs_noise.png)

![learning curves](../outputs/ex001_binary_mnist_necst/learning_curves_val_bce.png)

参考として mean BCE / mean L1 も記録した（`distortion_bce_vs_noise.png`，`distortion_l1_vs_noise.png`，`summary_by_noise.csv`）．論文表の数値スケールは BER（二値化後ハミング距離率）と整合する．

## 考察

1. Binary MNIST・100-bit・BSC という論文の代表設定において，再構成 BER を高い精度で再現できた．実装の中核（BSC 周辺化 Bernoulli，VIMCO，双最適化）は妥当であると考えられる．
2. $ \varepsilon=0.5 $ では情報伝送が理論的に不可能であり，BER が約 0.13 で頭打ちになる点も論文と一致する．
3. わずかな差分（最大 +0.0035）の要因候補として，初期化・数値実装差（TF vs PyTorch），最良エポック選択の差，評価時のサンプリングゆらぎが挙げられる．

## 未解決の論点・次に検討すべき候補

1. **VAE+LDPC ベースラインの実装**: 論文 Figure 3 の分離符号化ベースラインを実装し，同一条件で優越を確認する．
2. **他データセットへの拡張**: Omniglot（200-bit），ランダムビット，CIFAR-10 / SVHN / CelebA（畳み込みアーキテクチャ）の再現．
3. **下流分類実験**: 論文 Table 1（ノイズ付き潜在特徴での MNIST 分類）の再現．
4. **潜在空間補間**: Figure 4 のビット反転補間の可視化．
5. **BEC チャネル**: 現行は BSC のみ．消去チャネルの実装と比較．
6. **デコード速度比較**: LDPC belief propagation との推論時間比較（論文 Figure 3 右）．

## 再現コマンド

```bash
# 環境
uv venv .venv_pytorch --python 3.11
uv pip install --python .venv_pytorch/bin/python -r requirements_pytorch.txt

# 学習（完了済み条件はスキップ）
.venv_pytorch/bin/python programs/ex001_binary_mnist_necst/train.py

# 可視化
.venv_pytorch/bin/python programs/ex001_binary_mnist_necst/visualize_results.py

# テスト
.venv_pytorch/bin/python -m pytest tests/test_necst.py -v
```
