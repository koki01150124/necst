# report_002: 論文 Figure 3（右）デコード時間比較の再現実装

## 概要

Choi et al., ICML 2019 "Neural Joint Source-Channel Coding" の Figure 3（右）に対応し，静的二値化 Omniglot・200-bit 設定での NECST ニューラルデコーダと LDPC belief propagation（50 反復）のデコード時間を比較した．論文と同じく，横軸をチャネルノイズ，縦軸をデコード時間（対数秒）とした折れ線グラフを作成した．LDPC は Radford Neal の最適化 C 実装を用いた．

## 実施内容

### 環境
- Python 3.11，PyTorch 2.5.1+cu124，GPU: NVIDIA GeForce RTX 3090
- 仮想環境: `.venv_pytorch/`
- LDPC: `third_party/LDPC-codes/` をクローンし `make` でビルド
- 注意: プロジェクトルートに `tokens.json` が存在しない．本実験の計測には不要だが，`.ai/ai-agent/` 実行時には `gemini` キーが必要である．

### 実装
| ファイル | 役割 |
| :--- | :--- |
| `programs/ex002_omniglot_decode_timing/model.py` | Omniglot 200-bit デコーダ（ex001 の MLP を再利用） |
| `programs/ex002_omniglot_decode_timing/ldpc_setup.py` | LDPC 符号生成・受信語準備・decode ラッパ |
| `programs/ex002_omniglot_decode_timing/benchmark.py` | ノイズ×バッチの 10 run 計測 |
| `programs/ex002_omniglot_decode_timing/visualize_results.py` | 論文形式の折れ線グラフ出力 |
| `tests/test_decode_timing.py` | デコーダ形状・LDPC・timing JSON のテスト |

デコード時間は重みにほぼ依存しないため，Omniglot の本格学習は行わず，論文 Appendix A.2 と同じアーキテクチャ（$200 \to 500 \to 500 \to 784$）のデコーダ forward を計測した．Neal ツールは BSC で $0 < \varepsilon < 1$ のみ受理するため，$\varepsilon=0$ では符号語を受信語へコピーし，尤度計算のみ微小値へクリップした．

### 実験条件（ex002）
| 項目 | 値 |
| :--- | :--- |
| 設定 | Omniglot 200-bit（論文 Figure 3 Right） |
| NECST デコーダ | Dense(500)→Dense(500)→Dense(784)，bias なし |
| LDPC | rate-1/2，N=200，M=100，列重み3，no4cycle，BP 最大 50 反復（早期終了あり） |
| ノイズ $\varepsilon$ | 0.0, 0.1, 0.2, 0.3, 0.4, 0.5 |
| バッチサイズ | 1，100（主図は batch=100） |
| 計測 | ウォームアップ 20 回の後，10 run の壁時計平均 |
| デバイス | LDPC: CPU（C），NECST: CPU / GPU |

結果保存先: `outputs/ex002_omniglot_decode_timing/{手法}/bits200_bp50_bs{B}_noise{ε}_runs10/0/`

## 実験結果

論文 Figure 3（右）と同形式の図を次に示す（batch=100）．

![Figure 3 Right style](../outputs/ex002_omniglot_decode_timing/figure3_right_decode_time.png)

batch=100 における平均デコード時間 [s] は次のとおりである．

| $\varepsilon$ | LDPC | NECST CPU | NECST GPU | CPU 高速化 | GPU 高速化 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.0 | $1.40\times10^{-3}$ | $3.80\times10^{-4}$ | $1.02\times10^{-4}$ | $\times 3.7$ | $\times 13.7$ |
| 0.1 | $1.12\times10^{-2}$ | $4.45\times10^{-4}$ | $1.94\times10^{-4}$ | $\times 25.3$ | $\times 58.0$ |
| 0.2 | $1.33\times10^{-2}$ | $4.57\times10^{-4}$ | $1.02\times10^{-4}$ | $\times 29.0$ | $\times 129.5$ |
| 0.3 | $1.33\times10^{-2}$ | $4.23\times10^{-4}$ | $1.24\times10^{-4}$ | $\times 31.4$ | $\times 106.7$ |
| 0.4 | $1.30\times10^{-2}$ | $3.09\times10^{-4}$ | $1.22\times10^{-4}$ | $\times 42.0$ | $\times 106.5$ |
| 0.5 | $1.38\times10^{-2}$ | $3.94\times10^{-4}$ | $1.15\times10^{-4}$ | $\times 34.9$ | $\times 120.0$ |

LDPC は $\varepsilon=0$ で早期終了により短く，$\varepsilon\ge 0.1$ でほぼ一定となる．NECST CPU/GPU はノイズにほぼ依存しない．$\varepsilon\ge 0.1$ では CPU で約 1〜1.5 桁，GPU で約 2 桁の高速化となり，論文の主張と整合する．

## 考察

1. 論文 Figure 3（右）と同じ軸・系列構成の折れ線で，LDPC の早期終了に起因するノイズ依存と，NECST の平坦な曲線を再現できた．
2. 絶対時間はハードウェア差により論文と一致しないが，相対オーダー（GPU で約 2 桁）は再現できた．
3. batch=1 では GPU 起動オーバーヘッドが大きく，論文図の傾向を見るには batch=100 の方が妥当である．

## 未解決の論点・次に検討すべき候補

1. **VAE+LDPC ベースラインの歪み再現**: Figure 3（左）の分離符号化ベースラインを実装し，同一条件で優越を確認する．
2. **Omniglot 再構成誤差の再現**: 200-bit NECST を実際に学習し，Figure 3（左）Omniglot 行の BER を再現する．
3. **下流分類実験**: 論文 Table 1 の再現．
4. **潜在空間補間**: Figure 4 のビット反転補間の可視化．
5. **BEC チャネル**: 現行は BSC のみ．

## 再現コマンド

```bash
# LDPC C 実装（未取得の場合）
git clone --depth 1 https://github.com/radfordneal/LDPC-codes.git third_party/LDPC-codes
make -C third_party/LDPC-codes -j

# 計測（ノイズスイープ）
.venv_pytorch/bin/python programs/ex002_omniglot_decode_timing/benchmark.py

# 論文形式の折れ線グラフ
.venv_pytorch/bin/python programs/ex002_omniglot_decode_timing/visualize_results.py

# テスト
.venv_pytorch/bin/python -m pytest tests/test_decode_timing.py -v
```
