# Order 001: NECST論文の再現実装

## ユーザー指示（原文）
`@/home/user/workspace/necst/reference/2019_Choi_NECST_ICML.pdf`の再現実装をしてください．

## 解釈
Choi et al., ICML 2019 "Neural Joint Source-Channel Coding"（NECST）の再現実装を行う．

- 論文: Neural Error Correcting and Source Trimming (NECST)
- 公式実装: https://github.com/ermongroup/necst （TensorFlow）
- 本プロジェクトではPyTorchで再実装し，論文の主要実験（Binary MNIST，BSCチャネル，再構成誤差）を再現する

## 実施方針
1. `.venv_pytorch` の構築
2. Binary MNIST上で100-bit NECSTを実装（エンコーダ／デコーダMLP，BSC，VIMCO K=5）
3. 学習ノイズ ε ∈ {0.0, 0.1, 0.2, 0.3, 0.4, 0.5} で学習し，再構成誤差（distortion）を評価
4. 論文 Figure 3（左）のBinary MNIST結果との比較をレポートにまとめる
5. `document.md`，`.reports/report_001.md`，可視化ノートブックを作成

## タスク種別
- 機械学習（machine_learning.md）
- 環境構築（environment_construction.md）
- レポート・ドキュメント作成（documentation.md）
