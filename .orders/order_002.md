# Order 002: 論文 Figure 3（Right）デコード時間比較の再現実装

## ユーザー指示（原文）
1. 論文のFigure 3 (Right)を再現実装してください．
2. Figure 3 (Right)と同じグラフを作成して

## 解釈
Choi et al., ICML 2019 "Neural Joint Source-Channel Coding" の Figure 3（右）は，静的二値化 Omniglot・200-bit 設定における NECST ニューラルデコーダと LDPC belief propagation（50 反復）のデコード時間比較である．

論文の図形式は棒グラフではなく，次の折れ線グラフである．
- 横軸: チャネルノイズ $\varepsilon \in \{0.0, 0.1, 0.2, 0.3, 0.4, 0.5\}$
- 縦軸: デコード時間 [s]（対数スケール）
- 系列: LDPC / NECST-CPU / NECST-GPU

その他の条件:
- NECST: MLP デコーダ `200 → 500 → 500 → 784`（MNIST と同アーキ）
- LDPC: Radford Neal の最適化 C 実装，rate-1/2，送信ビット数 $ m = 200 $，BP 50 反復（早期終了ありのためノイズ依存）
- 計測: 10 run 平均，CPU/GPU，バッチあり（100）となし（1）
- 学習は不要（推論時間は重みにほぼ依存しない）
- レポートは `report_002.md` に集約する（order_003 は作らない）

## 実施方針
1. `programs/ex002_omniglot_decode_timing/` にベンチマーク一式を作成
2. LDPC-codes を取得・ビルドし，N=200 rate-1/2 符号を準備
3. ノイズスイープで NECST / LDPC のデコード時間を計測し `outputs/ex002_omniglot_decode_timing/` に保存
4. 論文と同形式の折れ線グラフを作成し，`report_002.md`，`document.md`，テストを更新

## タスク種別
- 機械学習（machine_learning.md）
- レポート・ドキュメント作成（documentation.md）
