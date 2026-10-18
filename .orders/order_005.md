# Order 005: CIFAR-10 のみ seed={0,1,2} で学習

## ユーザー指示（原文）
CIFAR-10でseed=0, 1, 2で実験を実行してください．SVHNとCelebAはやらなくていいです．

## 解釈
- 対象: CIFAR-10 のみ（SVHN / CelebA は実施しない）
- seed: `{0, 1, 2}`
- ノイズ: 既定の ε ∈ {0.0, 0.1, 0.2, 0.3, 0.4}（order_007 で ε=0.5 除外）
- 完了済み条件（test_metrics 等あり）はスキップ
- Figure 2 再現（order_001/003）の CIFAR 部分に相当

## 実施方針
1. 既存の `--seeds 0` のみの学習プロセスを停止し，`--datasets cifar10 --seeds 0 1 2` で再起動
2. VRAM に応じて並列ワーカー数を設定
3. 学習完了後に WebP 評価・可視化・report を行う（本 order の主眼は学習起動）
