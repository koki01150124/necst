# Order 009: 論文 Figure 2 と CIFAR-10 実験結果の同一グラフ

## ユーザー指示（原文）
論文のFigure 2のcifar10の値と，本実験のcifar10の実験結果を同じグラフにプロットしてください．

## 解釈
- 縦軸は論文 Figure 2 と同じ「追加ビット」（WebP + 理想チャネル符号が NECST 歪みに達するのに要するビット − m）．
- 論文曲線（`paper_figure2.py` の CIFAR-10）と，本実験 seed {0,1,2} の mean±std を同一 axes に描く．
- WebP 評価が未実施なら CIFAR-10 の完了ランについて計算してから描画する．
- 図は `outputs/ex001_rgb_webp_necst/` に保存し，`visualize_result.ipynb` からも表示する．
