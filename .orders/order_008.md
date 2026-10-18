# Order 008: Figure 2 実験結果の可視化をノートブックへ追加

## ユーザー指示（原文）
実験結果の可視化を，`visualize_result.ipynb` に追加して

## 解釈
- 完了済みの ex001（CIFAR-10，ε∈{0.0..0.4}，seed∈{0,1,2}）のテスト歪みを，seed 間の平均と標準偏差で可視化する．
- 可視化コードと比較条件の選択変数を `visualize_result.ipynb` に追加する．
- 図は `outputs/ex001_rgb_webp_necst/` に保存する．
- WebP 追加ビットが未計算の場合は，その旨を表示し，計算済みなら論文曲線との重ね描きを出す．
