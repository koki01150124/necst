# Order 001: NECST論文のFigure 2の再現

## 目的
Choi et al.（ICML 2019）の「Neural Joint Source-Channel Coding」のFigure 2をPyTorchで忠実に再現実装する．

## 参照資料
- 論文：https://proceedings.mlr.press/v97/choi19a/choi19a.pdf
- 公式実装：https://github.com/ermongroup/necst

## 注意事項
- 独自のモデル改良は行わない．
- VIMCOをSTEやREINFORCEなどで代替しない．
- 再現実験の結果は，後から独立して評価・可視化できる構成にする．
- 実装後は，論文・公式実装との対応表を作成する．