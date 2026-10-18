# NECST Experiment B+C：Batch NormalizationとL2正則化の組合せ実験

`report_015.md`〜`report_018.md`の結果を踏まえ，Experiment B+Cを実施してください．

## 目的

NECST公式実装に準拠したBatch NormalizationとL2正則化を組み合わせ，再構成性能と学習の安定性を検証します．

## 実験条件

- データセット：CIFAR-10
- ビット反転確率：ε = 0.0
- seed：0
- 符号長：m = 500 bits
- Epoch：500
- Batch size：100
- 学習率：0.001
- VIMCO：現行の公式実装準拠，K = 5
- 学習・検証データ分割：Baselineと同一
- 初期化：Baselineと同じseedによる新規初期化

## 変更内容

Experiment BとCで実装した機能を組み合わせてください．

### Batch Normalization

- `bn_mode='frozen'`
- 平均0，分散1に固定
- epsilon = 1e-3
- gammaとbetaは学習可能
- 学習時と評価時で同じ正規化を使用

### L2正則化

- `l2_mode='kernel_half'`
- Encoderの畳み込み層と全結合層のweightのみを対象
- 正則化係数0.001
- 二乗和に1/2を掛ける
- bias，Batch Normalization，Decoderは対象外

その他の設定は変更しないでください．

## 実行前の検証

1. BとCの実装を正しく組み合わせているか確認する．
2. BNの移動統計量が更新されないことを確認する．
3. L2正則化の計算式と対象パラメータを検証する．
4. 初期重みがBaselineと同じ乱数条件で生成されることを確認する．
5. 既存のB・Cのチェックポイントから学習を継続していないことを確認する．

## 学習と評価

単体テストに成功したら500 Epoch学習してください．

CIFAR-10のテスト画像10000枚を使い，以下を評価してください．

- 平均再構成誤差（二乗L2）
- 最良Epoch
- 学習損失・検証損失の推移
- 検証誤差が前Epochから10を超えて増加した回数
- Baseline・B・C・B+Cの再構成画像比較
- WebP品質1との画像別再構成誤差比較

評価時の乱数条件を統一してください．

Baseline，B，C，B+Cの4条件を同じグラフで比較してください．

各実験の変更内容，最良Epoch，テスト誤差，検証誤差の変動を一覧表にしてください．

## 保存先

`outputs/ex001_rgb_webp_necst/compare_eps0_seed0/bn_frozen_l2_kernel_half/`

## 成果物

- 学習曲線の比較グラフ
- 再構成画像の比較図
- 4条件の性能比較表
- `report_019.md`

## 制約

- 既存のモデルと評価結果を上書きしない．
- VIMCOは変更しない．
- 重み初期化，データ分割，その他の条件は変更しない．
- テスト誤差を使ってチェックポイントを選択しない．
- 性能が改善しなくても，結果をそのまま報告する．
- 1 seedの結果だけで一般的な優劣を断定しない．

## 解釈

- `bn_mode='frozen'` と `l2_mode='kernel_half'` を同時に指定する．既定の学習条件は変えない．
- 初期値は seed 0 の新規初期化であり，Experiment B と C の `best_model.pth` からは読み込まない．
- チェックポイントは検証二乗和の最小 epoch で選ぶ．テスト誤差では選ばない．
- テスト 10000 枚は，各モデルの重みを読んだ後に seed 0 を再設定し，1 標本で評価する．
- 検証誤差が前 epoch から 10 を超えて増えた回数は，epoch 0 を含む検証 L2 系列の隣接差で数える．
- 比較図と表の保存先は `outputs/ex001_rgb_webp_necst/compare_eps0_seed0/bn_frozen_l2_kernel_half/` だけとし，Baseline，B，C のディレクトリは上書きしない．
- 結果が Baseline や B より悪くても，測った値をそのまま報告する．1 seed の優劣は一般化しない．