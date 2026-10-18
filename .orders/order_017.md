# NECST Experiment C：L2正則化の比較実験

`report_015.md`および`report_016.md`の調査結果に基づき，Experiment Cを実施してください．

## 目的

NECST公式実装と現在のPyTorch実装で異なるL2正則化の処理を比較し，再構成性能への影響を検証します．

Experiment BではBatch Normalizationの変更により，テスト再構成誤差が39.014から35.823へ改善しました．

今回はBatch Normalizationを変更せず，L2正則化のみを変更してください．

## 実験条件

- データセット：CIFAR-10
- 符号長：500 bits
- ビット反転確率：ε = 0.0
- seed：0
- Epoch：500
- Batch size：100
- 学習率：0.001
- VIMCO：現行と同じ，K = 5
- Batch Normalization：Baselineと同じ
- データ分割：Baselineと同じ
- モデル初期化：Baselineと同じ条件
- チェックポイント選択：検証誤差が最小のEpoch

## 変更内容

L2正則化をNECST公式実装の計算方法に合わせてください．

正則化項は，

\[
L_{\mathrm{reg}} =
0.001 \times \frac{1}{2}
\sum_{W \in \mathcal{W}_{\mathrm{enc}}}
\|W\|_2^2
\]

とします．

ここで，\(\mathcal{W}_{\mathrm{enc}}\) はEncoderの畳み込み層と全結合層の重みカーネルの集合です．

以下を守ってください．

1. Encoderの畳み込み層と全結合層のweightのみ正則化する．
2. biasは正則化しない．
3. Batch Normalizationのgammaとbetaは正則化しない．
4. Decoderには正則化を適用しない．
5. 正則化係数は0.001とする．
6. VIMCOやその他の学習条件を変更しない．

## 実行前の検証

- 正則化対象のパラメータ名を一覧表示する．
- 正則化対象外のパラメータを確認する．
- 人工テンソルを用いて計算式を単体テストする．
- Baselineと同じseedでモデルの初期重みが一致することを確認する．
- 正則化項がEncoderの損失にだけ加算されていることを確認する．
- Batch NormalizationがExperiment Bの凍結モードになっていないことを確認する．

## 学習と評価

単体テストに成功したら500 epochの学習を実行してください．

学習終了後，CIFAR-10のテスト画像10000枚で再構成誤差を評価してください．

以下の3条件を比較してください．

- Baseline：39.014
- Experiment B：35.823
- Experiment C：今回の結果

再構成誤差は画素値[0,1]に対する二乗L2ノルムで統一します．

各モデルを同じ評価方法と乱数条件で比較してください．

## 追加調査

Experiment BとCについて，NECSTの画像別再構成誤差がWebP品質1の歪みを上回る割合も計算してください．

既存のWebP評価結果を可能な範囲で再利用してください．

評価対象画像を統一し，画像単位で比較してください．

## 成果物

1. 学習損失・検証損失のグラフ
2. 最良Epoch
3. テスト10000枚の平均再構成誤差
4. Baseline・Experiment B・Experiment Cの比較表
5. 再構成画像の比較図
6. WebP品質1との画像別歪みの比較
7. `report_017.md`

## 保存先

`outputs/ex001_rgb_webp_necst/compare_eps0_seed0/l2_kernel_half/`

既存のチェックポイントと評価結果は上書きしないでください．

## 注意事項

- Experiment Bの学習済み重みを初期値として使わない．
- Batch NormalizationとL2正則化を同時に変更しない．
- 既存の15モデルを変更しない．
- 学習が完了したら，測定結果をそのまま報告する．
- 改善の有無だけではなく，どの実装仕様に近づいたのかを明記する．

## 解釈

- 既定の L2 は現行の全エンコーダパラメータの二乗和のままにする．Experiment C だけ `l2_mode=kernel_half` とし，係数 0.001 の \( \tfrac{1}{2}\lVert W\rVert^2 \) を畳み込みと全結合の weight に限る．
- Batch Normalization は `bn_mode=batch` のままにする．Experiment B の重みは初期値に使わない．
- テスト比較と WebP 品質 1 の画像別比較は，テスト 10000 枚を同じ順で使い，各モデルは重み読み込み後に seed 0 を再設定する．
- 既存の `webp_bits.json` と 15 モデル，Experiment B のディレクトリは上書きしない．