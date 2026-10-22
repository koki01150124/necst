# NECST Figure 4 再現実装

## 1．目的

Choi et al.（ICML 2019）のFigure 4（Latent Space Interpolation）をPyTorchで再現実装する．

対象：
- Figure 4（a）：MNIST 6 → 3
- Figure 4（b）：MNIST 8 → 4

潜在ビットを1 bitずつ変更し，復号画像の変化を可視化する．論文と同じ中間数字の出現を人為的に誘導しないこと．

参考資料：
- 論文：https://proceedings.mlr.press/v97/choi19a/choi19a.pdf
- Supplementary Material：https://proceedings.mlr.press/v97/choi19a/choi19a-supp.pdf
- 公式実装：https://github.com/ermongroup/necst

Section 6.1，Figure 4，Supplementary MaterialのA.1・B.4を参照すること．

## 2．開発規約・実験管理

`.ai/ai-dev-kit/`を使用し，`CLAUDE.md`と関連規約に従うこと．既存の実装・ユーティリティを優先して再利用する．

- 指示書：`.orders/order_029.md`
- 実験番号：ex008
- プログラム：`programs/ex008_mnist_latent_interpolation/`
- 出力：`outputs/ex008_mnist_latent_interpolation/`
- 報告書：`.reports/report_029.md`

既存のex001〜ex007，ai-dev-kit本体，orderファイルを変更しないこと．

## 3．実験条件

MNIST用100-bit NECSTを使用する．原論文・公式実装との整合性を優先する．

Supplementary MaterialのA.1に基づく基本条件：

- データ：Static Binarized MNIST（50k／10k／10k）
- Encoder：500 hidden units
- Decoder：500 hidden units × 2
- 潜在次元：100 bit
- Epochs：200
- Batch size：100
- Optimizer：Adam（lr=0.001）
- Encoder L2 regularization：0.001

活性化関数，損失関数，VIMCO，二値潜在表現の生成方法などは論文・公式実装と照合する．

学習時のビット反転確率εが特定できない場合は，主実験でε=0.1を暫定使用し，論文の確定条件ではないことを明記する．

既存の学習済みチェックポイントを優先し，条件を満たすものがない場合のみ必要最小限の再学習を行う．

## 4．実装・実験

### Phase 1：調査

既存チェックポイントの構造，学習条件，ε，seed，前処理，正常終了状況を確認する．

原論文と公式実装からFigure 4の補間手順を調査する．特に以下を確認すること．

- 開始・終了画像の選択方法
- 潜在ビットの生成方法
- ビット反転対象・順序・回数
- 補間の終了条件
- 復号・可視化方法

論文に記載のない条件は仮定として区別し，`correspondence.md`にまとめる．

### Phase 2：補間処理

MNISTの6 → 3，8 → 4の画像ペアを決定的な方法で選択する．データとラベルの対応関係を確認すること．

学習済みEncoderから100-bitの二値潜在表現を取得する．

論文・公式実装に確認できる補間アルゴリズムがあれば優先する．詳細が不明な場合は，開始点と終了点で異なるビットをランダムな順序で1 bitずつ変更する最短Hamming経路を採用し，実装上の仮定として記録する．

各ステップを同一Decoderで復号し，画像を生成する．復号時の追加BSCノイズや画素サンプリングは行わない．

### Phase 3：可視化

Figure 4（a）（b）の再現画像を生成する．

- 全補間ステップを順序どおり表示
- グレースケール，28×28
- 開始点・終了点，ε，seedを明示
- PNG形式で保存

補助実験として，補間順序seed 0／1／2の比較を実施する．

### Phase 4：検証

pytestで以下を確認する．

- モデル読み込みと入出力形状
- 潜在表現の100-bit制約と二値性
- 隣接ステップのHamming距離が1
- 開始点・終了点の一致
- seedによる再現性

上記のHamming経路に関する検証は，採用した補間アルゴリズムに応じて調整すること．

## 5．成果物

以下を保存する．

- Figure 4（a）（b）の再現画像
- 使用したチェックポイント・実験設定
- 入力画像と潜在ビット列
- ビット変更順序と各ステップの復号結果
- 実験ログとテスト結果
- 原論文との対応・差異の記録

`.reports/report_029.md`を作成し，実験条件，結果，論文との一致点・不一致点，考察，未解決事項を記録する．

`document.md`と`visualize_result.ipynb`も必要に応じて更新する．

## 6．実行方針

各Phaseは承認待ちせず，順番に実行すること．

論文との重大な不整合が生じた場合は，根拠のない変更を加えず，問題と対応を報告する．

既存成果物を上書きせず，実験を最後まで実行・検証する．

完了後はai-dev-kitの規約に従い，日本語で実装内容，使用モデル，再学習の有無，再現結果，論文との差異，保存先を簡潔に報告すること．