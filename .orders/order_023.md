# 統合ターミナルへの学習進捗表示

order_022 の本学習と同時に実施する追加指示である．別の実験条件は増やさない．

## ユーザーの指示

現在の NECST Figure 3（左）の Binary MNIST 実験について，学習中かどうかが分かるように，Cursor の統合ターミナルに進捗をリアルタイム表示する．

## 解釈

`programs/ex003_binary_mnist_figure3/train.py --eps01` の標準出力へ，手法，seed，epoch，損失，進捗率，経過時間を都度 flush して出す．同じ文を `outputs/ex003_binary_mnist_figure3/train_status.txt` にも書く．完了済みの run は再実行しない．中断後は最後のチェックポイントから再開する．
