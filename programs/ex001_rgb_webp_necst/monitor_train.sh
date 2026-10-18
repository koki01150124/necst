#!/usr/bin/env bash
# NECST CIFAR-10 学習ログをリアルタイム表示する（学習プロセスは停止しない）．
# 使い方: bash programs/ex001_rgb_webp_necst/monitor_train.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LOG="${ROOT}/outputs/ex001_rgb_webp_necst/train_cifar10_seeds012.log"

echo "========== NECST 学習モニタ =========="
date '+現在時刻: %Y-%m-%d %H:%M:%S'
if pgrep -f 'ex001_rgb_webp_necst/train.py' >/dev/null; then
  echo "学習プロセス: 実行中"
  pgrep -af 'ex001_rgb_webp_necst/train.py' | grep -v pgrep || true
else
  echo "学習プロセス: 停止中"
fi
if [[ -f "${LOG}" ]]; then
  echo "ログ: ${LOG}"
  echo "----------------------------------------"
  # 直近を出してから追従（tqdm の CR を除去）
  stdbuf -oL tail -n 40 -F "${LOG}" | stdbuf -oL tr '\r' '\n' \
    | stdbuf -oL grep --line-buffered -E '\[epoch|skip:|done:|Launching|workers|Measured|Error|Traceback|val_l2'
else
  echo "ログファイルがまだありません: ${LOG}"
  exit 1
fi
