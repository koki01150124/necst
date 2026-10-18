#!/usr/bin/env bash
# 実行中の Figure 2 学習が ε=0.5 に入る前に止め，ε≤0.4 のみで再起動する．
# 既存の完了結果は削除しない（run_already_done でスキップ）．
# ε≤0.4 の学習中は干渉しない．
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${ROOT}/outputs/ex001_rgb_webp_necst/cifar10"
LOG="${ROOT}/outputs/ex001_rgb_webp_necst/watch_exclude_eps05.log"
PY="${ROOT}/.venv_pytorch/bin/python"
NOISES=(0.0 0.1 0.2 0.3 0.4)
SEEDS=(0 1 2)

log() { echo "[$(date '+%F %T')] $*" | tee -a "${LOG}"; }

all_le04_done() {
  "${PY}" - <<'PY'
from pathlib import Path
root = Path("outputs/ex001_rgb_webp_necst/cifar10")
noises = [0.0, 0.1, 0.2, 0.3, 0.4]
seeds = [0, 1, 2]
ok = True
for n in noises:
    for s in seeds:
        p = root / f"noise{n}_bits500_lr0.001_bs100" / str(s) / "test_metrics.json"
        if not p.exists():
            ok = False
print("yes" if ok else "no")
PY
}

eps05_started() {
  # ε=0.5 のディレクトリに log/config が作られ始めたら検知
  compgen -G "${OUT}/noise0.5_*/*/log.json" >/dev/null 2>&1 \
    || compgen -G "${OUT}/noise0.5_*/*/config.json" >/dev/null 2>&1
}

train_running() {
  pgrep -f 'ex001_rgb_webp_necst/train.py' >/dev/null
}

cd "${ROOT}"
log "watch_exclude_eps05 started (will not stop ε≤0.4 jobs)"

while true; do
  if ! train_running; then
    log "train.py not running; exiting watch"
    exit 0
  fi

  # ε=0.5 が始まった／全 ε≤0.4 完了で次が 0.5 になる直前
  trigger=0
  if eps05_started; then
    log "detected ε=0.5 artifacts; will restart without 0.5"
    trigger=1
  elif [[ "$(all_le04_done)" == "yes" ]]; then
    log "all ε≤0.4 done while train still running; restart to drop queued ε=0.5"
    trigger=1
  fi

  if [[ "${trigger}" -eq 1 ]]; then
    log "stopping train.py (preserving outputs/)"
    pkill -f 'ex001_rgb_webp_necst/train.py' || true
    sleep 3
    # もし ε=0.5 が数エポック進んでいても成果物は削除しない
    log "relaunching: cifar10 seeds 0 1 2 noises ${NOISES[*]} workers 2"
    nohup "${PY}" programs/ex001_rgb_webp_necst/train.py \
      --datasets cifar10 --seeds 0 1 2 \
      --noises "${NOISES[@]}" --workers 2 \
      >> outputs/ex001_rgb_webp_necst/train_cifar10_seeds012.log 2>&1 &
    log "relaunch pid=$!"
    exit 0
  fi
  sleep 30
done
