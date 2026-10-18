"""学習完了後に WebP 比較と可視化をまとめて実行する．"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable


def main() -> None:
    """webp_baseline → visualize_results を順に実行する．"""
    for script in ("webp_baseline.py", "visualize_results.py"):
        cmd = [PY, str(HERE / script)]
        print("RUN:", " ".join(cmd), flush=True)
        subprocess.check_call(cmd)


if __name__ == "__main__":
    main()
