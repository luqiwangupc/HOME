"""
Author: wangluqi luqiwang2023@163.com

Compatibility entry point. The single supported implementation lives at the
project root in run_home.py; keeping this shim avoids silently running the old
gradient-based resource blocks.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from run_home import main


if __name__ == "__main__":
    raise SystemExit(main())
