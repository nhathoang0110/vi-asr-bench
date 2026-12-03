"""Cho phép kiểm thử nạp các script nằm ở gốc của harness (eval.py, check_win_rule.py)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
