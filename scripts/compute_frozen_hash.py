#!/usr/bin/env python3
"""Ghi hoặc kiểm mã băm của những file quyết định điểm số.

    python scripts/compute_frozen_hash.py            # ghi suites/FROZEN.sha256
    python scripts/compute_frozen_hash.py --check    # mã thoát 1 khi có file lệch

Danh sách ghim chỉ gồm phần lõi: bộ chuẩn hóa, cách chấm, định nghĩa suite, script tải (nó
quyết định cột tham chiếu, mã câu, cụm bootstrap và cách đổi audio), hợp đồng adapter, phép
kiểm streaming, mã kiểm tra luật thắng và văn bản luật. Phần sinh bản chép lời (`run_model.py`,
sổ đăng ký adapter) đứng ngoài: nó đổi được bản chép lời của một model, và bản chép lời nào
cũng được công bố để chấm lại. Adapter của từng model, bảng
thành viên hạng và bảng "có train cùng miền" không nằm trong danh sách, vì thêm một model
không được làm đổi luật. Hai trường `primary_metric` và `primary_metric_chosen_on` của file
suite được bỏ ra trước khi băm: chúng được điền ở bước ghim thứ hai.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH_ROOT))
from vi_asr_bench.suite import frozen_suite_text  # noqa: E402

FROZEN_FILE = BENCH_ROOT / "suites" / "FROZEN.sha256"
FROZEN_PATHS = [
    "vi_asr_bench/text_normalize.py",
    "vi_asr_bench/number_words.py",
    "vi_asr_bench/scoring.py",
    "vi_asr_bench/suite.py",
    "vi_asr_bench/hyps_io.py",
    "vi_asr_bench/probe_streaming.py",
    "vi_asr_bench/adapters/base.py",
    "eval.py",
    "check_win_rule.py",
    "scripts/download_test_sets.py",
    "docs/benchmark-rules.md",
]
FROZEN_SUITES = ["suites/vi-asr.yaml", "suites/vi-asr-dev.yaml"]


def current_hashes() -> dict[str, str]:
    hashes = {path: hashlib.sha256((BENCH_ROOT / path).read_bytes()).hexdigest() for path in FROZEN_PATHS}
    for path in FROZEN_SUITES:
        hashes[path] = hashlib.sha256(frozen_suite_text(BENCH_ROOT / path).encode("utf-8")).hexdigest()
    return hashes


def recorded_hashes() -> dict[str, str]:
    recorded = {}
    for line in FROZEN_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, path = line.split(maxsplit=1)
            recorded[path] = digest
    return recorded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    current = current_hashes()
    if not args.check:
        FROZEN_FILE.write_text("".join(f"{digest}  {path}\n" for path, digest in current.items()), encoding="utf-8")
        print(f"Đã ghi {len(current)} mã băm vào {FROZEN_FILE.relative_to(BENCH_ROOT)}")
        return 0

    if not FROZEN_FILE.exists():
        print(f"Chưa có {FROZEN_FILE.relative_to(BENCH_ROOT)}: luật chưa được ghim.", file=sys.stderr)
        return 1
    recorded = recorded_hashes()
    changed = sorted(path for path in set(current) | set(recorded) if current.get(path) != recorded.get(path))
    for path in changed:
        print(f"LỆCH: {path}", file=sys.stderr)
    if not changed:
        print(f"{len(current)} file đã ghim đều khớp.")
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
