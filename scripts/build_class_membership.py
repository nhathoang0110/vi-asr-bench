#!/usr/bin/env python3
"""Sinh bảng thành viên hạng nhanh/streaming từ các file kết quả của phép kiểm streaming.

    python scripts/build_class_membership.py [--results results]

Mỗi model đã chạy `probe_streaming` có một dòng: số tham số, phép kiểm có đạt không và ở cỡ
chunk nào. Bảng không chứa điểm số nào, nên dựng được trước khi chấm. `check_win_rule.py` đọc
bảng này và đối chiếu lại từng dòng với file kết quả của phép kiểm.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))
from check_win_rule import in_class  # noqa: E402
from vi_asr_bench.hyps_io import results_dir  # noqa: E402

HEADER = """\
# Bảng thành viên hạng nhanh/streaming. File này do scripts/build_class_membership.py sinh ra từ
# results/streaming-probe/; đừng sửa tay. Tiêu chí của hạng nằm ở docs/benchmark-rules.md, mục 7.
"""


def build(results: Path) -> dict:
    probe_files = sorted((results / "streaming-probe").glob("*.json"))
    if not probe_files:
        raise SystemExit(f"không có kết quả phép kiểm nào trong {results / 'streaming-probe'}")
    models = {}
    for path in probe_files:
        probe = json.loads(path.read_text(encoding="utf-8"))
        entry = {"param_count": probe["param_count"],
                 "streaming_probe": {"passed": probe["passed"], "chunk_s": probe["chunk_s"],
                                     "reason": probe["reason"]}}
        entry["in_class"] = in_class(entry)
        models[probe["model_id"]] = entry
    return {"models": models}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=BENCH / "suites" / "class-membership.yaml")
    args = parser.parse_args()

    table = build(args.results or results_dir())
    args.out.write_text(HEADER + yaml.safe_dump(table, allow_unicode=True, sort_keys=True), encoding="utf-8")
    members = [model for model, entry in table["models"].items() if entry["in_class"]]
    print(f"{len(table['models'])} model, trong hạng: {', '.join(members) or 'không có'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
