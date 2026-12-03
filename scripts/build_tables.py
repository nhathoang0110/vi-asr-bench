#!/usr/bin/env python3
"""Dựng bảng xếp hạng dạng Markdown từ các kết quả đã có, cho cả hai cách tính số.

    python scripts/build_tables.py --suite vi-asr --out results/tables/vi-asr-suite-v1.md

Khác bảng của `eval.py` ở hai điểm trình bày, không ở điểm số: cột "hạng" đánh dấu model thuộc
hạng nhanh/streaming (theo `suites/class-membership.yaml`), và dấu † đứng sau WER của đơn vị mà
tác giả model công bố có train trên cùng nguồn (theo `suites/train-overlap.yaml`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))
from eval import models_with_results, unit_row  # noqa: E402
from vi_asr_bench.hyps_io import load_scores, results_dir  # noqa: E402
from vi_asr_bench.suite import METRICS, Suite, load_suite  # noqa: E402

FLAG = "†"


def _load_yaml(name: str) -> dict:
    path = BENCH / "suites" / name
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.exists() else {}


def modes_with_results(results: Path) -> list[str]:
    found = set()
    for kind in ("hyps", "private-hyps", "errors"):
        found.update(path.name for path in (results / kind).glob("*/*") if path.is_dir())
    return sorted(found, key=lambda mode: (mode != "offline", mode))


def table(suite: Suite, mode: str, metric: str, all_scores: dict, membership: dict, overlaps: dict) -> str:
    header = ["model", "tham số (triệu)", "hạng"]
    for group in suite.groups():
        header += list(suite.units(group)) + [f"TB nhóm {group}"]
    lines = [f"### Chế độ {mode}, cách tính `{metric}` (WER %, đếm theo âm tiết)", "",
             "| " + " | ".join(header) + " |", "|---|---:|:---:|" + "---:|" * (len(header) - 3)]
    rows = []
    for model, scores in all_scores.items():
        entry = membership.get(model) or {}
        params = entry.get("param_count")
        cells = [model, "—" if params is None else f"{params / 1e6:.0f}", "✓" if entry.get("in_class") else ""]
        sort_key = []
        for group in suite.groups():
            values, average = unit_row(suite, group, scores, metric)
            for unit, value in zip(suite.units(group), values):
                flag = FLAG if unit in overlaps.get(model, {}) else ""
                cells.append("—" if value is None else f"{value:.2f}{flag}")
            cells.append("—" if average is None else f"**{average:.2f}**")
            sort_key.append(float("inf") if average is None else average)
        rows.append((sort_key, cells))
    lines += ["| " + " | ".join(cells) + " |" for _, cells in sorted(rows)]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--results", type=Path, default=None)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None, help="mặc định: in ra màn hình")
    args = parser.parse_args()

    suite = load_suite(args.suite)
    results = args.results or results_dir()
    membership = _load_yaml("class-membership.yaml").get("models") or {}
    overlap_file = _load_yaml("train-overlap.yaml")
    overlaps = overlap_file.get("overlaps") or {}
    parts = [f"# Bảng xếp hạng suite `{suite.name}`", "",
             "Mọi model được chạy lại bằng harness này, giải mã mặc định của tác giả, không dùng mô hình ngôn ngữ ngoài. "
             "Cột hạng: ✓ là model không quá 400 triệu tham số và qua phép kiểm streaming. "
             f"Dấu {FLAG}: tác giả công bố có train trên cùng nguồn với tập đó. "
             "Dấu —: chưa có kết quả. Trung bình nhóm chỉ được tính khi đủ mọi đơn vị.", ""]
    for mode in modes_with_results(results):
        all_scores = {model: load_scores(suite, model, mode, results, args.root)
                      for model in models_with_results(mode, results)}
        all_scores = {model: scores for model, scores in all_scores.items() if scores}
        if not all_scores:
            continue
        for metric in METRICS:
            parts += [table(suite, mode, metric, all_scores, membership, overlaps), ""]
    shown = {model for mode in modes_with_results(results) for model in models_with_results(mode, results)}
    undisclosed = [model for model in (overlap_file.get("undisclosed") or {}) if model in shown]
    if undisclosed:
        parts += ["Model không công bố dữ liệu train, nên không gắn cờ được: " + ", ".join(sorted(undisclosed)) + ".", ""]
    text = "\n".join(parts)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
