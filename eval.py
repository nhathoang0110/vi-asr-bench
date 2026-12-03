#!/usr/bin/env python3
"""Chấm một model trên một suite và in bảng xếp hạng.

    python eval.py --model phowhisper-large --suite vi-asr
    python eval.py --model phowhisper-large --suite vi-asr --rescore-only
    python eval.py --suite vi-asr --compare model-a model-b

Không có `--rescore-only` thì model được chạy trước (câu đã có kết quả được bỏ qua), rồi mọi
model đang có kết quả ở chế độ đó được chấm lại và in chung một bảng. Bảng luôn có cả hai
cách tính số: `full` và `digit_free`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vi_asr_bench.hyps_io import load_scores, results_dir, streaming_chunk_seconds  # noqa: E402
from vi_asr_bench.scoring import SetScores, paired_bootstrap, pooled_wer  # noqa: E402
from vi_asr_bench.suite import METRICS, Suite, load_suite  # noqa: E402


def models_with_results(mode: str, results: Path) -> list[str]:
    found = set()
    for kind in ("hyps", "private-hyps", "errors"):
        base = results / kind
        if base.is_dir():
            found.update(path.name for path in base.iterdir() if (path / mode).is_dir())
    return sorted(found)


def _cell(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


def unit_row(suite: Suite, group: str, scores: SetScores, metric: str) -> tuple[list[float | None], float | None]:
    """WER từng đơn vị của nhóm (None khi thiếu kết quả) và trung bình nhóm (None khi chưa đủ)."""
    values: list[float | None] = []
    for set_names in suite.units(group).values():
        if all(name in scores for name in set_names):
            values.append(pooled_wer([scores[name] for name in set_names], metric))
        else:
            values.append(None)
    average = None if any(value is None for value in values) else sum(values) / len(values)
    return values, average


def leaderboard(suite: Suite, mode: str, all_scores: dict[str, SetScores], metric: str) -> str:
    lines = [f"### {suite.name}, chế độ {mode}, cách tính {metric} (WER %, đếm theo âm tiết)", ""]
    header = ["model"]
    for group in suite.groups():
        header += list(suite.units(group)) + [f"TB nhóm {group}"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|")

    rows = []
    for model, scores in all_scores.items():
        cells, sort_key = [model], []
        for group in suite.groups():
            values, average = unit_row(suite, group, scores, metric)
            cells += [_cell(value) for value in values] + [_cell(average)]
            sort_key.append(float("inf") if average is None else average)
        rows.append((sort_key, cells))
    for _, cells in sorted(rows):
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def comparison(suite: Suite, mode: str, model_a: str, model_b: str,
               scores_a: SetScores, scores_b: SetScores) -> str:
    lines = [f"### {model_a} so với {model_b}, chế độ {mode}",
             "Hiệu trung bình nhóm (âm nghĩa là model đứng trước tốt hơn), khoảng tin cậy bootstrap cặp đôi 95%.", ""]
    for group in suite.groups():
        for metric in METRICS:
            try:
                result = paired_bootstrap(suite, group, metric, scores_a, scores_b)
            except (KeyError, ValueError) as err:
                lines.append(f"- nhóm {group}, {metric}: chưa đủ kết quả ({err.args[0]})")
                continue
            verdict = "không chứa 0" if result.excludes_zero else "chứa 0"
            lines.append(f"- nhóm {group}, {metric}: {result.diff:+.2f} điểm, "
                         f"khoảng [{result.ci_low:+.2f}, {result.ci_high:+.2f}], {verdict}; "
                         f"tập ít cụm nhất có {result.fewest_clusters} cụm")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=None, help="model cần chạy rồi chấm")
    parser.add_argument("--suite", required=True)
    parser.add_argument("--mode", default="offline", help="offline hoặc streaming-<giây>")
    parser.add_argument("--rescore-only", action="store_true", help="không chạy model, chỉ chấm kết quả đã có")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"), default=None)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--results", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.model is None and args.compare is None and not args.rescore_only:
        parser.error("cần --model, --compare, hoặc --rescore-only")
    suite = load_suite(args.suite)
    streaming_chunk_seconds(args.mode)
    results = args.results or results_dir()

    if args.model and not args.rescore_only:
        from vi_asr_bench.run_model import main as run_model

        run_args = ["--model", args.model, "--suite", args.suite, "--mode", args.mode, "--results", str(results)]
        if args.root:
            run_args += ["--root", str(args.root)]
        run_model(run_args)

    if args.compare:
        model_a, model_b = args.compare
        print(comparison(suite, args.mode, model_a, model_b,
                         load_scores(suite, model_a, args.mode, results, args.root),
                         load_scores(suite, model_b, args.mode, results, args.root)))
        return 0

    models = models_with_results(args.mode, results)
    if args.model and args.model not in models:
        print(f"Chưa có kết quả của {args.model} ở chế độ {args.mode} trong {results}.", file=sys.stderr)
        return 1
    if not models:
        print(f"Chưa có kết quả nào ở chế độ {args.mode} trong {results}.", file=sys.stderr)
        return 1
    all_scores = {model: load_scores(suite, model, args.mode, results, args.root) for model in models}
    for metric in METRICS:
        print(leaderboard(suite, args.mode, all_scores, metric))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
