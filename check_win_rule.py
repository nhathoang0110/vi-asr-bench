#!/usr/bin/env python3
"""Kiểm tra luật thắng của benchmark cho một model.

Năm điều kiện, đều tính bằng số chính (`primary_metric`) của suite test:

1. Model thuộc hạng nhanh/streaming: không quá 400 triệu tham số và qua phép kiểm streaming
   với chunk không quá 1 giây.
2. Trung bình nhóm A (offline) thấp nhất trong hạng.
3. Trung bình nhóm B (offline) thấp nhất trong hạng.
4. Ở mỗi nhóm, khoảng tin cậy bootstrap 95% của hiệu so với model đứng nhì trong hạng nằm
   hoàn toàn dưới 0.
5. Model đã qua phép kiểm streaming ở chunk không quá 0,48 giây, và trung bình nhóm A của nó
   ở chế độ `streaming-0.48` không cao hơn của model stream được tốt nhất trong số các model
   khác của hạng, mỗi model ở cỡ chunk nó đã qua phép kiểm.

Bảng thành viên hạng (`class-membership.yaml`) nằm cạnh file suite. Mỗi dòng của nó được đối
chiếu với file kết quả của phép kiểm streaming trong `results/streaming-probe/`.

    python check_win_rule.py --model eliana-asr-1.0-vi

Mã thoát: 0 đạt, 1 không đạt, 2 chưa đủ dữ liệu để kết luận.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vi_asr_bench.hyps_io import load_scores, results_dir, streaming_mode  # noqa: E402
from vi_asr_bench.scoring import SetScores, group_average, paired_bootstrap  # noqa: E402
from vi_asr_bench.suite import Suite, load_suite, suite_path  # noqa: E402

MAX_PARAMS = 400_000_000
MAX_CHUNK_SECONDS = 1.0
WIN_GROUPS = ("A", "B")
STREAMING_CHUNK_SECONDS = 0.48
STREAMING_MODE = streaming_mode(STREAMING_CHUNK_SECONDS)

# (model, chế độ) -> điểm trên các tập đã có kết quả.
ScoreLoader = Callable[[str, str], SetScores]


class NotEnoughData(Exception):
    """Thiếu kết quả hoặc cấu hình nên chưa kết luận được."""


@dataclass(frozen=True)
class Condition:
    name: str
    passed: bool
    detail: str


def in_class(entry: dict | None) -> bool:
    """Một dòng của bảng thành viên hạng có thỏa tiêu chí hạng hay không."""
    if not entry:
        return False
    probe = entry.get("streaming_probe") or {}
    params = entry.get("param_count")
    chunk = probe.get("chunk_s")
    return bool(
        params is not None and params <= MAX_PARAMS
        and probe.get("passed") is True
        and chunk is not None and 0 < chunk <= MAX_CHUNK_SECONDS
    )


def _probed_mode(entry: dict) -> str:
    return streaming_mode(entry["streaming_probe"]["chunk_s"])


def _group_averages(suite: Suite, models: list[str], mode_of: Callable[[str], str], group: str,
                    metric: str, loader: ScoreLoader) -> tuple[dict[str, float], dict[str, SetScores]]:
    averages, loaded = {}, {}
    for model in models:
        scores = loader(model, mode_of(model))
        try:
            averages[model] = group_average(suite, group, scores, metric)
        except KeyError as err:
            raise NotEnoughData(f"{model} ở chế độ {mode_of(model)}: {err.args[0]}") from None
        loaded[model] = scores
    return averages, loaded


def evaluate(candidate: str, suite: Suite, membership: dict[str, dict], loader: ScoreLoader) -> list[Condition]:
    """Kiểm năm điều kiện."""
    metric = suite.primary_metric
    if metric is None:
        raise NotEnoughData(f"suite {suite.name} chưa có primary_metric")
    entry = membership.get(candidate)
    if entry is None:
        raise NotEnoughData(f"{candidate} chưa có trong bảng thành viên hạng; chạy phép kiểm streaming trước")

    if not in_class(entry):
        return [Condition("thuộc hạng nhanh/streaming", False,
                          f"tham số: {entry.get('param_count')}, phép kiểm streaming: {entry.get('streaming_probe')}")]
    probed_chunk = entry["streaming_probe"]["chunk_s"]
    conditions = [Condition("thuộc hạng nhanh/streaming", True,
                            f"{entry['param_count'] / 1e6:.0f} triệu tham số, "
                            f"qua phép kiểm với chunk {probed_chunk:g} giây")]

    members = sorted(model for model, item in membership.items() if in_class(item))
    rivals = [model for model in members if model != candidate]
    if not rivals:
        raise NotEnoughData("hạng không có model nào khác để so")

    bootstrap_conditions = []
    for group in WIN_GROUPS:
        averages, loaded = _group_averages(suite, members, lambda _: "offline", group, metric, loader)
        runner_up = min(rivals, key=lambda model: (averages[model], model))
        lowest = averages[candidate] < averages[runner_up]
        conditions.append(Condition(
            f"trung bình nhóm {group} thấp nhất trong hạng", lowest,
            f"{candidate} {averages[candidate]:.2f}% so với đứng nhì {runner_up} {averages[runner_up]:.2f}%"))
        try:
            ci = paired_bootstrap(suite, group, metric, loaded[candidate], loaded[runner_up])
        except ValueError as err:
            raise NotEnoughData(f"không so được với {runner_up} ở nhóm {group}: {err}") from None
        bootstrap_conditions.append(Condition(
            f"khoảng tin cậy 95% ở nhóm {group} không chứa 0", ci.ci_high < 0,
            f"hiệu so với {runner_up}: {ci.diff:+.2f} điểm, khoảng [{ci.ci_low:+.2f}, {ci.ci_high:+.2f}], "
            f"tập ít cụm nhất có {ci.fewest_clusters} cụm"))
    conditions += bootstrap_conditions

    if probed_chunk > STREAMING_CHUNK_SECONDS:
        conditions.append(Condition(
            "streaming 0,48 giây không kém model tham chiếu", False,
            f"{candidate} mới qua phép kiểm ở chunk {probed_chunk:g} giây, chưa ở {STREAMING_CHUNK_SECONDS:g} giây"))
        return conditions
    candidate_streaming, _ = _group_averages(suite, [candidate], lambda _: STREAMING_MODE, "A", metric, loader)
    others, _ = _group_averages(suite, rivals, lambda model: _probed_mode(membership[model]), "A", metric, loader)
    reference_name = min(others, key=lambda model: (others[model], model))
    reference_value = others[reference_name]
    conditions.append(Condition(
        "streaming 0,48 giây không kém model tham chiếu", candidate_streaming[candidate] <= reference_value,
        f"{candidate} {candidate_streaming[candidate]:.2f}% ở {STREAMING_MODE} so với model stream được tốt nhất "
        f"còn lại trong hạng {reference_name} {reference_value:.2f}% ở {_probed_mode(membership[reference_name])}"))
    return conditions


def load_membership(suite_file: Path) -> dict[str, dict]:
    """Bảng thành viên hạng."""
    path = suite_file.parent / "class-membership.yaml"
    if not path.exists():
        raise NotEnoughData(f"chưa có {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return raw.get("models") or {}


def verify_against_probe_results(membership: dict[str, dict], results: Path) -> None:
    """Mỗi model được ghi là qua phép kiểm phải có file kết quả của phép kiểm, khớp từng số."""
    for model, entry in membership.items():
        claimed = entry.get("streaming_probe") or {}
        if claimed.get("passed") is not True:
            continue
        path = results / "streaming-probe" / f"{model}.json"
        if not path.exists():
            raise NotEnoughData(f"bảng thành viên hạng ghi {model} qua phép kiểm nhưng không có {path}")
        recorded = json.loads(path.read_text(encoding="utf-8"))
        if (recorded.get("passed") is not True or recorded.get("chunk_s") != claimed.get("chunk_s")
                or recorded.get("param_count") != entry.get("param_count")):
            raise NotEnoughData(f"dòng của {model} trong bảng thành viên hạng không khớp {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--suite", default="vi-asr")
    parser.add_argument("--results", type=Path, default=None)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--json", action="store_true", help="in kết quả dạng JSON")
    args = parser.parse_args(argv)

    suite = load_suite(args.suite)
    results = args.results or results_dir()
    try:
        membership = load_membership(suite_path(args.suite))
        verify_against_probe_results(membership, results)
        conditions = evaluate(args.model, suite, membership,
                              lambda model, mode: load_scores(suite, model, mode, results, args.root))
    except NotEnoughData as err:
        print(f"CHƯA KẾT LUẬN ĐƯỢC: {err}", file=sys.stderr)
        return 2

    passed = all(condition.passed for condition in conditions)
    if args.json:
        print(json.dumps({"model": args.model, "suite": suite.name, "metric": suite.primary_metric,
                          "passed": passed, "conditions": [asdict(c) for c in conditions]},
                         indent=2, ensure_ascii=False))
    else:
        print(f"Luật thắng cho {args.model} trên suite {suite.name}, số chính: {suite.primary_metric}")
        for condition in conditions:
            print(f"  [{'ĐẠT' if condition.passed else 'KHÔNG'}] {condition.name}: {condition.detail}")
        print("KẾT QUẢ: ĐẠT" if passed else "KẾT QUẢ: KHÔNG ĐẠT")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
