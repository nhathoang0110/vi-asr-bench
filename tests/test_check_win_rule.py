"""Kiểm thử luật thắng trên điểm số dựng sẵn, viết trước khi có bất kỳ điểm số thật nào."""

import json

import pytest
import yaml

import check_win_rule
from check_win_rule import NotEnoughData, evaluate, in_class
from vi_asr_bench import hyps_io
from vi_asr_bench.scoring import UtteranceScore
from vi_asr_bench.suite import SetSpec, Suite

SETS = {"a1": ("A", "a1"), "a2": ("A", "a2"), "b1": ("B", "b1"), "b2": ("B", "block"), "b3": ("B", "block")}
UTTERANCES = 400


def make_suite(primary_metric="full") -> Suite:
    specs = {
        name: SetSpec(name=name, group=group, unit=unit, repo="x/y", revision="0" * 40, split="test",
                      license="test", gated=False, no_redistribution=False, publish_hyps=True,
                      expected_utterances=UTTERANCES, source={})
        for name, (group, unit) in SETS.items()
    }
    return Suite(name="toy", version=1, data_subdir="test", primary_metric=primary_metric,
                 primary_metric_chosen_on="2026-12-05" if primary_metric else None, sets=specs)


def set_scores(error_rate_percent: float, phase: int = 0) -> list[UtteranceScore]:
    """Một tập 400 câu, mỗi câu 10 âm tiết; lỗi rải đều để đạt đúng tỷ lệ yêu cầu."""
    total_errors = round(error_rate_percent / 100 * UTTERANCES * 10)
    base, extra = divmod(total_errors, UTTERANCES)
    return [UtteranceScore(f"u{i}", 10, base + (1 if (i + phase) % UTTERANCES < extra else 0), 0, 0, True)
            for i in range(UTTERANCES)]


def model_scores(group_a: float, group_b: float, phase: int = 0) -> dict:
    return {name: set_scores(group_a if group == "A" else group_b, phase) for name, (group, _) in SETS.items()}


def member(params=300e6, passed=True, chunk=0.48) -> dict:
    return {"param_count": int(params), "streaming_probe": {"passed": passed, "chunk_s": chunk}}


def loader_from(table: dict):
    return lambda model, mode: table.get((model, mode), {})


MEMBERSHIP = {
    "candidate": member(),
    "rival-ctc": member(356e6),
    "zipformer": member(68e6, chunk=0.64),
    "big-offline": member(600e6, passed=False, chunk=None),
}


def base_table() -> dict:
    return {
        ("candidate", "offline"): model_scores(5.0, 8.0),
        ("candidate", "streaming-0.48"): model_scores(6.0, 9.0),
        ("rival-ctc", "offline"): model_scores(7.0, 11.0, phase=7),
        ("rival-ctc", "streaming-0.48"): model_scores(7.5, 12.0, phase=7),
        ("zipformer", "offline"): model_scores(7.5, 10.0, phase=13),
        ("zipformer", "streaming-0.64"): model_scores(8.5, 11.0, phase=13),
        # Model ngoài hạng tốt hơn mọi model trong hạng: không được ảnh hưởng tới luật thắng.
        ("big-offline", "offline"): model_scores(3.0, 5.0),
    }


def verdict(conditions) -> bool:
    return all(condition.passed for condition in conditions)


def test_class_criteria():
    assert in_class(member())
    assert in_class(member(400e6, chunk=1.0))
    assert not in_class(member(400e6 + 1))
    assert not in_class(member(passed=False))
    assert not in_class(member(chunk=1.5))
    assert not in_class({"param_count": None, "streaming_probe": {"passed": True, "chunk_s": 0.48}})
    assert not in_class(None)


def test_win():
    conditions = evaluate("candidate", make_suite(), MEMBERSHIP, loader_from(base_table()))
    assert len(conditions) == 6          # hạng; nhóm A; nhóm B; khoảng tin cậy A; khoảng tin cậy B; streaming
    assert verdict(conditions), conditions


def test_loses_group_b():
    table = base_table()
    table[("zipformer", "offline")] = model_scores(7.5, 7.0, phase=13)
    conditions = evaluate("candidate", make_suite(), MEMBERSHIP, loader_from(table))
    failed = [c.name for c in conditions if not c.passed]
    assert not verdict(conditions)
    assert "trung bình nhóm B thấp nhất trong hạng" in failed
    assert "trung bình nhóm A thấp nhất trong hạng" not in failed


def test_interval_contains_zero():
    table = base_table()
    # Đứng nhì kém hơn rất ít: vẫn thấp nhất, nhưng khoảng tin cậy phủ qua 0.
    table[("rival-ctc", "offline")] = model_scores(5.05, 11.0, phase=7)
    conditions = evaluate("candidate", make_suite(), MEMBERSHIP, loader_from(table))
    by_name = {c.name: c for c in conditions}
    assert by_name["trung bình nhóm A thấp nhất trong hạng"].passed
    assert not by_name["khoảng tin cậy 95% ở nhóm A không chứa 0"].passed
    assert not verdict(conditions)


def test_over_parameter_cap():
    membership = {**MEMBERSHIP, "candidate": member(450e6)}
    conditions = evaluate("candidate", make_suite(), membership, loader_from(base_table()))
    assert [c.passed for c in conditions] == [False]


def test_candidate_missing_from_membership_is_not_a_verdict():
    with pytest.raises(NotEnoughData, match="chưa có trong bảng thành viên hạng"):
        evaluate("unknown", make_suite(), MEMBERSHIP, loader_from(base_table()))


def test_candidate_probed_only_at_a_larger_chunk_fails_streaming_condition():
    membership = {**MEMBERSHIP, "candidate": member(chunk=0.64)}
    conditions = evaluate("candidate", make_suite(), membership, loader_from(base_table()))
    assert not conditions[-1].passed and "0.64" in conditions[-1].detail
    assert all(c.passed for c in conditions[:-1])


def test_streaming_condition_uses_best_streamable_rival():
    """Điều kiện 5 so với model stream được tốt nhất còn lại trong hạng, ở cỡ chunk nó đã qua phép kiểm."""
    conditions = evaluate("candidate", make_suite(), MEMBERSHIP, loader_from(base_table()))
    assert verdict(conditions)
    assert "rival-ctc" in conditions[-1].detail and "streaming-0.48" in conditions[-1].detail

    table = base_table()
    table[("zipformer", "streaming-0.64")] = model_scores(7.0, 11.0, phase=13)
    conditions = evaluate("candidate", make_suite(), MEMBERSHIP, loader_from(table))
    assert verdict(conditions)
    assert "zipformer" in conditions[-1].detail and "streaming-0.64" in conditions[-1].detail

    table[("zipformer", "streaming-0.64")] = model_scores(5.9, 11.0, phase=13)
    table[("candidate", "streaming-0.48")] = model_scores(6.0, 9.0)
    conditions = evaluate("candidate", make_suite(), MEMBERSHIP, loader_from(table))
    assert not conditions[-1].passed and all(c.passed for c in conditions[:-1])


def test_rival_without_streaming_results_is_not_a_verdict():
    table = base_table()
    del table[("rival-ctc", "streaming-0.48")]
    with pytest.raises(NotEnoughData, match="rival-ctc"):
        evaluate("candidate", make_suite(), MEMBERSHIP, loader_from(table))


def test_streaming_worse_than_best_rival_fails():
    table = base_table()
    table[("candidate", "streaming-0.48")] = model_scores(8.0, 9.0)
    conditions = evaluate("candidate", make_suite(), MEMBERSHIP, loader_from(table))
    assert not conditions[-1].passed and "rival-ctc" in conditions[-1].detail


def test_incomplete_results_are_not_a_verdict():
    table = base_table()
    del table[("zipformer", "offline")]["b3"]
    with pytest.raises(NotEnoughData, match="zipformer"):
        evaluate("candidate", make_suite(), MEMBERSHIP, loader_from(table))

    partial_rival = base_table()
    del partial_rival[("rival-ctc", "streaming-0.48")]["a2"]
    with pytest.raises(NotEnoughData, match="rival-ctc"):
        evaluate("candidate", make_suite(), MEMBERSHIP, loader_from(partial_rival))


def test_primary_metric_must_be_chosen():
    with pytest.raises(NotEnoughData, match="primary_metric"):
        evaluate("candidate", make_suite(primary_metric=None), MEMBERSHIP, loader_from(base_table()))


def test_metric_choice_changes_which_utterances_count():
    table = base_table()
    # Ở mọi câu có chữ số, candidate sai nặng; digit_free bỏ các câu đó nên candidate vẫn thắng.
    digits = [UtteranceScore(f"d{i}", 10, 10, 0, 0, False) for i in range(100)]
    table[("candidate", "offline")] = {name: scores + digits for name, scores in table[("candidate", "offline")].items()}
    for key in list(table):
        if key != ("candidate", "offline"):
            clean = [UtteranceScore(f"d{i}", 10, 0, 0, 0, False) for i in range(100)]
            table[key] = {name: scores + clean for name, scores in table[key].items()}
    assert verdict(evaluate("candidate", make_suite("digit_free"), MEMBERSHIP, loader_from(table)))
    assert not verdict(evaluate("candidate", make_suite("full"), MEMBERSHIP, loader_from(table)))


def test_command_line_reads_suite_directory(tmp_path, capsys):
    """Chạy cả đường: file suite, bảng thành viên hạng cạnh nó, manifest và bản chép lời trên đĩa."""
    suite_file = tmp_path / "suites" / "toy.yaml"
    suite_file.parent.mkdir()
    sets = {name: {"group": group, "unit": unit, "repo": "x/y", "revision": "0" * 40, "split": "test",
                   "license": "test", "gated": False, "no_redistribution": False, "publish_hyps": True,
                   "expected_utterances": 30, "source": {}} for name, (group, unit) in SETS.items()}
    suite_file.write_text(yaml.safe_dump({"suite": "toy", "version": 1, "data_subdir": "test",
                                          "primary_metric": "full", "primary_metric_chosen_on": "2026-12-05",
                                          "sets": sets}), encoding="utf-8")
    (suite_file.parent / "class-membership.yaml").write_text(yaml.safe_dump({"models": {
        "candidate": member(), "rival-ctc": member(356e6)}}), encoding="utf-8")

    from vi_asr_bench.suite import load_suite
    suite = load_suite(str(suite_file))
    root, results = tmp_path / "data", tmp_path / "results"
    reference = "một hai ba bốn năm sáu bảy tám chín mười"
    for name in SETS:
        directory = suite.set_dir(name, root)
        directory.mkdir(parents=True)
        with open(directory / "manifest.jsonl", "w", encoding="utf-8") as handle:
            for i in range(30):
                handle.write(json.dumps({"id": f"u{i}", "audio": "x.flac", "seconds": 1.0,
                                         "ref_raw": reference, "cluster": None}, ensure_ascii=False) + "\n")
        for model, mode, wrong_every in (("candidate", "offline", 0), ("candidate", "streaming-0.48", 6),
                                         ("rival-ctc", "offline", 2),
                                         ("rival-ctc", "streaming-0.48", 2)):
            rows = [{"id": f"u{i}", "seconds": 1.0,
                     "hyp_raw": "một hai ba bốn năm sáu bảy tám chín" if wrong_every and i % wrong_every == 0 else reference}
                    for i in range(30)]
            hyps_io.append_hyps(hyps_io.hyps_path(suite, model, mode, name, results), rows)

    argv = ["--suite", str(suite_file), "--results", str(results), "--root", str(root)]
    # Bảng hạng ghi hai model qua phép kiểm nhưng chưa có file kết quả của phép kiểm.
    assert check_win_rule.main(["--model", "candidate", *argv]) == 2
    capsys.readouterr()
    probe_dir = results / "streaming-probe"
    probe_dir.mkdir()
    for model, params in (("candidate", 300_000_000), ("rival-ctc", 356_000_000)):
        (probe_dir / f"{model}.json").write_text(json.dumps(
            {"model_id": model, "chunk_s": 0.48, "passed": True, "param_count": params}), encoding="utf-8")
    assert check_win_rule.main(["--model", "candidate", *argv]) == 0
    assert "KẾT QUẢ: ĐẠT" in capsys.readouterr().out
    assert check_win_rule.main(["--model", "rival-ctc", *argv]) == 1
    assert check_win_rule.main(["--model", "candidate", "--json", *argv]) == 0
    assert json.loads(capsys.readouterr().out.split("KẾT QUẢ: KHÔNG ĐẠT")[-1])["passed"] is True

    # Một tập thiếu bản chép lời: chưa kết luận (mã 2), không phải "không đạt".
    rival_file = hyps_io.hyps_path(suite, "rival-ctc", "offline", "b1", results)
    kept = rival_file.read_text(encoding="utf-8")
    rival_file.write_text("".join(kept.splitlines(keepends=True)[:-1]), encoding="utf-8")
    assert check_win_rule.main(["--model", "candidate", *argv]) == 2
    rival_file.write_text(kept, encoding="utf-8")

    # File kết quả của phép kiểm không khớp bảng hạng.
    (probe_dir / "candidate.json").write_text(json.dumps(
        {"model_id": "candidate", "chunk_s": 0.96, "passed": True, "param_count": 300_000_000}), encoding="utf-8")
    assert check_win_rule.main(["--model", "candidate", *argv]) == 2

    (suite_file.parent / "class-membership.yaml").unlink()
    assert check_win_rule.main(["--model", "candidate", *argv]) == 2
