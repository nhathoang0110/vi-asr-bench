"""Kiểm thử phần chấm: đếm lỗi, hai cách tính số, trung bình theo đơn vị, bootstrap, file kết quả."""

import json

import pytest

from vi_asr_bench import hyps_io
from vi_asr_bench.scoring import (
    UtteranceScore,
    group_average,
    paired_bootstrap,
    pooled_wer,
    score_set,
    score_utterance,
    set_wer,
    unit_wers,
)
from vi_asr_bench.suite import SetSpec, Suite, Utterance


def make_suite(sets: dict[str, tuple[str, str, bool]], expected_utterances: int = 0) -> Suite:
    """sets: tên tập -> (nhóm, đơn vị, publish_hyps)."""
    specs = {
        name: SetSpec(name=name, group=group, unit=unit, repo="x/y", revision="0" * 40, split="test",
                      license="test", gated=False, no_redistribution=not publish, publish_hyps=publish,
                      expected_utterances=expected_utterances, source={})
        for name, (group, unit, publish) in sets.items()
    }
    return Suite(name="toy", version=1, data_subdir="test", primary_metric=None,
                 primary_metric_chosen_on=None, sets=specs)


def scores(errors_and_lengths, cluster=None, prefix="u"):
    return [UtteranceScore(f"{prefix}{i}", length, errors, 0, 0, True, cluster(i) if cluster else None)
            for i, (errors, length) in enumerate(errors_and_lengths)]


# ---------------------------------------------------------------- đếm lỗi từng câu

def test_perfect_match_after_normalization():
    score = score_utterance("a", "Xin chào, Việt Nam!", "xin chào việt nam")
    assert (score.errors, score.ref_len) == (0, 4)


def test_substitution_deletion_insertion():
    assert score_utterance("a", "một hai ba", "một bốn ba").substitutions == 1
    assert score_utterance("a", "một hai ba", "một ba").deletions == 1
    assert score_utterance("a", "một hai ba", "một hai hai ba").insertions == 1


def test_empty_hypothesis_counts_all_deletions():
    score = score_utterance("a", "một hai ba", "")
    assert (score.deletions, score.errors) == (3, 3)


def test_empty_reference_is_not_counted():
    score = score_utterance("a", "...", "có chữ thừa")
    assert (score.ref_len, score.errors) == (0, 0)
    assert pooled_wer([[score, score_utterance("b", "một hai", "một ba")]], "full") == 50.0


def test_digits_and_words_are_equivalent():
    assert score_utterance("a", "có 25 người", "có hai mươi lăm người").errors == 0
    assert score_utterance("a", "có hai mươi lăm người", "có 25 người").errors == 0
    assert score_utterance("a", "năm 2024", "năm hai nghìn không trăm hai mươi tư").errors == 0


def test_digit_free_flag_follows_raw_reference():
    assert score_utterance("a", "có 25 người", "x").digit_free is False
    assert score_utterance("a", "có hai mươi lăm người", "25").digit_free is True


def test_score_set_requires_every_hypothesis():
    utterances = [Utterance("a", None, 1.0, "một", None), Utterance("b", None, 1.0, "hai", None)]
    with pytest.raises(ValueError, match="thiếu bản chép lời"):
        score_set(utterances, {"a": "một"})
    assert [s.errors for s in score_set(utterances, {"a": "một", "b": "ba"})] == [0, 1]


# ---------------------------------------------------------------- hai cách tính số và trung bình

def test_two_metrics_use_different_utterances():
    mixed = [UtteranceScore("a", 10, 5, 0, 0, digit_free=False), UtteranceScore("b", 10, 1, 0, 0, digit_free=True)]
    assert set_wer(mixed, "full") == 30.0
    assert set_wer(mixed, "digit_free") == 10.0
    with pytest.raises(ValueError):
        set_wer(mixed, "khác")


def test_unit_pools_errors_and_group_averages_units():
    suite = make_suite({
        "big": ("B", "big", True),
        "small-1": ("B", "block", True),
        "small-2": ("B", "block", True),
    })
    set_scores = {
        "big": scores([(10, 100)]),            # 10%
        "small-1": scores([(1, 10)]),          # 10%
        "small-2": scores([(27, 90)]),         # 30%; gộp hai tập nhỏ: 28/100 = 28%
    }
    assert unit_wers(suite, "B", set_scores, "full") == {"big": 10.0, "block": 28.0}
    assert group_average(suite, "B", set_scores, "full") == 19.0


def test_group_average_needs_all_sets():
    suite = make_suite({"x": ("A", "x", True), "y": ("A", "y", True)})
    with pytest.raises(KeyError):
        group_average(suite, "A", {"x": scores([(1, 10)])}, "full")


# ---------------------------------------------------------------- bootstrap

def test_bootstrap_identical_models_contains_zero():
    suite = make_suite({"x": ("A", "x", True)})
    same = {"x": scores([(i % 3, 10) for i in range(200)])}
    result = paired_bootstrap(suite, "A", "full", same, same, samples=500)
    assert (result.diff, result.ci_low, result.ci_high) == (0.0, 0.0, 0.0)
    assert not result.excludes_zero


def test_bootstrap_detects_consistently_better_model():
    suite = make_suite({"x": ("A", "x", True), "y": ("A", "y", True)})
    better = {"x": scores([(1, 10)] * 300), "y": scores([(2, 10)] * 300)}
    worse = {"x": scores([(1 + i % 2, 10) for i in range(300)]), "y": scores([(2 + i % 2, 10) for i in range(300)])}
    result = paired_bootstrap(suite, "A", "full", better, worse, samples=1000)
    assert result.diff == pytest.approx(-5.0)
    assert result.ci_high < 0 and result.excludes_zero


def test_bootstrap_is_deterministic_and_independent_of_other_sets():
    one = make_suite({"x": ("A", "x", True)})
    a = {"x": scores([(i % 4, 10) for i in range(150)])}
    b = {"x": scores([((i * 7) % 4, 10) for i in range(150)])}
    first = paired_bootstrap(one, "A", "full", a, b, samples=400)
    assert first == paired_bootstrap(one, "A", "full", a, b, samples=400)

    two = make_suite({"x": ("A", "x", True), "z": ("B", "z", True)})
    a2 = {**a, "z": scores([(1, 10)] * 20)}
    b2 = {**b, "z": scores([(5, 10)] * 20)}
    assert paired_bootstrap(two, "A", "full", a2, b2, samples=400) == first


def test_bootstrap_by_cluster_is_wider_when_errors_follow_speakers():
    suite = make_suite({"x": ("A", "x", True)})
    # Model B chỉ sai ở 2 trong 10 người nói: lấy mẫu theo người nói phải cho khoảng rộng hơn.
    pairs_a = [(0, 10)] * 200
    pairs_b = [(5 if i < 40 else 0, 10) for i in range(200)]
    by_utterance = paired_bootstrap(suite, "A", "full", {"x": scores(pairs_a)}, {"x": scores(pairs_b)}, samples=1000)
    speaker = lambda i: f"spk{i // 20}"  # noqa: E731
    by_speaker = paired_bootstrap(suite, "A", "full", {"x": scores(pairs_a, speaker)},
                                  {"x": scores(pairs_b, speaker)}, samples=1000)
    assert by_speaker.diff == by_utterance.diff
    assert (by_speaker.ci_high - by_speaker.ci_low) > 1.5 * (by_utterance.ci_high - by_utterance.ci_low)


def test_bootstrap_rejects_unpaired_scores():
    suite = make_suite({"x": ("A", "x", True)})
    with pytest.raises(ValueError, match="cùng một danh sách câu"):
        paired_bootstrap(suite, "A", "full", {"x": scores([(1, 10)] * 3)}, {"x": scores([(1, 10)] * 4)}, samples=10)


# ---------------------------------------------------------------- file kết quả

def write_manifest(root, suite, set_name, rows):
    directory = suite.set_dir(set_name, root)
    directory.mkdir(parents=True)
    with open(directory / "manifest.jsonl", "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_mode_names():
    assert hyps_io.streaming_chunk_seconds("offline") is None
    assert hyps_io.streaming_chunk_seconds("streaming-0.48") == 0.48
    assert hyps_io.streaming_mode(0.48) == "streaming-0.48" and hyps_io.streaming_mode(1.0) == "streaming-1"
    for bad in ("stream", "streaming-", "offline-1", "streaming-a", "streaming-1.0", "streaming-0.480", "streaming-0"):
        with pytest.raises(ValueError):
            hyps_io.streaming_chunk_seconds(bad)


def test_hyps_round_trip_and_duplicate_detection(tmp_path):
    suite = make_suite({"x": ("A", "x", True)})
    path = hyps_io.hyps_path(suite, "model-a", "offline", "x", tmp_path)
    assert path == tmp_path / "hyps" / "model-a" / "offline" / "x.jsonl"
    hyps_io.append_hyps(path, [{"id": "a", "hyp_raw": "một", "seconds": 1.0}])
    hyps_io.append_hyps(path, [{"id": "b", "hyp_raw": "hai", "seconds": 2.0}])
    assert hyps_io.read_hyps(path) == {"a": "một", "b": "hai"}
    hyps_io.append_hyps(path, [{"id": "a", "hyp_raw": "lặp", "seconds": 1.0}])
    with pytest.raises(ValueError, match="id trùng"):
        hyps_io.read_hyps(path)


def test_unsafe_names_are_rejected(tmp_path):
    suite = make_suite({"x": ("A", "x", True)})
    with pytest.raises(ValueError):
        hyps_io.hyps_path(suite, "../escape", "offline", "x", tmp_path)


def test_restricted_set_publishes_only_error_counts(tmp_path):
    suite = make_suite({"open": ("A", "open", True), "closed": ("A", "closed", False)}, expected_utterances=2)
    results, root = tmp_path / "results", tmp_path / "data"
    rows = [{"id": "a", "audio": "audio/a.flac", "seconds": 1.0, "ref_raw": "một hai ba", "cluster": "người đọc 1"},
            {"id": "b", "audio": "audio/b.flac", "seconds": 1.0, "ref_raw": "có 5 người", "cluster": "người đọc 2"}]
    for name in suite.sets:
        write_manifest(root, suite, name, rows)
        hyps_io.append_hyps(hyps_io.hyps_path(suite, "m", "offline", name, results),
                            [{"id": "a", "hyp_raw": "một hai", "seconds": 1.0},
                             {"id": "b", "hyp_raw": "có năm người", "seconds": 1.0}])

    assert hyps_io.hyps_path(suite, "m", "offline", "closed", results).parts[-4] == "private-hyps"
    loaded = hyps_io.load_scores(suite, "m", "offline", results, root)
    assert set_wer(loaded["open"], "full") == set_wer(loaded["closed"], "full") == pytest.approx(100 / 6)
    assert set_wer(loaded["closed"], "digit_free") == pytest.approx(100 / 3)
    assert not hyps_io.errors_path("m", "offline", "open", results).exists()

    errors_file = hyps_io.errors_path("m", "offline", "closed", results)
    published = errors_file.read_text(encoding="utf-8")
    assert "người đọc" not in published and "một" not in published

    # Người không có bản chép lời lẫn dữ liệu gốc vẫn chấm lại được từ file số lỗi.
    hyps_io.hyps_path(suite, "m", "offline", "closed", results).unlink()
    again = hyps_io.load_scores(suite, "m", "offline", results, tmp_path / "không-có-dữ-liệu", sets=["closed"])
    assert again["closed"] == loaded["closed"]


def test_missing_results_are_absent_not_zero(tmp_path):
    suite = make_suite({"x": ("A", "x", True)})
    assert hyps_io.load_scores(suite, "m", "offline", tmp_path, tmp_path) == {}


def test_incomplete_hypotheses_mean_not_scored(tmp_path, capsys):
    suite = make_suite({"x": ("A", "x", True)})
    write_manifest(tmp_path / "data", suite, "x", [
        {"id": "a", "audio": "a.flac", "seconds": 1.0, "ref_raw": "một", "cluster": None},
        {"id": "b", "audio": "b.flac", "seconds": 1.0, "ref_raw": "hai", "cluster": None}])
    hyps_io.append_hyps(hyps_io.hyps_path(suite, "m", "offline", "x", tmp_path / "results"),
                        [{"id": "a", "hyp_raw": "một", "seconds": 1.0}])
    assert hyps_io.load_scores(suite, "m", "offline", tmp_path / "results", tmp_path / "data") == {}
    assert "CHƯA CHẤM" in capsys.readouterr().err
    # Có bản chép lời nhưng chưa tải dữ liệu: cũng là chưa chấm, không phải lỗi dừng chương trình.
    assert hyps_io.load_scores(suite, "m", "offline", tmp_path / "results", tmp_path / "nowhere") == {}


def test_truncated_error_file_is_not_scored(tmp_path, capsys):
    suite = make_suite({"closed": ("A", "closed", False)}, expected_utterances=3)
    path = hyps_io.errors_path("m", "offline", "closed", tmp_path)
    hyps_io.write_errors(path, scores([(1, 10), (0, 10)]))
    assert hyps_io.load_scores(suite, "m", "offline", tmp_path, tmp_path) == {}
    assert "file số lỗi có 2 câu" in capsys.readouterr().err
    hyps_io.write_errors(path, scores([(1, 10), (0, 10), (2, 10)]))
    assert set_wer(hyps_io.load_scores(suite, "m", "offline", tmp_path, tmp_path)["closed"], "full") == 10.0


def test_bootstrap_skips_an_empty_set_inside_a_unit_and_reports_cluster_count():
    suite = make_suite({"p": ("B", "block", True), "q": ("B", "block", True)})
    only_digits = [UtteranceScore(f"d{i}", 10, 1, 0, 0, digit_free=False) for i in range(20)]
    a = {"p": scores([(1, 10)] * 50), "q": only_digits}
    b = {"p": scores([(2, 10)] * 50), "q": only_digits}
    result = paired_bootstrap(suite, "B", "digit_free", a, b, samples=200)
    assert result.diff == pytest.approx(-10.0) and result.fewest_clusters == 50
    with pytest.raises(ValueError, match="không có câu nào"):
        paired_bootstrap(suite, "B", "digit_free", {"p": only_digits, "q": only_digits},
                         {"p": only_digits, "q": only_digits}, samples=50)
