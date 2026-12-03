"""Chấm điểm: đếm lỗi theo âm tiết, WER từng tập, trung bình theo đơn vị, bootstrap cặp đôi.

Hai cách tính số luôn được báo cùng nhau:

- `full`: mọi câu của tập, chữ số được đổi thành chữ ở cả tham chiếu lẫn bản chép lời.
- `digit_free`: chỉ những câu mà tham chiếu thô không chứa chữ số.

Câu có tham chiếu rỗng sau chuẩn hóa không được tính ở cả hai cách.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import jiwer
import numpy as np

from .suite import METRICS, Suite, Utterance
from .text_normalize import contains_digit, normalize

BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 20261123
_BOOTSTRAP_CHUNK = 500


@dataclass(frozen=True)
class UtteranceScore:
    id: str
    ref_len: int
    substitutions: int
    deletions: int
    insertions: int
    digit_free: bool
    cluster: str | None = None

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions


# Tên tập -> điểm từng câu của một model ở một chế độ.
SetScores = dict[str, list[UtteranceScore]]


def score_utterance(utterance_id: str, ref_raw: str, hyp_raw: str, cluster: str | None = None) -> UtteranceScore:
    reference = normalize(ref_raw)
    hypothesis = normalize(hyp_raw)
    ref_len = len(reference.split())
    digit_free = not contains_digit(ref_raw)
    if ref_len == 0:
        return UtteranceScore(utterance_id, 0, 0, 0, 0, digit_free, cluster)
    if not hypothesis:
        return UtteranceScore(utterance_id, ref_len, 0, ref_len, 0, digit_free, cluster)
    out = jiwer.process_words(reference, hypothesis)
    return UtteranceScore(utterance_id, ref_len, out.substitutions, out.deletions, out.insertions,
                          digit_free, cluster)


def score_set(utterances: list[Utterance], hyps: dict[str, str]) -> list[UtteranceScore]:
    """Chấm một tập. Thiếu bản chép lời của bất kỳ câu nào là lỗi, không tự coi là câu rỗng."""
    missing = [utt.id for utt in utterances if utt.id not in hyps]
    if missing:
        raise ValueError(f"thiếu bản chép lời của {len(missing)} câu, ví dụ {missing[:3]}")
    return [score_utterance(utt.id, utt.ref_raw, hyps[utt.id], utt.cluster) for utt in utterances]


def _counted(scores: list[UtteranceScore], metric: str) -> list[UtteranceScore]:
    if metric not in METRICS:
        raise ValueError(f"cách tính số không hợp lệ: {metric}")
    return [s for s in scores if s.ref_len > 0 and (metric == "full" or s.digit_free)]


def pooled_wer(score_lists: list[list[UtteranceScore]], metric: str) -> float:
    """WER gộp theo tổng lỗi trên tổng số âm tiết tham chiếu, tính bằng phần trăm."""
    errors = ref_len = 0
    for scores in score_lists:
        for score in _counted(scores, metric):
            errors += score.errors
            ref_len += score.ref_len
    if ref_len == 0:
        raise ValueError("không có âm tiết tham chiếu nào để chấm")
    return 100.0 * errors / ref_len


def set_wer(scores: list[UtteranceScore], metric: str) -> float:
    return pooled_wer([scores], metric)


def unit_wers(suite: Suite, group: str, set_scores: SetScores, metric: str) -> dict[str, float]:
    """WER của từng đơn vị trong nhóm; đơn vị gồm nhiều tập thì gộp theo tổng lỗi."""
    result = {}
    for unit, set_names in suite.units(group).items():
        missing = [name for name in set_names if name not in set_scores]
        if missing:
            raise KeyError(f"nhóm {group}: chưa có kết quả của {missing}")
        result[unit] = pooled_wer([set_scores[name] for name in set_names], metric)
    return result


def group_average(suite: Suite, group: str, set_scores: SetScores, metric: str) -> float:
    """Trung bình cộng WER của các đơn vị trong nhóm."""
    wers = unit_wers(suite, group, set_scores, metric)
    return sum(wers.values()) / len(wers)


@dataclass(frozen=True)
class BootstrapResult:
    diff: float        # trung bình nhóm của A trừ của B; âm nghĩa là A tốt hơn
    ci_low: float
    ci_high: float
    samples: int
    # Số cụm của tập có ít cụm nhất. Với dưới khoảng 30 cụm, khoảng tin cậy hẹp hơn mức danh nghĩa.
    fewest_clusters: int = 0

    @property
    def excludes_zero(self) -> bool:
        return self.ci_low > 0 or self.ci_high < 0


def _paired_cluster_sums(a: list[UtteranceScore], b: list[UtteranceScore], metric: str, set_name: str) -> np.ndarray:
    """Mảng (số cụm, 3): lỗi của A, lỗi của B, số âm tiết tham chiếu, cộng theo cụm."""
    by_id = {score.id: score for score in b}
    if len(by_id) != len(b) or set(by_id) != {score.id for score in a}:
        raise ValueError(f"{set_name}: hai model không được chấm trên cùng một danh sách câu")
    sums: dict[tuple[str, str], list[int]] = {}
    for score_a in _counted(a, metric):
        score_b = by_id[score_a.id]
        if score_a.ref_len != score_b.ref_len:
            raise ValueError(f"{set_name}: câu {score_a.id} có độ dài tham chiếu khác nhau giữa hai model")
        key = ("cluster", score_a.cluster) if score_a.cluster is not None else ("utterance", score_a.id)
        cell = sums.setdefault(key, [0, 0, 0])
        cell[0] += score_a.errors
        cell[1] += score_b.errors
        cell[2] += score_a.ref_len
    return np.array([sums[key] for key in sorted(sums)], dtype=np.float64).reshape(-1, 3)


def paired_bootstrap(suite: Suite, group: str, metric: str, scores_a: SetScores, scores_b: SetScores,
                     samples: int = BOOTSTRAP_SAMPLES, seed: int = BOOTSTRAP_SEED) -> BootstrapResult:
    """Khoảng tin cậy 95% của hiệu trung bình nhóm giữa hai model.

    Lấy mẫu lại có hoàn lại trong từng tập (phân tầng), theo cụm người nói hoặc bản ghi khi
    manifest có trường đó, theo câu khi không có. Cùng một phép lấy mẫu được áp cho cả hai
    model. Bộ sinh số của mỗi tập chỉ phụ thuộc seed và tên tập, nên kết quả không đổi khi
    thêm tập khác vào suite.
    """
    units = suite.units(group)
    replicate_a = np.zeros(samples)
    replicate_b = np.zeros(samples)
    fewest_clusters = None
    for unit, set_names in units.items():
        totals = np.zeros((samples, 3))
        for name in set_names:
            clusters = _paired_cluster_sums(scores_a[name], scores_b[name], metric, name)
            count = len(clusters)
            if count == 0:
                continue        # tập không còn câu nào ở cách tính này; đơn vị vẫn chấm được từ các tập khác
            fewest_clusters = count if fewest_clusters is None else min(fewest_clusters, count)
            rng = np.random.default_rng([seed, zlib.crc32(name.encode("utf-8"))])
            probabilities = np.full(count, 1.0 / count)
            for start in range(0, samples, _BOOTSTRAP_CHUNK):
                size = min(_BOOTSTRAP_CHUNK, samples - start)
                draws = rng.multinomial(count, probabilities, size=size)
                totals[start:start + size] += draws @ clusters
        if not totals[:, 2].any():
            raise ValueError(f"đơn vị {unit}: không có câu nào được tính ở cách {metric}")
        ref_len = np.maximum(totals[:, 2], 1.0)
        replicate_a += 100.0 * totals[:, 0] / ref_len
        replicate_b += 100.0 * totals[:, 1] / ref_len
    diffs = (replicate_a - replicate_b) / len(units)
    low, high = np.percentile(diffs, [2.5, 97.5])
    point = group_average(suite, group, scores_a, metric) - group_average(suite, group, scores_b, metric)
    return BootstrapResult(float(point), float(low), float(high), samples, fewest_clusters or 0)
