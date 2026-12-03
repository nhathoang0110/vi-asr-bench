"""Phép kiểm streaming phải cho qua model nhân quả và bắt được model nhìn về tương lai.

Model giả ở đây "nghe" một tín hiệu tổng hợp: mỗi cửa sổ 0,25 giây mang một mức biên độ, và
mỗi cửa sổ được chép thành một âm tiết.
"""

import numpy as np
import pytest

from vi_asr_bench.adapters.base import SAMPLE_RATE, Adapter
from vi_asr_bench.probe_streaming import build_variants, probe

WINDOW = SAMPLE_RATE // 4
SYLLABLES = ["ba", "bốn", "năm", "sáu", "bảy", "tám", "chín", "mười"]


def synthetic_waveform(seed: int, seconds: float = 12.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    levels = rng.integers(0, len(SYLLABLES), size=int(seconds * 4))
    return np.repeat((levels + 1) / 10.0, WINDOW).astype(np.float32)


def window_levels(waveform: np.ndarray) -> list[int]:
    usable = len(waveform) // WINDOW * WINDOW
    means = np.abs(waveform[:usable]).reshape(-1, WINDOW).mean(axis=1)
    return [int(np.clip(round(float(mean) * 10) - 1, 0, len(SYLLABLES) - 1)) for mean in means]


class CausalModel(Adapter):
    """Mỗi âm tiết chỉ phụ thuộc cửa sổ của chính nó."""

    model_id = "causal"
    supports_streaming = True

    def transcribe_waveforms(self, waveforms, sample_rate=SAMPLE_RATE, streaming_chunk_s=None):
        self.check_request(sample_rate, streaming_chunk_s)
        return [" ".join(SYLLABLES[level] for level in window_levels(w)) for w in waveforms]


class LookaheadModel(CausalModel):
    """Mỗi âm tiết còn phụ thuộc cửa sổ đứng sau nó `lookahead` bước."""

    model_id = "lookahead"

    def __init__(self, lookahead: int):
        self.lookahead = lookahead

    def transcribe_waveforms(self, waveforms, sample_rate=SAMPLE_RATE, streaming_chunk_s=None):
        self.check_request(sample_rate, streaming_chunk_s)
        texts = []
        for waveform in waveforms:
            levels = window_levels(waveform)
            mixed = [(level + levels[min(i + self.lookahead, len(levels) - 1)]) % len(SYLLABLES)
                     for i, level in enumerate(levels)]
            texts.append(" ".join(SYLLABLES[level] for level in mixed))
        return texts


class GlobalNormModel(CausalModel):
    """Chuẩn hóa biên độ theo cả câu trước khi chép: mọi âm tiết phụ thuộc toàn bộ tương lai."""

    model_id = "global-norm"

    def transcribe_waveforms(self, waveforms, sample_rate=SAMPLE_RATE, streaming_chunk_s=None):
        self.check_request(sample_rate, streaming_chunk_s)
        scaled = [w / max(float(np.abs(w).max()), 1e-6) * 0.8 for w in waveforms]
        return super().transcribe_waveforms(scaled, sample_rate, streaming_chunk_s)


class OfflineOnlyModel(CausalModel):
    model_id = "offline-only"
    supports_streaming = False


WAVEFORMS = [synthetic_waveform(seed) for seed in range(20)]


def test_causal_model_passes():
    result = probe(CausalModel(), WAVEFORMS, chunk_s=0.5)
    assert result.passed, result
    assert result.utterances == 20 and not result.failures
    assert result.required_syllables > 20 * 10


def test_lookahead_within_one_chunk_passes():
    # Chunk 0,5 giây là hai cửa sổ: nhìn trước một cửa sổ vẫn nằm trong một chunk.
    assert probe(LookaheadModel(lookahead=1), WAVEFORMS, chunk_s=0.5).passed


def test_long_lookahead_fails():
    result = probe(LookaheadModel(lookahead=8), WAVEFORMS, chunk_s=0.5)
    assert not result.passed
    assert result.failures and "đổi" in result.reason


def test_whole_utterance_normalization_fails():
    result = probe(GlobalNormModel(), WAVEFORMS, chunk_s=0.5)
    assert not result.passed
    assert any(failure["variant"] == "đuôi nhiễu" for failure in result.failures)


def test_model_without_streaming_mode_fails_without_being_called():
    result = probe(OfflineOnlyModel(), WAVEFORMS, chunk_s=0.5)
    assert not result.passed and result.utterances == 0


@pytest.mark.parametrize("chunk_s", [0.0, 1.5, -0.48])
def test_chunk_size_limits(chunk_s):
    assert not probe(CausalModel(), WAVEFORMS, chunk_s=chunk_s).passed


def test_too_little_constrained_text_is_not_a_pass():
    short = [w[: SAMPLE_RATE * 2] for w in WAVEFORMS]      # 2 giây: gần như không có gì trước T − c
    result = probe(CausalModel(), short, chunk_s=0.5)
    assert not result.passed and "quá ít" in result.reason


def test_variants_share_audio_before_cut():
    waveform = WAVEFORMS[0]
    original, reversed_tail, noise_tail, head = build_variants(waveform, 0.5, np.random.default_rng(0))
    cut = len(head) + SAMPLE_RATE // 2
    assert cut % (SAMPLE_RATE // 2) == 0
    for variant in (reversed_tail, noise_tail):
        assert len(variant) == len(original)
        assert np.array_equal(variant[:cut], original[:cut])
        assert not np.array_equal(variant[cut:], original[cut:])
    assert np.array_equal(head, original[: len(head)])


def test_streaming_request_to_offline_adapter_is_rejected():
    with pytest.raises(ValueError, match="không có chế độ streaming"):
        OfflineOnlyModel().transcribe_waveforms(WAVEFORMS[:1], SAMPLE_RATE, streaming_chunk_s=0.5)
