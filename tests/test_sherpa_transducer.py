"""Lớp chung của adapter sherpa-onnx: chọn đúng checkpoint, từ chối chunk lạ, streaming không nhìn trước."""

import numpy as np
import pytest

from vi_asr_bench.adapters import load_adapter
from vi_asr_bench.adapters.base import SAMPLE_RATE
from vi_asr_bench.adapters.sherpa_transducer import (
    SherpaTransducer, TransducerFiles, pad_to_encoder_minimum, split_at_quiet, tail_padding_samples)
from vi_asr_bench.adapters.zipformer_30m import Zipformer30M, Zipformer30MStreaming


def files(name):
    return TransducerFiles(repo=f"x/{name}", revision="0" * 40, encoder="e", decoder="d", joiner="j", tokens="t")


class FakeStream:
    def __init__(self):
        self.accepted = 0          # số mẫu đã nhận
        self.decoded = 0           # số mẫu bộ giải mã đã xử lý
        self.finished = False
        self.max_backlog = 0
        self.result = self         # OfflineStream.result.text
        self.text = ""

    def accept_waveform(self, rate, samples):
        assert rate == SAMPLE_RATE and samples.dtype == np.float32
        self.accepted += len(samples)
        self.max_backlog = max(self.max_backlog, self.accepted - self.decoded)

    def input_finished(self):
        self.finished = True


class FakeRecognizer:
    def __init__(self, files, online):
        self.files, self.online, self.streams = files, online, []

    def create_stream(self):
        self.streams.append(FakeStream())
        return self.streams[-1]

    def decode_stream(self, stream):
        stream.decoded = stream.accepted
        stream.text = f" {self.files.repo} {stream.accepted} "

    def decode_streams(self, streams):
        raise AssertionError("adapter phải giải mã từng câu riêng, không gộp lô")

    def is_ready(self, stream):
        return stream.decoded < stream.accepted

    def get_result(self, stream):
        return stream.text


class Fake(SherpaTransducer):
    model_id = "fake-zipformer"
    offline_files = files("offline")
    streaming_files = {0.32: files("chunk16"), 0.64: files("chunk32")}
    supports_streaming = True

    def _recognizer(self, files, online):
        return FakeRecognizer(files, online)


def test_offline_uses_offline_checkpoint_and_strips_text():
    adapter = Fake()
    waves = [np.zeros(SAMPLE_RATE, np.float32), np.zeros(8000, np.float64)]
    assert adapter.transcribe_waveforms(waves) == [f"x/offline {SAMPLE_RATE}", "x/offline 8000"]


def test_offline_audio_shorter_than_the_encoder_minimum_is_padded_to_exactly_nine_frames():
    adapter = Fake()
    waves = [np.ones(1000, np.float32), np.ones(1440, np.float32), np.ones(1441, np.float32)]
    assert adapter.transcribe_waveforms(waves) == ["x/offline 1440", "x/offline 1440", "x/offline 1441"]
    padded = pad_to_encoder_minimum(waves[0])
    assert padded.dtype == np.float32 and (padded[:1000] == 1).all() and not padded[1000:].any()
    assert pad_to_encoder_minimum(waves[1]) is waves[1]


def test_streaming_uses_the_checkpoint_of_that_chunk_and_never_buffers_more_than_one_chunk():
    adapter = Fake()
    waves = [np.zeros(5 * SAMPLE_RATE + 123, np.float32), np.zeros(SAMPLE_RATE, np.float32)]
    texts = adapter.transcribe_waveforms(waves, streaming_chunk_s=0.32)
    tails = [tail_padding_samples(len(wave), 0.32) for wave in waves]
    assert texts == [f"x/chunk16 {5 * SAMPLE_RATE + 123 + tails[0]}", f"x/chunk16 {SAMPLE_RATE + tails[1]}"]
    recognizer = adapter._online[0.32]
    assert recognizer.online and all(stream.finished for stream in recognizer.streams)
    # Trước phần đệm cuối câu, bộ giải mã không bao giờ giữ quá một chunk chưa xử lý.
    assert max(stream.max_backlog for stream in recognizer.streams) <= max(round(0.32 * SAMPLE_RATE), *tails)


def test_unsupported_chunk_is_refused_with_the_supported_list():
    with pytest.raises(ValueError, match="0.32, 0.64"):
        Fake().transcribe_waveforms([np.zeros(SAMPLE_RATE, np.float32)], streaming_chunk_s=0.48)


def test_offline_only_model_refuses_streaming():
    class OfflineOnly(Fake):
        streaming_files = {}
        supports_streaming = False

    with pytest.raises(ValueError, match="không có chế độ streaming"):
        OfflineOnly().transcribe_waveforms([np.zeros(SAMPLE_RATE, np.float32)], streaming_chunk_s=0.32)


def test_streaming_flag_must_match_the_checkpoints():
    class Inconsistent(Fake):
        supports_streaming = False

    with pytest.raises(TypeError):
        Inconsistent()


def test_empty_or_multichannel_audio_is_refused():
    adapter = Fake()
    with pytest.raises(ValueError):
        adapter.transcribe_waveforms([np.zeros(0, np.float32)])
    with pytest.raises(ValueError):
        adapter.transcribe_waveforms([np.zeros((2, 100), np.float32)])


@pytest.mark.parametrize("model_id", ["vietasr-zipformer-68m", "zipformer-30m-rnnt-6000h",
                                      "zipformer-30m-rnnt-streaming-6000h", "gipformer-1.5",
                                      "vietnote-zipformer-78m-streaming", "zipformer-150m-cr-ctc-rnnt-6000h"])
def test_registered_adapters_pin_revisions_and_declare_size(monkeypatch, model_id):
    monkeypatch.setattr(SherpaTransducer, "_recognizer", lambda self, files, online: FakeRecognizer(files, online))
    adapter = load_adapter(model_id)
    assert adapter.model_id == model_id
    assert 20_000_000 < adapter.param_count < 400_000_000
    checkpoints = [adapter.offline_files, *adapter.streaming_files.values()]
    for checkpoint in [c for c in checkpoints if c is not None]:
        assert len(checkpoint.revision) == 40 and int(checkpoint.revision, 16) >= 0


def test_zipformer_30m_chunks_match_its_streaming_checkpoints():
    assert Zipformer30MStreaming.supports_streaming and not Zipformer30M.supports_streaming
    for chunk, checkpoint in Zipformer30MStreaming.streaming_files.items():
        frames = round(chunk / 0.02)
        assert f"-chunk-{frames}-left-128" in checkpoint.encoder


class StreamingOnly(Fake):
    model_id = "fake-streaming-only"
    offline_files = None
    offline_chunk_s = 0.64


def test_streaming_only_model_transcribes_offline_with_its_configured_chunk_checkpoint():
    adapter = StreamingOnly()
    tail = tail_padding_samples(SAMPLE_RATE, 0.64)
    assert adapter.transcribe_waveforms([np.zeros(SAMPLE_RATE, np.float32)]) == [f"x/chunk32 {SAMPLE_RATE + tail}"]
    assert adapter._offline is None and list(adapter._online) == [0.64]


def test_offline_source_must_be_exactly_one_known_checkpoint():
    class Both(Fake):
        offline_chunk_s = 0.32

    class Neither(StreamingOnly):
        offline_chunk_s = None

    class UnknownChunk(StreamingOnly):
        offline_chunk_s = 1.28

    for broken in (Both, Neither, UnknownChunk):
        with pytest.raises(TypeError):
            broken()


def test_zipformer_30m_ids_are_one_checkpoint_each(monkeypatch):
    monkeypatch.setattr(SherpaTransducer, "_recognizer", lambda self, files, online: FakeRecognizer(files, online))
    offline, streaming = load_adapter("zipformer-30m-rnnt-6000h"), load_adapter("zipformer-30m-rnnt-streaming-6000h")
    assert offline.offline_files.repo == "hynt/Zipformer-30M-RNNT-6000h" and not offline.streaming_files
    assert streaming.offline_files is None
    assert {files.repo for files in streaming.streaming_files.values()} == {"hynt/Zipformer-30M-RNNT-Streaming-6000h"}
    # Offline của định danh streaming dùng chunk lớn nhất mà checkpoint streaming có.
    assert streaming.offline_chunk_s == max(streaming.streaming_files) == 1.28
    with pytest.raises(ValueError, match="không có chế độ streaming"):
        offline.transcribe_waveforms([np.zeros(SAMPLE_RATE, np.float32)], streaming_chunk_s=0.64)


def test_split_at_quiet_keeps_short_audio_and_cuts_long_audio_in_its_quietest_window():
    short = np.ones(30 * SAMPLE_RATE, np.float32)
    assert len(split_at_quiet(short, 40.0)) == 1
    loud = np.ones(49 * SAMPLE_RATE, np.float32)
    loud[33 * SAMPLE_RATE:33 * SAMPLE_RATE + 4000] = 0.0       # chỗ lặng 0,25 giây ở giây 33
    pieces = split_at_quiet(loud, 40.0)
    assert len(pieces) == 2 and sum(len(p) for p in pieces) == len(loud)
    assert 33 * SAMPLE_RATE <= len(pieces[0]) <= 33 * SAMPLE_RATE + 4000
    assert all(len(p) <= 40 * SAMPLE_RATE for p in split_at_quiet(np.ones(130 * SAMPLE_RATE, np.float32), 40.0))


def test_offline_limit_decodes_each_piece_separately_and_joins_the_text():
    class Limited(Fake):
        max_offline_seconds = 40.0

    adapter = Limited()
    texts = adapter.transcribe_waveforms([np.ones(49 * SAMPLE_RATE, np.float32), np.ones(SAMPLE_RATE, np.float32)])
    assert len(adapter._offline.streams) == 3
    first, second = texts[0].split(" x/offline ")
    assert int(first.split()[-1]) + int(second) == 49 * SAMPLE_RATE
    assert texts[1] == f"x/offline {SAMPLE_RATE}"


def test_viet_asr_limits_offline_audio_to_what_its_encoder_accepts():
    from vi_asr_bench.adapters.viet_asr import VietAsr86M
    assert VietAsr86M.max_offline_seconds == 40.0


@pytest.mark.parametrize("chunk_s", [0.32, 0.48, 0.64, 1.28])
@pytest.mark.parametrize("num_samples", [1, 159, 160, 16_000, 16_080, 81_123])
def test_tail_padding_reaches_the_right_context_of_the_last_chunk_and_no_further(chunk_s, num_samples):
    frames = (num_samples + 80) // 160
    chunk_frames = round(chunk_s * 100)
    tail = tail_padding_samples(num_samples, chunk_s)
    total = frames + tail // 160
    assert tail % 160 == 0
    # Chunk cuối chứa khung có lời được giải mã đủ ngữ cảnh phải, và không có chunk toàn lặng nào sau nó.
    assert (total - 14) % chunk_frames == 0 and total - 14 >= frames > total - 14 - chunk_frames
