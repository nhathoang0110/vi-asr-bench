"""Sổ đăng ký và phần hợp đồng của adapter chạy tại chỗ kiểm được mà không cần nạp model."""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

from vi_asr_bench.adapters import REGISTRY

ENVS = Path(__file__).resolve().parents[1] / "envs"
SECOND = np.zeros(16000, dtype=np.float32)


def adapter_class(model_id):
    module_name, class_name = REGISTRY[model_id].target.split(":")
    return getattr(import_module(module_name), class_name)


def bare(model_id):
    """Đối tượng adapter chưa nạp model: chỉ dùng cho phần kiểm yêu cầu chạy trước khi gọi model."""
    cls = adapter_class(model_id)
    return cls.__new__(cls)


LOCAL_MODELS = ["parakeet-ctc-0.6b-vi", "chunkformer-large-vie", "viegem-asr",
                "qwen3-asr-0.6b", "phowhisper-large", "phowhisper-medium", "phowhisper-small", "phowhisper-base",
                "phowhisper-tiny", "whisper-large-v3", "whisper-large-v3-turbo", "whisper-large-v2",
                "whisper-medium", "whisper-small", "phoasr-whisper-small", "erax-wow-turbo-v1.1",
                "wav2vec2-base-vietnamese-250h", "wav2vec2-large-vi-vlsp2020", "chunkformer-rnnt-large-vie",
                "nemotron-3.5-asr-streaming-0.6b"]
OFFLINE_ONLY = ["parakeet-ctc-0.6b-vi", "chunkformer-large-vie", "qwen3-asr-0.6b", "phowhisper-large",
                "phowhisper-medium", "phowhisper-small", "phowhisper-base", "phowhisper-tiny", "whisper-large-v3",
                "whisper-large-v3-turbo", "whisper-large-v2", "whisper-medium", "whisper-small",
                "phoasr-whisper-small", "erax-wow-turbo-v1.1", "wav2vec2-base-vietnamese-250h",
                "wav2vec2-large-vi-vlsp2020", "chunkformer-rnnt-large-vie", "viet-asr-86m"]


@pytest.mark.parametrize("model_id", sorted(REGISTRY))
def test_every_registered_adapter_has_a_locked_environment(model_id):
    environment = REGISTRY[model_id].environment
    assert (ENVS / f"{environment}.in").is_file()
    assert (ENVS / f"{environment}.lock").is_file()


@pytest.mark.parametrize("model_id", LOCAL_MODELS)
def test_local_adapters_match_registry_and_pin_a_full_commit(model_id):
    cls = adapter_class(model_id)
    assert cls.model_id == model_id
    assert len(cls.revision) == 40 and all(c in "0123456789abcdef" for c in cls.revision)


@pytest.mark.parametrize("chunk", [0.16, 0.5, 1.0])
def test_viegem_accepts_only_the_author_chunk(chunk):
    with pytest.raises(ValueError, match="0.48"):
        bare("viegem-asr").transcribe_waveforms([SECOND], streaming_chunk_s=chunk)


@pytest.mark.parametrize("chunk", [0.48, 0.64, 1.0])
def test_nemotron_accepts_only_the_card_chunks(chunk):
    with pytest.raises(ValueError, match="0.56"):
        bare("nemotron-3.5-asr-streaming-0.6b").transcribe_waveforms([SECOND], streaming_chunk_s=chunk)


def test_viegem_pins_its_base_encoder_to_a_full_commit():
    cls = adapter_class("viegem-asr")
    assert len(cls.base_revision) == 40 and int(cls.base_revision, 16) >= 0


@pytest.mark.parametrize("model_id", OFFLINE_ONLY)
def test_offline_only_adapters_refuse_streaming(model_id):
    assert adapter_class(model_id).supports_streaming is False
    with pytest.raises(ValueError, match="không có chế độ streaming"):
        bare(model_id).transcribe_waveforms([SECOND], streaming_chunk_s=0.48)


def test_wav2vec2_long_audio_follows_each_card():
    # Card của bản base-250h giới hạn audio dưới 10 giây; card của bản VLSP2020 không nêu giới hạn.
    assert adapter_class("wav2vec2-base-vietnamese-250h").chunk_length_s == 10.0
    assert adapter_class("wav2vec2-large-vi-vlsp2020").chunk_length_s is None


# Kiểm trực tiếp lớp adapter dùng gói eliana-asr, độc lập với cấu hình sổ đăng ký.
def test_eliana_package_adapter_pins_a_full_commit():
    from vi_asr_bench.adapters.eliana import ElianaAsr10Vi

    assert ElianaAsr10Vi.model_id == "eliana-asr-1.0-vi"
    assert len(ElianaAsr10Vi.revision) == 40 and int(ElianaAsr10Vi.revision, 16) >= 0


def test_eliana_2_adapter_pins_its_own_repo_and_commit():
    from vi_asr_bench.adapters.eliana import ElianaAsr10Vi, ElianaAsr20Vi

    assert ElianaAsr20Vi.model_id == "eliana-asr-2.0-vi"
    assert ElianaAsr20Vi.hf_repo == "nhathoangdev/Eliana-ASR-2.0-vi"
    assert len(ElianaAsr20Vi.revision) == 40 and ElianaAsr20Vi.revision != ElianaAsr10Vi.revision


@pytest.mark.parametrize("chunk", [0.16, 0.64, 1.0])
def test_eliana_accepts_only_the_trained_chunk(chunk):
    from vi_asr_bench.adapters.eliana import ElianaAsr10Vi

    with pytest.raises(ValueError, match="0.48"):
        ElianaAsr10Vi.__new__(ElianaAsr10Vi).transcribe_waveforms([SECOND], streaming_chunk_s=chunk)
