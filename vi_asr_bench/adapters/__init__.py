"""Sổ đăng ký adapter: định danh model -> lớp adapter và môi trường Python của nó.

Mỗi adapter chạy trong môi trường riêng, dựng từ file khóa `envs/<tên>.lock` bằng
`scripts/setup_adapter_env.sh`. Module của adapter chỉ được nạp khi model đó được gọi.

    python -m vi_asr_bench.adapters <model-id>     # in tên môi trường của model
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # tra sổ đăng ký không được cần tới thư viện ngoài
    from .base import Adapter


@dataclass(frozen=True)
class Entry:
    target: str        # "module:Lớp"
    environment: str   # tên file khóa trong envs/, không kèm đuôi


REGISTRY: dict[str, Entry] = {
    "phowhisper-large": Entry("vi_asr_bench.adapters.phowhisper:PhoWhisperLarge", "phowhisper"),
    "qwen3-asr-1.7b": Entry("vi_asr_bench.adapters.qwen3_asr:Qwen3Asr", "qwen3-asr"),
    "gemini-3.5-transcribe": Entry("vi_asr_bench.adapters.api_gemini:GeminiTranscribe", "api"),
    "elevenlabs-scribe-v2": Entry("vi_asr_bench.adapters.api_elevenlabs:ElevenLabsScribeV2", "api"),
    "mai-transcribe-2": Entry("vi_asr_bench.adapters.api_azure_mai:MaiTranscribe2", "api"),
    "cohere-transcribe-03-2026": Entry("vi_asr_bench.adapters.cohere_transcribe:CohereTranscribe", "cohere"),
    "cohere-transcribe-2.0": Entry("vi_asr_bench.adapters.cohere_transcribe_2:CohereTranscribe2", "cohere2"),
    "cohere-transcribe-2.0-nano": Entry("vi_asr_bench.adapters.cohere_transcribe_2:CohereTranscribe2Nano", "cohere2"),
    "parakeet-ctc-0.6b-vi": Entry("vi_asr_bench.adapters.parakeet_ctc_vi:ParakeetCtcVi", "parakeet"),
    "parakeet-tdt-0.6b-v3-vi": Entry("vi_asr_bench.adapters.parakeet_tdt_vi:ParakeetTdtVi", "parakeet"),
    "chunkformer-large-vie": Entry("vi_asr_bench.adapters.chunkformer:ChunkFormerLargeVie", "chunkformer"),
    "vietasr-zipformer-68m": Entry("vi_asr_bench.adapters.vietasr:VietAsrZipformer", "sherpa-onnx"),
    "zipformer-30m-rnnt-6000h": Entry("vi_asr_bench.adapters.zipformer_30m:Zipformer30M", "sherpa-onnx"),
    "zipformer-30m-rnnt-streaming-6000h": Entry("vi_asr_bench.adapters.zipformer_30m:Zipformer30MStreaming",
                                                "sherpa-onnx"),
    "gipformer-1.5": Entry("vi_asr_bench.adapters.gipformer:Gipformer15", "sherpa-onnx"),
    "viegem-asr": Entry("vi_asr_bench.adapters.viegem:VieGemAsr", "viegem"),
    "vietnote-zipformer-78m-streaming": Entry("vi_asr_bench.adapters.vietnote:VietNoteZipformer78M", "sherpa-onnx"),
    "zipformer-150m-cr-ctc-rnnt-6000h": Entry("vi_asr_bench.adapters.zipformer_150m:Zipformer150M", "sherpa-onnx"),
    "whisper-large-v3": Entry("vi_asr_bench.adapters.whisper:WhisperLargeV3", "phowhisper"),
    "whisper-large-v3-turbo": Entry("vi_asr_bench.adapters.whisper:WhisperLargeV3Turbo", "phowhisper"),
    "whisper-large-v2": Entry("vi_asr_bench.adapters.whisper:WhisperLargeV2", "phowhisper"),
    "whisper-medium": Entry("vi_asr_bench.adapters.whisper:WhisperMedium", "phowhisper"),
    "whisper-small": Entry("vi_asr_bench.adapters.whisper:WhisperSmall", "phowhisper"),
    "qwen3-asr-0.6b": Entry("vi_asr_bench.adapters.qwen3_asr:Qwen3Asr06B", "qwen3-asr"),
    "phowhisper-medium": Entry("vi_asr_bench.adapters.phowhisper:PhoWhisperMedium", "phowhisper"),
    "phowhisper-small": Entry("vi_asr_bench.adapters.phowhisper:PhoWhisperSmall", "phowhisper"),
    "phowhisper-base": Entry("vi_asr_bench.adapters.phowhisper:PhoWhisperBase", "phowhisper"),
    "phowhisper-tiny": Entry("vi_asr_bench.adapters.phowhisper:PhoWhisperTiny", "phowhisper"),
    "phoasr-whisper-small": Entry("vi_asr_bench.adapters.phoasr:PhoAsrWhisperSmall", "phowhisper"),
    "erax-wow-turbo-v1.1": Entry("vi_asr_bench.adapters.erax_wow:EraXWowTurboV11", "phowhisper"),
    "wav2vec2-base-vietnamese-250h": Entry("vi_asr_bench.adapters.wav2vec2_vi:Wav2Vec2BaseVietnamese250h",
                                           "phowhisper"),
    "wav2vec2-large-vi-vlsp2020": Entry("vi_asr_bench.adapters.wav2vec2_vi:Wav2Vec2LargeViVlsp2020", "phowhisper"),
    "chunkformer-rnnt-large-vie": Entry("vi_asr_bench.adapters.chunkformer:ChunkFormerRnntLargeVie", "chunkformer"),
    "nemotron-3.5-asr-streaming-0.6b": Entry("vi_asr_bench.adapters.nemotron_asr:NemotronAsrStreaming06B",
                                             "nemotron"),
    "viet-asr-86m": Entry("vi_asr_bench.adapters.viet_asr:VietAsr86M", "sherpa-onnx"),
    "eliana-asr-1.0-vi": Entry("vi_asr_bench.adapters.eliana:ElianaAsr10Vi", "eliana"),
    "eliana-asr-2.0-vi": Entry("vi_asr_bench.adapters.eliana:ElianaAsr20Vi", "eliana"),
}

try:  # Sổ đăng ký bổ sung tùy chọn, nạp thêm nếu có.
    from ._internal import INTERNAL_REGISTRY
except ImportError:
    INTERNAL_REGISTRY = {}
REGISTRY.update(INTERNAL_REGISTRY)


def entry_for(model_id: str) -> Entry:
    try:
        return REGISTRY[model_id]
    except KeyError:
        raise KeyError(f"không có adapter cho {model_id!r}; đã đăng ký: {sorted(REGISTRY)}") from None


def load_adapter(model_id: str) -> Adapter:
    module_name, class_name = entry_for(model_id).target.split(":")
    return getattr(importlib.import_module(module_name), class_name)()
