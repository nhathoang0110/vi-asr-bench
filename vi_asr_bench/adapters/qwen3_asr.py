"""Qwen3-ASR-1.7B và Qwen3-ASR-0.6B (Alibaba), chạy bằng gói `qwen-asr` với backend transformers.

Hai cỡ dùng cùng một cách gọi theo model card (`Qwen3ASRModel.from_pretrained` rồi `transcribe`).
"""

from __future__ import annotations

import numpy as np

from .base import SAMPLE_RATE, Adapter


class Qwen3Asr(Adapter):
    model_id = "qwen3-asr-1.7b"
    hf_repo = "Qwen/Qwen3-ASR-1.7B"
    revision = "7278e1e70fe206f11671096ffdd38061171dd6e5"
    # Số tham số theo siêu dữ liệu safetensors của repo.
    param_count = 2_349_217_408
    # Chế độ streaming của tác giả chỉ có ở backend vLLM, adapter này không dùng.
    supports_streaming = False
    batch_seconds = 480.0

    def __init__(self) -> None:
        import os

        # torch 2.14 chuyển một số phép tính (ở đây là tích ngoài trong mã hóa vị trí) sang nhân
        # Triton, vốn phải biên dịch C với header Python ngay trên máy chạy. Tắt trước khi nạp
        # torch để dùng đường tính mặc định: cùng phép toán, không cần trình biên dịch.
        os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

        import torch
        from qwen_asr import Qwen3ASRModel

        self._model = Qwen3ASRModel.from_pretrained(
            self.hf_repo, revision=self.revision, dtype=torch.bfloat16, device_map="cuda:0",
            max_inference_batch_size=32,
            # Câu dài nhất của suite gần 50 giây; 256 token trong ví dụ của tác giả không đủ.
            max_new_tokens=1024,
        )

    def transcribe_waveforms(self, waveforms: list[np.ndarray], sample_rate: int = SAMPLE_RATE,
                             streaming_chunk_s: float | None = None) -> list[str]:
        self.check_request(sample_rate, streaming_chunk_s)
        # Suite chỉ có tiếng Việt: khai ngôn ngữ để model không phải đoán trên câu ngắn.
        results = self._model.transcribe(audio=[(waveform, sample_rate) for waveform in waveforms],
                                         language="Vietnamese")
        return [(result.text or "").strip() for result in results]


class Qwen3Asr06B(Qwen3Asr):
    model_id = "qwen3-asr-0.6b"
    hf_repo = "Qwen/Qwen3-ASR-0.6B"
    revision = "5eb144179a02acc5e5ba31e748d22b0cf3e303b0"
    # Số tham số theo siêu dữ liệu safetensors của repo.
    param_count = 938_008_576
