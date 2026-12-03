"""Cohere Transcribe 03-2026, chạy bằng trọng số mở tại chỗ như hướng dẫn trên model card.

Đây là model 2 tỷ tham số, không thuộc hạng nhanh/streaming; nó có mặt trong bảng như một dòng
tham chiếu. Bản chép lời lấy từ trọng số mở, không gọi API của Cohere.
"""

from __future__ import annotations

import numpy as np

from .base import SAMPLE_RATE, Adapter


class CohereTranscribe(Adapter):
    model_id = "cohere-transcribe-03-2026"
    hf_repo = "CohereLabs/cohere-transcribe-03-2026"
    revision = "d552dadc2922ba6f6c1f994f8db904d52dcaf942"
    # Số tham số theo siêu dữ liệu safetensors của repo.
    param_count = 2_065_804_048
    supports_streaming = False
    batch_seconds = 480.0

    def __init__(self) -> None:
        import os

        # Xem ghi chú ở adapter Qwen3-ASR: tránh nhân Triton phải biên dịch lúc chạy.
        os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

        from transformers import AutoProcessor, CohereAsrForConditionalGeneration

        self._processor = AutoProcessor.from_pretrained(self.hf_repo, revision=self.revision)
        self._model = CohereAsrForConditionalGeneration.from_pretrained(
            self.hf_repo, revision=self.revision, device_map="cuda:0")

    def transcribe_waveforms(self, waveforms: list[np.ndarray], sample_rate: int = SAMPLE_RATE,
                             streaming_chunk_s: float | None = None) -> list[str]:
        self.check_request(sample_rate, streaming_chunk_s)
        # Câu dài hơn giới hạn của model được bộ xử lý cắt thành đoạn rồi tự ghép lại.
        inputs = self._processor(list(waveforms), sampling_rate=sample_rate, return_tensors="pt", language="vi")
        chunk_index = inputs.get("audio_chunk_index")
        inputs.to(self._model.device, dtype=self._model.dtype)
        # Ví dụ của tác giả dùng 256 token; một đoạn 30 giây tiếng Việt nói nhanh có thể dài hơn thế.
        outputs = self._model.generate(**inputs, max_new_tokens=512)
        texts = self._processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=chunk_index, language="vi")
        return [text.strip() for text in texts]
