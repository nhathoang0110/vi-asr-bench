"""Cohere Transcribe 2 và bản Nano (tháng 12/2026), chạy bằng trọng số mở tại chỗ như hướng dẫn trên model card.

Cả hai không stream được và bản 2 tỷ tham số vượt trần 400 triệu của hạng, nên chúng là dòng tham chiếu trong bảng.
Ngôn ngữ được khai rõ là tiếng Việt; kiểu chép là `verbatim` (mặc định của model, giữ từ đệm và từ lặp) vì nhãn của
các tập test chép nguyên lời nói.
"""

from __future__ import annotations

import numpy as np

from .base import SAMPLE_RATE, Adapter


class CohereTranscribe2(Adapter):
    model_id = "cohere-transcribe-2.0"
    hf_repo = "CohereLabs/cohere-transcribe-2.0"
    revision = "48365bd792a8542f8a833ee468c261106a9dc80d"
    # Số tham số theo siêu dữ liệu safetensors của repo.
    param_count = 2_147_302_279
    supports_streaming = False
    batch_seconds = 480.0

    def __init__(self) -> None:
        import os

        # Xem ghi chú ở adapter Qwen3-ASR: tránh nhân Triton phải biên dịch lúc chạy.
        os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
        # transformers mặc định tải nhân tăng tốc từ Hub (gói kernels), nhân này cũng biên dịch bằng Triton lúc chạy.
        os.environ.setdefault("USE_HUB_KERNELS", "NO")

        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(self.hf_repo, revision=self.revision)
        self._model = AutoModelForSpeechSeq2Seq.from_pretrained(self.hf_repo, revision=self.revision,
                                                                device_map="cuda:0")

    def transcribe_waveforms(self, waveforms: list[np.ndarray], sample_rate: int = SAMPLE_RATE,
                             streaming_chunk_s: float | None = None) -> list[str]:
        self.check_request(sample_rate, streaming_chunk_s)
        # Câu dài hơn 35 giây được bộ xử lý cắt ở chỗ lặng rồi ghép lại theo audio_chunk_index.
        inputs = self._processor.apply_transcription_request(list(waveforms), language="vi")
        chunk_index = inputs["audio_chunk_index"]
        inputs = inputs.to(self._model.device, dtype=self._model.dtype)
        outputs = self._model.generate(**inputs)
        texts = self._processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=chunk_index)
        return [text.strip() for text in texts]


class CohereTranscribe2Nano(CohereTranscribe2):
    model_id = "cohere-transcribe-2.0-nano"
    hf_repo = "CohereLabs/cohere-transcribe-2.0-nano"
    revision = "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8"
    param_count = 456_018_823
