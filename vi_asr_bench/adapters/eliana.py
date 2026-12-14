"""Eliana-ASR-1.0-vi và Eliana-ASR-2.0-vi, chạy bằng gói `eliana-asr` (PyPI) với trọng số trên Hugging Face.

Một bộ trọng số cho cả hai chế độ. Chế độ offline cho reader thấy cả câu; chế độ streaming chạy cả
câu một lần với mặt nạ attention theo chunk 0,48 giây (12 khung encoder 40 ms), nên logit của một
chunk chỉ phụ thuộc audio tới hết chunk đó. Kết quả trùng với `ElianaASR.stream()` (mặc định, `endpoint=False`)
nhận audio từng chunk (docstring của `ElianaASR.decode_waveforms` và `Stream` trong gói nêu điều này), và
`probe_streaming` của harness kiểm lại từ bên ngoài.

Câu dài hơn 28 giây được gói cắt tại chỗ lặng nhất trước mỗi mốc 28 giây (`eliana_asr.audio.split_long`).
"""

from __future__ import annotations

import numpy as np

from .base import SAMPLE_RATE, Adapter

_FRAMES_PER_SECOND = 25


class ElianaAsr10Vi(Adapter):
    model_id = "eliana-asr-1.0-vi"
    hf_repo = "nhathoangdev/Eliana-ASR-1.0-vi"
    revision = "71e006d44bf87e7eded109c969ac6ab06dc91b95"
    supports_streaming = True
    streaming_chunks_s = (0.48,)
    batch_seconds = 600.0

    def __init__(self) -> None:
        import torch
        from eliana_asr import ElianaASR

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._asr = ElianaASR.from_pretrained(self.hf_repo, device=device, revision=self.revision)
        self.param_count = sum(p.numel() for p in self._asr.model.parameters())

    def transcribe_waveforms(self, waveforms: list[np.ndarray], sample_rate: int = SAMPLE_RATE,
                             streaming_chunk_s: float | None = None) -> list[str]:
        self.check_request(sample_rate, streaming_chunk_s)
        chunk_frames = None
        if streaming_chunk_s is not None:
            if streaming_chunk_s not in self.streaming_chunks_s:
                raise ValueError(f"{self.model_id} chỉ hỗ trợ streaming với chunk 0.48 giây, nhận {streaming_chunk_s}")
            chunk_frames = round(streaming_chunk_s * _FRAMES_PER_SECOND)
        pieces = self._asr.decode_waveforms(waveforms, chunk_frames=chunk_frames, batch_seconds=self.batch_seconds)
        return [self._asr._join(item) for item in pieces]


class ElianaAsr20Vi(ElianaAsr10Vi):
    """Bản 2.0: cùng cách gọi; mức phạt blank cố định đọc từ `config.json` của repo, gói áp nó ở cả hai chế độ."""
    model_id = "eliana-asr-2.0-vi"
    hf_repo = "nhathoangdev/Eliana-ASR-2.0-vi"
    revision = "7215286ed2d112a70132a7aff0bbd10c60111d8b"
