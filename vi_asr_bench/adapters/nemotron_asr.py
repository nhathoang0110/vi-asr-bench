"""Nemotron-3.5-ASR-Streaming-0.6B (NVIDIA), FastConformer cache-aware + RNN-T, chạy bằng transformers.

Nguồn cách gọi (đọc ngày 2026-12-02): model card huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b,
mục "Transformers usage" (cần transformers >= 5.13). Model đa ngôn ngữ, điều kiện hóa bằng nhãn ngôn
ngữ; tiếng Việt (`vi-VN`) thuộc nhóm "transcription-ready". Adapter luôn truyền `language="vi-VN"`
và bỏ token đặc biệt khi giải mã, đúng như ví dụ trên card.

- Offline: ví dụ "Offline transcription" của card (`processor(...)` rồi `model.generate`).
- Streaming: ví dụ "Streaming transcription" của card. Đặc trưng được sinh từng chunk từ audio tới
  thời điểm đó và đưa vào `generate` qua một generator, nên model không có trong tay audio xa hơn
  chunk đang xử lý. Cỡ chunk là khung hiện tại cộng ngữ cảnh phải, tính bằng khung 80 ms; card
  liệt kê ngữ cảnh phải 0, 1, 3, 6, 13 khung, tức chunk 0,08 / 0,16 / 0,32 / 0,56 / 1,12 giây.
"""

from __future__ import annotations

import numpy as np

from .base import SAMPLE_RATE, Adapter

LANGUAGE = "vi-VN"
#: Cỡ chunk (giây) -> số khung ngữ cảnh phải, theo bảng "Setting up Streaming Configuration".
LOOKAHEAD_FRAMES = {0.08: 0, 0.16: 1, 0.32: 3, 0.56: 6, 1.12: 13}


class NemotronAsrStreaming06B(Adapter):
    model_id = "nemotron-3.5-asr-streaming-0.6b"
    hf_repo = "nvidia/nemotron-3.5-asr-streaming-0.6b"
    revision = "ea30d66debe3740a08b573244286791d423d6b3e"
    # Đếm lúc nạp: tổng tham số của model transformers.
    param_count = None
    supports_streaming = True
    batch_seconds = 480.0

    def __init__(self) -> None:
        import os

        # Xem ghi chú ở adapter Qwen3-ASR: tránh nhân Triton phải biên dịch lúc chạy.
        os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

        import torch
        from transformers import AutoModelForRNNT, AutoProcessor

        self._torch = torch
        self._processor = AutoProcessor.from_pretrained(self.hf_repo, revision=self.revision)
        # Streaming đổi số khung nhìn trước của processor (`set_num_lookahead_tokens`), và processor
        # đưa số đó vào đầu vào của `generate`. Một processor riêng cho streaming giữ chế độ offline
        # luôn chạy với cấu hình mặc định của checkpoint.
        self._stream_processor = AutoProcessor.from_pretrained(self.hf_repo, revision=self.revision)
        self._model = AutoModelForRNNT.from_pretrained(self.hf_repo, revision=self.revision)
        self._model.to("cuda:0" if torch.cuda.is_available() else "cpu").eval()
        self.param_count = sum(p.numel() for p in self._model.parameters())

    def supported_chunks(self) -> list[float]:
        return sorted(LOOKAHEAD_FRAMES)

    def transcribe_waveforms(self, waveforms: list[np.ndarray], sample_rate: int = SAMPLE_RATE,
                             streaming_chunk_s: float | None = None) -> list[str]:
        self.check_request(sample_rate, streaming_chunk_s)
        if streaming_chunk_s is not None and streaming_chunk_s not in LOOKAHEAD_FRAMES:
            raise ValueError(f"{self.model_id}: không có cấu hình streaming cho chunk {streaming_chunk_s:g} giây; "
                             f"các cỡ được hỗ trợ: {', '.join(f'{c:g}' for c in self.supported_chunks())}")
        waveforms = [np.ascontiguousarray(waveform, dtype=np.float32) for waveform in waveforms]
        if not waveforms:
            return []
        with self._torch.inference_mode():
            if streaming_chunk_s is None:
                return self._offline(waveforms)
            return [self._streaming(waveform, streaming_chunk_s) for waveform in waveforms]

    def _decode(self, sequences) -> list[str]:
        return [text.strip() for text in self._processor.batch_decode(sequences, skip_special_tokens=True)]

    def _offline(self, waveforms: list[np.ndarray]) -> list[str]:
        # Gộp cả lô vào một lần `generate`, có đệm và attention mask. Đo trên 16 câu FLEURS dev:
        # nhanh hơn chừng 9 lần so với từng câu; 14 câu giống hệt, 2 câu chỉ khác dấu chấm cuối câu,
        # thứ bộ chuẩn hóa bỏ đi.
        inputs = self._processor(waveforms, sampling_rate=SAMPLE_RATE, language=LANGUAGE, return_tensors="pt",
                                 padding=True)
        inputs = inputs.to(self._model.device, dtype=self._model.dtype)
        output = self._model.generate(**inputs, return_dict_in_generate=True)
        return self._decode(output.sequences)

    # Streaming giải mã từng câu một, đúng như ví dụ trên card.

    def _streaming(self, waveform: np.ndarray, chunk_s: float) -> str:
        processor = self._stream_processor
        processor.set_num_lookahead_tokens(LOOKAHEAD_FRAMES[chunk_s])
        device, dtype = self._model.device, self._model.dtype
        # Ví dụ trên card dừng khi phần audio còn lại không đủ một chunk, tức bỏ mất tới gần một
        # chunk cuối câu. Adapter thêm lặng dài hơn một chunk sau câu để chunk cuối được xử lý; đây
        # là lặng, không phải audio thật, nên không cho model nhìn trước thêm gì.
        tail = processor.num_samples_per_audio_chunk + processor.feature_extractor.n_fft
        waveform = np.concatenate([waveform, np.zeros(tail, dtype=np.float32)])
        first = processor(waveform[:processor.num_samples_first_audio_chunk], sampling_rate=SAMPLE_RATE,
                          is_streaming=True, is_first_audio_chunk=True, language=LANGUAGE, return_tensors="pt")
        first = first.to(device, dtype=dtype)

        def features():
            yield first.input_features[:, :processor.num_mel_frames_first_audio_chunk, :]
            frame = processor.num_mel_frames_first_audio_chunk
            hop, n_fft = processor.feature_extractor.hop_length, processor.feature_extractor.n_fft
            start = frame * hop - n_fft // 2
            while (end := start + processor.num_samples_per_audio_chunk) < waveform.shape[0]:
                chunk = processor(waveform[start:end], sampling_rate=SAMPLE_RATE, is_streaming=True,
                                  is_first_audio_chunk=False, language=LANGUAGE, return_tensors="pt")
                yield chunk.to(device, dtype=dtype).input_features
                frame += processor.num_mel_frames_per_audio_chunk
                start = frame * hop - n_fft // 2

        output = self._model.generate(**{**first, "input_features": features()}, return_dict_in_generate=True)
        return self._decode(output.sequences)[0]
