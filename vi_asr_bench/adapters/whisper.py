"""Các model họ Whisper, chạy bằng pipeline `automatic-speech-recognition` của transformers.

Cách gọi theo model card của từng repo (mục "Usage" và "Long-Form Transcription"):

- Whisper chỉ nhận 30 giây mỗi lần; câu dài hơn được pipeline cắt thành đoạn 30 giây
  (`chunk_length_s=30`), đúng thuật toán "chunked" mà card hướng dẫn khi chép lời theo lô.
- Kiểu số: card của whisper-large-v3 và whisper-large-v3-turbo nạp model ở float16 khi có GPU;
  card của whisper-small, whisper-medium, whisper-large-v2 và của PhoWhisper không đặt kiểu số,
  tức float32. Mỗi adapter dùng đúng kiểu số của card.
- Ngôn ngữ: card của OpenAI viết rằng khi biết trước ngôn ngữ của audio thì truyền nó cho
  pipeline (`generate_kwargs={"language": ...}`). Suite chỉ có tiếng Việt, nên adapter của các
  model OpenAI khai tiếng Việt và tác vụ chép lời, để model không phải đoán ngôn ngữ trên câu ngắn
  (giống adapter Qwen3-ASR). PhoWhisper đã được tinh chỉnh riêng cho tiếng Việt và card không
  truyền ngôn ngữ, nên adapter của nó cũng không truyền.

Không có chế độ streaming: Whisper giải mã tự hồi quy trên cả cửa sổ 30 giây.
"""

from __future__ import annotations

import numpy as np

from .base import SAMPLE_RATE, Adapter


class WhisperPipeline(Adapter):
    hf_repo: str
    revision: str
    #: Kiểu số khi chạy trên GPU theo model card; None là mặc định của transformers (float32).
    gpu_dtype: str | None = None
    #: Ngôn ngữ truyền cho bộ sinh; None để model tự nhận ngôn ngữ như card.
    language: str | None = None
    supports_streaming = False
    batch_seconds = 480.0
    batch_size = 16

    def __init__(self) -> None:
        import torch
        from transformers import pipeline

        on_gpu = torch.cuda.is_available()
        options = {}
        if on_gpu and self.gpu_dtype is not None:
            options["torch_dtype"] = getattr(torch, self.gpu_dtype)
        self._pipe = pipeline(
            "automatic-speech-recognition", model=self.hf_repo, revision=self.revision,
            chunk_length_s=30, device=0 if on_gpu else -1, **options,
        )
        self.param_count = sum(p.numel() for p in self._pipe.model.parameters())

    def transcribe_waveforms(self, waveforms: list[np.ndarray], sample_rate: int = SAMPLE_RATE,
                             streaming_chunk_s: float | None = None) -> list[str]:
        self.check_request(sample_rate, streaming_chunk_s)
        inputs = [{"raw": waveform, "sampling_rate": sample_rate} for waveform in waveforms]
        options = {}
        if self.language is not None:
            options["generate_kwargs"] = {"language": self.language, "task": "transcribe"}
        outputs = self._pipe(inputs, batch_size=self.batch_size, **options)
        return [output["text"].strip() for output in outputs]


class _OpenAiWhisper(WhisperPipeline):
    language = "vietnamese"


class WhisperLargeV3(_OpenAiWhisper):
    model_id = "whisper-large-v3"
    hf_repo = "openai/whisper-large-v3"
    revision = "06f233fe06e710322aca913c1bc4249a0d71fce1"
    gpu_dtype = "float16"


class WhisperLargeV3Turbo(_OpenAiWhisper):
    model_id = "whisper-large-v3-turbo"
    hf_repo = "openai/whisper-large-v3-turbo"
    revision = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
    gpu_dtype = "float16"


class WhisperLargeV2(_OpenAiWhisper):
    model_id = "whisper-large-v2"
    hf_repo = "openai/whisper-large-v2"
    revision = "ae4642769ce2ad8fc292556ccea8e901f1530655"


class WhisperMedium(_OpenAiWhisper):
    model_id = "whisper-medium"
    hf_repo = "openai/whisper-medium"
    revision = "abdf7c39ab9d0397620ccaea8974cc764cd0953e"


class WhisperSmall(_OpenAiWhisper):
    model_id = "whisper-small"
    hf_repo = "openai/whisper-small"
    revision = "973afd24965f72e36ca33b3055d56a652f456b4d"
