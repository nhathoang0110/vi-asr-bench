"""Parakeet-CTC-0.6B tiếng Việt (NVIDIA), chạy bằng NeMo như hướng dẫn trên model card.

Model card nạp model bằng `ASRModel.from_pretrained`, hàm này không nhận revision. Adapter tải
đúng file `.nemo` ở commit đã ghim rồi nạp bằng `ASRModel.restore_from`: cùng checkpoint, cùng
cấu hình giải mã đóng gói trong file. Không bật LM 4-gram đi kèm repo (bảng chính không dùng LM).

Model chỉ có một ngôn ngữ đích (tiếng Việt, có xen tiếng Anh) nên không có tham số ngôn ngữ.
"""

from __future__ import annotations

import numpy as np

from .base import SAMPLE_RATE, Adapter


class ParakeetCtcVi(Adapter):
    model_id = "parakeet-ctc-0.6b-vi"
    hf_repo = "nvidia/parakeet-ctc-0.6b-Vietnamese"
    revision = "b0493142b49458810324e3db8be9e8e07b4ebc17"
    checkpoint_file = "parakeet-ctc-0.6b-vi.nemo"
    # Đếm lúc nạp: tổng tham số của model NeMo.
    param_count = None
    # Checkpoint trên Hugging Face chỉ có cách giải mã offline; chế độ streaming chỉ được nhắc
    # trong tài liệu NIM (dịch vụ đóng gói riêng), không phải cách gọi checkpoint này.
    supports_streaming = False
    batch_seconds = 480.0

    def __init__(self) -> None:
        import os

        # Xem ghi chú ở adapter Qwen3-ASR: tránh nhân Triton phải biên dịch lúc chạy.
        os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

        import torch
        from huggingface_hub import hf_hub_download
        from nemo.collections.asr.models import ASRModel

        path = hf_hub_download(self.hf_repo, self.checkpoint_file, revision=self.revision)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self._model = ASRModel.restore_from(path, map_location=device)
        self._model.eval()
        self.param_count = sum(p.numel() for p in self._model.parameters())

    def transcribe_waveforms(self, waveforms: list[np.ndarray], sample_rate: int = SAMPLE_RATE,
                             streaming_chunk_s: float | None = None) -> list[str]:
        self.check_request(sample_rate, streaming_chunk_s)
        if not waveforms:
            return []
        # NeMo nhận thẳng mảng sóng âm 16 kHz; model dùng attention toàn câu nên câu dài cả phút
        # vẫn vừa một lượt, không cần cắt.
        outputs = self._model.transcribe([np.asarray(w, dtype=np.float32) for w in waveforms],
                                         batch_size=16, verbose=False)
        # NeMo 2.x trả về Hypothesis có trường `text`; bản cũ hơn trả chuỗi.
        return [getattr(output, "text", output).strip() for output in outputs]
