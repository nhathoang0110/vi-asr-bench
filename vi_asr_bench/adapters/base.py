"""Hợp đồng chung của mọi adapter model.

Một adapter bọc một model (chạy tại chỗ hoặc qua API) sau đúng một hàm:

    transcribe_waveforms(waveforms, sample_rate=16000, streaming_chunk_s=None) -> list[str]

- `waveforms`: danh sách mảng float32 một chiều, mono, 16 kHz, do harness chuẩn bị giống nhau
  cho mọi model.
- `streaming_chunk_s=None`: chép lời offline bằng cách giải mã mặc định của tác giả, không
  dùng mô hình ngôn ngữ ngoài.
- `streaming_chunk_s=c`: chép lời theo kiểu streaming, model chỉ được nhìn trước tối đa một
  chunk dài `c` giây. Chỉ adapter có `supports_streaming = True` mới nhận tham số này.

Kết quả là văn bản thô của model; việc chuẩn hóa thuộc về phần chấm.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


class Adapter(ABC):
    #: Định danh dùng trong tên thư mục kết quả và trong bảng.
    model_id: str
    #: Số tham số của model; None khi nhà cung cấp không công bố (model API).
    param_count: int | None = None
    #: Model có chế độ streaming chính thức hay không.
    supports_streaming: bool = False
    #: Tổng thời lượng audio sau khi đệm mà harness gửi trong một lần gọi.
    batch_seconds: float = 240.0

    @abstractmethod
    def transcribe_waveforms(self, waveforms: list[np.ndarray], sample_rate: int = SAMPLE_RATE,
                             streaming_chunk_s: float | None = None) -> list[str]:
        """Chép lời một lô sóng âm; trả về đúng một chuỗi cho mỗi sóng âm, cùng thứ tự."""

    def transcribe_paths(self, paths: list[Path], streaming_chunk_s: float | None = None) -> list[str]:
        return self.transcribe_waveforms([read_audio(path) for path in paths], SAMPLE_RATE, streaming_chunk_s)

    def check_request(self, sample_rate: int, streaming_chunk_s: float | None) -> None:
        """Adapter gọi ở đầu `transcribe_waveforms` để từ chối yêu cầu nằm ngoài hợp đồng."""
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"{self.model_id}: harness chỉ gửi audio {SAMPLE_RATE} Hz, nhận {sample_rate}")
        if streaming_chunk_s is not None:
            if not self.supports_streaming:
                raise ValueError(f"{self.model_id} không có chế độ streaming")
            if streaming_chunk_s <= 0:
                raise ValueError("cỡ chunk streaming phải dương")


def read_audio(path: Path) -> np.ndarray:
    """Đọc một file audio của suite (FLAC mono 16 kHz do script tải tạo ra)."""
    import soundfile as sf

    waveform, rate = sf.read(path, dtype="float32", always_2d=False)
    if rate != SAMPLE_RATE or waveform.ndim != 1:
        raise ValueError(f"{path}: cần audio mono {SAMPLE_RATE} Hz")
    return waveform
