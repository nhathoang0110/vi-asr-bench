"""Phần dùng chung của các adapter gọi API trả phí.

Mỗi lệnh gọi đi qua sổ chi tiêu (`api_budget.Ledger`): ghi dự chi trước khi gửi, chốt bằng chi
phí thật sau khi có kết quả. Khóa API được đọc từ biến môi trường; nếu biến
`VI_ASR_BENCH_KEYS` trỏ tới một file `TÊN=GIÁ_TRỊ` thì file đó được nạp vào môi trường của
tiến trình. Không hàm nào ở đây in hay ghi lại giá trị khóa.
"""

from __future__ import annotations

import io
import os
import time
from abc import abstractmethod
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..api_budget import MAX_RETRIES, Ledger
from .base import SAMPLE_RATE, Adapter


class ApiRefused(Exception):
    """API từ chối chính nội dung của yêu cầu (không phải lỗi mạng hay lỗi máy chủ)."""


class ApiNotCharged(Exception):
    """Yêu cầu chắc chắn không bị tính tiền (quá tải, giới hạn tốc độ); được thử lại."""


def load_api_keys() -> None:
    """Nạp file khóa (nếu được khai) vào môi trường; biến đã có sẵn thì giữ nguyên."""
    path = os.environ.get("VI_ASR_BENCH_KEYS")
    if not path or not Path(path).is_file():
        return
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        name, separator, value = line.strip().partition("=")
        if separator and name and not name.startswith("#"):
            os.environ.setdefault(name.removeprefix("export ").strip(), value.strip().strip("'\""))


def require_key(name: str) -> str:
    load_api_keys()
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"thiếu biến môi trường {name}")
    return value


def flac_bytes(waveform: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(buffer, waveform, sample_rate, format="FLAC", subtype="PCM_16")
    return buffer.getvalue()


class ApiAdapter(Adapter):
    """Adapter của một API chép lời: lớp con chỉ cần viết `send`."""

    #: Tên nhà cung cấp trong sổ chi tiêu.
    provider: str
    #: Giá niêm yết, dùng để dự chi và để chốt khi API không trả thông tin chi phí.
    usd_per_audio_hour: float
    #: Mục đích ghi trong sổ; lớp con hoặc nơi gọi đổi được (ví dụ "label-audit").
    purpose: str = "benchmark"
    supports_streaming = False
    param_count = None
    concurrency = 4
    batch_seconds = 900.0

    def __init__(self, ledger: Ledger | None = None) -> None:
        self.ledger = ledger or Ledger()
        # Một lượt chạy có thể khai mục đích khác "benchmark" qua biến môi trường.
        self.purpose = os.environ.get("VI_ASR_BENCH_PURPOSE") or self.purpose

    @abstractmethod
    def send(self, audio: bytes, seconds: float) -> tuple[str, float | None]:
        """Gửi một file FLAC; trả về (văn bản, chi phí thật tính bằng USD hoặc None nếu API không báo).

        Ném `ApiRefused` khi API từ chối nội dung, `ApiNotCharged` khi bị giới hạn tốc độ hoặc
        máy chủ quá tải; mọi lỗi khác cũng được thử lại nhưng bị tính như đã chi.
        """

    def _one(self, waveform: np.ndarray) -> str:
        seconds = len(waveform) / SAMPLE_RATE
        estimate = seconds / 3600 * self.usd_per_audio_hour
        audio = flac_bytes(waveform)
        last_error: Exception | None = None
        for attempt in range(MAX_RETRIES):
            reservation = self.ledger.reserve(self.provider, estimate, self.purpose, note=f"{self.model_id} {seconds:.1f}s")
            try:
                text, actual = self.send(audio, seconds)
            except ApiRefused:
                # Yêu cầu đã tới nơi và bị từ chối: tính như đã chi, kết quả là chuỗi rỗng.
                self.ledger.settle(reservation, estimate)
                return ""
            except ApiNotCharged as err:
                self.ledger.release(reservation)
                last_error = err
                time.sleep(5.0 * 2**attempt)
                continue
            except Exception as err:  # lỗi mạng hoặc lỗi khác: không chắc có bị tính tiền hay không
                self.ledger.settle(reservation, estimate)
                last_error = err
                time.sleep(2.0 * 2**attempt)
                continue
            self.ledger.settle(reservation, estimate if actual is None else actual)
            return text.strip()
        raise RuntimeError(f"{self.model_id}: lỗi sau {MAX_RETRIES} lần thử: {last_error}") from last_error

    def transcribe_waveforms(self, waveforms: list[np.ndarray], sample_rate: int = SAMPLE_RATE,
                             streaming_chunk_s: float | None = None) -> list[str]:
        self.check_request(sample_rate, streaming_chunk_s)
        with ThreadPoolExecutor(self.concurrency) as pool:
            return list(pool.map(self._one, waveforms))
