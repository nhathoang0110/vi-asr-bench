"""Phần chung của các adapter Zipformer transducer chạy bằng sherpa-onnx.

Cả ba model họ Zipformer trong bảng (VietASR, Zipformer-30M của hynt, gipformer) đều được tác giả
phát hành dưới dạng ba file ONNX encoder/decoder/joiner kèm bảng token, và đều chỉ đường chạy
bằng sherpa-onnx. Adapter dùng đúng các file đó, ghim theo revision của repo Hugging Face.

Chạy bằng CPU, trên mọi số nhân mà tiến trình được cấp. Bản sherpa-onnx dựng cho CUDA cần
`libasound.so.2` và thư viện CUDA của hệ thống, nên adapter không dùng GPU; model chỉ 25–70 triệu
tham số nên CPU vẫn đủ nhanh.

Chế độ streaming chỉ có khi tác giả phát hành checkpoint streaming: mỗi checkpoint được export
cho đúng một cỡ chunk, nên adapter chỉ nhận những cỡ chunk có checkpoint và từ chối cỡ khác.
Mỗi định danh model là đúng một bộ trọng số: model có checkpoint offline và checkpoint streaming
riêng thì là hai định danh.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from .base import SAMPLE_RATE, Adapter

FEATURE_DIM = 80
#: Khoảng lặng thêm vào sau câu ở chế độ streaming, ngoài một chunk, để bộ giải mã xử lý hết
#: chunk cuối (chunk cuối cần thêm 13 khung đặc trưng, tức 0,13 giây, ở bên phải). Demo của tác
#: giả chỉ thêm 0,3 giây, không đủ cho chunk từ 0,64 giây trở lên. Đây là lặng, không phải audio
#: thật, nên không cho model nhìn trước thêm gì.
TAIL_PADDING_S = 0.3
#: Khi cắt câu quá dài: tìm cửa sổ 0,2 giây có năng lượng thấp nhất, bắt đầu từ giây thứ 20 của đoạn.
CUT_SEARCH_FROM_S = 20.0
CUT_WINDOW_S = 0.2


def split_at_quiet(waveform: np.ndarray, max_seconds: float) -> list[np.ndarray]:
    """Cắt sóng âm thành các đoạn không dài quá `max_seconds`, mỗi lần cắt ở chỗ lặng nhất.

    Mỗi điểm cắt là giữa cửa sổ 0,2 giây có năng lượng trung bình thấp nhất trong khoảng từ giây 20
    đến `max_seconds` của phần còn lại. Câu không dài quá `max_seconds` được giữ nguyên.
    """
    limit = round(max_seconds * SAMPLE_RATE)
    start, window = round(CUT_SEARCH_FROM_S * SAMPLE_RATE), round(CUT_WINDOW_S * SAMPLE_RATE)
    pieces = []
    while len(waveform) > limit:
        energy = np.convolve(np.square(waveform[start:limit], dtype=np.float64), np.ones(window), "valid")
        cut = start + int(np.argmin(energy)) + window // 2
        pieces.append(waveform[:cut])
        waveform = waveform[cut:]
    return pieces + [waveform]


@dataclass(frozen=True)
class TransducerFiles:
    """Bốn file của một checkpoint transducer trong một repo Hugging Face, ghim theo revision."""

    repo: str
    revision: str
    encoder: str
    decoder: str
    joiner: str
    tokens: str

    def download(self) -> dict[str, str]:
        """Tải (hoặc lấy từ cache) bốn file; trả về đường dẫn cục bộ theo tên tham số của sherpa-onnx."""
        from huggingface_hub import hf_hub_download

        return {name: hf_hub_download(self.repo, getattr(self, name), revision=self.revision)
                for name in ("encoder", "decoder", "joiner", "tokens")}


def cpu_threads() -> int:
    """Số nhân CPU tiến trình được phép dùng (theo giới hạn mà hệ thống cấp cho tiến trình), ít nhất 1."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:  # macOS không có sched_getaffinity
        return max(1, os.cpu_count() or 1)


class SherpaTransducer(Adapter):
    #: Checkpoint dùng cho chế độ offline. None với model chỉ có checkpoint streaming.
    offline_files: TransducerFiles | None = None
    #: Cỡ chunk tính bằng giây -> checkpoint streaming chính thức của tác giả cho cỡ đó.
    streaming_files: dict[float, TransducerFiles] = {}
    #: Với model chỉ có checkpoint streaming: chế độ offline giải mã streaming ở cỡ chunk này.
    offline_chunk_s: float | None = None
    # Cách giải mã mặc định của tác giả; mỗi adapter ghi rõ căn cứ.
    decoding_method: str = "modified_beam_search"
    max_active_paths: int = 4
    blank_penalty: float = 0.0
    batch_seconds = 240.0
    #: Độ dài tối đa (giây) checkpoint offline nhận được trong một lần giải mã. Câu dài hơn được cắt
    #: tại chỗ lặng (`split_at_quiet`), chép lời từng đoạn rồi nối lại. None: không giới hạn.
    max_offline_seconds: float | None = None

    def __init__(self) -> None:
        if self.supports_streaming != bool(self.streaming_files):
            raise TypeError(f"{self.model_id}: supports_streaming phải khớp với danh sách checkpoint streaming")
        if (self.offline_files is None) == (self.offline_chunk_s is None):
            raise TypeError(f"{self.model_id}: cần đúng một trong offline_files và offline_chunk_s")
        if self.offline_chunk_s is not None and self.offline_chunk_s not in self.streaming_files:
            raise TypeError(f"{self.model_id}: offline_chunk_s phải là một cỡ chunk có checkpoint streaming")
        self._threads = cpu_threads()
        self._offline = None if self.offline_files is None else self._recognizer(self.offline_files, online=False)
        self._online: dict[float, object] = {}

    def supported_chunks(self) -> list[float]:
        return sorted(self.streaming_files)

    def _recognizer(self, files: TransducerFiles, online: bool):
        import sherpa_onnx

        factory = sherpa_onnx.OnlineRecognizer if online else sherpa_onnx.OfflineRecognizer
        return factory.from_transducer(
            **files.download(), num_threads=self._threads, sample_rate=SAMPLE_RATE, feature_dim=FEATURE_DIM,
            decoding_method=self.decoding_method, max_active_paths=self.max_active_paths,
            blank_penalty=self.blank_penalty, provider="cpu",
        )

    def transcribe_waveforms(self, waveforms: list[np.ndarray], sample_rate: int = SAMPLE_RATE,
                             streaming_chunk_s: float | None = None) -> list[str]:
        self.check_request(sample_rate, streaming_chunk_s)
        if streaming_chunk_s is not None and streaming_chunk_s not in self.streaming_files:
            raise ValueError(f"{self.model_id}: không có checkpoint streaming cho chunk {streaming_chunk_s:g} giây; "
                             f"các cỡ được hỗ trợ: {', '.join(f'{c:g}' for c in self.supported_chunks())}")
        waveforms = [np.ascontiguousarray(waveform, dtype=np.float32) for waveform in waveforms]
        for waveform in waveforms:
            if waveform.ndim != 1 or waveform.size == 0:
                raise ValueError(f"{self.model_id}: cần sóng âm mono một chiều, không rỗng")
        if streaming_chunk_s is None:
            if self.offline_chunk_s is not None:
                return self._transcribe_streaming(waveforms, self.offline_chunk_s)
            return self._transcribe_offline(waveforms)
        return self._transcribe_streaming(waveforms, streaming_chunk_s)

    # Mỗi câu được giải mã riêng, không gộp lô trong sherpa-onnx: gộp lô đổi kích thước phép nhân
    # ma trận nên đổi kết quả số học chút ít, đủ để beam search chọn khác đi. Giải mã riêng thì bản
    # chép lời của một câu không phụ thuộc những câu nằm cùng lô hay việc chạy lại từ giữa chừng.

    def _transcribe_offline(self, waveforms: list[np.ndarray]) -> list[str]:
        texts = []
        for waveform in waveforms:
            pieces = [waveform] if self.max_offline_seconds is None else split_at_quiet(waveform, self.max_offline_seconds)
            parts = []
            for piece in pieces:
                stream = self._offline.create_stream()
                stream.accept_waveform(SAMPLE_RATE, piece)
                self._offline.decode_stream(stream)
                parts.append(stream.result.text.strip())
            texts.append(" ".join(part for part in parts if part))
        return texts

    def _transcribe_streaming(self, waveforms: list[np.ndarray], chunk_s: float) -> list[str]:
        if chunk_s not in self._online:
            self._online[chunk_s] = self._recognizer(self.streaming_files[chunk_s], online=True)
        recognizer = self._online[chunk_s]
        streams = [recognizer.create_stream() for _ in waveforms]
        # Đưa audio vào từng chunk một và giải mã mọi chunk đã đủ trước khi đưa chunk kế tiếp: bộ
        # giải mã không bao giờ có trong tay audio xa hơn chunk đang chờ.
        step = round(chunk_s * SAMPLE_RATE)
        for start in range(0, max(len(waveform) for waveform in waveforms), step):
            for stream, waveform in zip(streams, waveforms):
                if start < len(waveform):
                    stream.accept_waveform(SAMPLE_RATE, waveform[start:start + step])
            self._decode_ready(recognizer, streams)
        tail = np.zeros(round((chunk_s + TAIL_PADDING_S) * SAMPLE_RATE), dtype=np.float32)
        for stream in streams:
            stream.accept_waveform(SAMPLE_RATE, tail)
            stream.input_finished()
        self._decode_ready(recognizer, streams)
        return [recognizer.get_result(stream).strip() for stream in streams]

    @staticmethod
    def _decode_ready(recognizer, streams) -> None:
        for stream in streams:
            while recognizer.is_ready(stream):
                recognizer.decode_stream(stream)
