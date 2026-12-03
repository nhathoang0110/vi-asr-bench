"""VietNote-Zipformer-78M-Streaming (Kaisye), Zipformer2 nhân quả, transducer, chạy bằng sherpa-onnx.

Nguồn cách gọi (đọc ngày 2026-12-02):

- Model card huggingface.co/Kaisye/VietNote-Zipformer-78M-Streaming: streaming chunk 640 ms
  (32 khung), 128 khung ngữ cảnh trái; chạy bằng `sherpa_onnx.OnlineRecognizer.from_transducer`
  với `decoding_method="modified_beam_search"`, `max_active_paths=4`.
- github.com/kaisye/vietnote-asr (commit aacfa6c): `examples/transcribe_file.py` mặc định dùng
  `models/streaming/fp32` ("as on the web demo"), `scripts/evaluate.py` (cách tác giả chấm bảng
  benchmark) dùng cùng cấu hình giải mã cho cả `OnlineRecognizer` và `OfflineRecognizer`, bản fp32,
  đưa cả câu vào model offline.

Hai bản export `streaming/fp32` và `offline/fp32` là cùng một bộ trọng số: `decoder.onnx` và
`joiner.onnx` của hai thư mục trùng mã băm, và repo chỉ có một checkpoint PyTorch. Vì vậy đây là một
định danh: chế độ offline dùng bản export offline của tác giả (bảng BENCHMARK của tác giả gọi là
"VietNote-Zipformer-78M offline (fp32)"), chế độ streaming dùng bản export streaming ở đúng cỡ
chunk 0,64 giây mà nó được export.
"""

from __future__ import annotations

from .sherpa_transducer import SherpaTransducer, TransducerFiles

_REPO = "Kaisye/VietNote-Zipformer-78M-Streaming"
_REVISION = "8227a1ce93f0412360b6994cdcc8c323a4f5ff19"


def _files(folder: str) -> TransducerFiles:
    return TransducerFiles(
        repo=_REPO, revision=_REVISION,
        encoder=f"{folder}/encoder.onnx", decoder=f"{folder}/decoder.onnx", joiner=f"{folder}/joiner.onnx",
        tokens="tokens.txt",
    )


class VietNoteZipformer78M(SherpaTransducer):
    model_id = "vietnote-zipformer-78m-streaming"
    offline_files = _files("offline/fp32")
    streaming_files = {0.64: _files("streaming/fp32")}
    supports_streaming = True
    # Số phần tử của các tensor trọng số (initializer và hằng số) trong ba file ONNX streaming fp32.
    # Model card ghi 77,7M.
    param_count = 71_571_665
    decoding_method = "modified_beam_search"
    max_active_paths = 4
    # Encoder ONNX offline lỗi Reshape ở self-attention với câu dài 49 giây của VietMed (job 4000,
    # 2026-12-03), giống viet-asr. Câu dài hơn 40 giây được cắt tại chỗ lặng; cả suite chỉ có một câu
    # như vậy, nên giới hạn này không đổi kết quả của câu nào khác. Chế độ streaming không bị ảnh hưởng.
    max_offline_seconds = 40.0
