"""Zipformer-30M-RNNT tiếng Việt (hynt), hai checkpoint nên hai định danh, chạy bằng sherpa-onnx.

Tác giả phát hành hai bộ trọng số train riêng trên cùng 6000 giờ dữ liệu:

- `zipformer-30m-rnnt-6000h`: `hynt/Zipformer-30M-RNNT-6000h`, encoder không nhân quả, chỉ có
  chế độ offline.
- `zipformer-30m-rnnt-streaming-6000h`: `hynt/Zipformer-30M-RNNT-Streaming-6000h`, export cho ba
  cỡ chunk 16, 32 và 64 khung (sau lấy mẫu xuống 2 lần), tức 0,32, 0,64 và 1,28 giây; demo của tác
  giả chạy nó bằng `OnlineRecognizer`. Tác giả chỉ phát hành bản fp16.

Benchmark xét mỗi model là một bộ trọng số, nên điểm offline của checkpoint không stream được không
dùng để xếp hạng cho checkpoint streaming và ngược lại.

Model card chỉ trỏ tới tài liệu sherpa/sherpa-onnx. Cấu hình giải mã cụ thể duy nhất do tác giả
viết là demo `huggingface.co/spaces/hynt/k2-automatic-speech-recognition-demo` (model.py, app.py):
`modified_beam_search` với 15 đường tìm kiếm và `blank_penalty=0.25`, cho cả hai checkpoint. Cả hai
adapter dùng đúng cấu hình đó.
"""

from __future__ import annotations

from .sherpa_transducer import SherpaTransducer, TransducerFiles

_STREAMING_REPO = "hynt/Zipformer-30M-RNNT-Streaming-6000h"
_STREAMING_REVISION = "c122fdc21cea4894fd775e9d3fe66ebbc787e26b"


def _streaming(frames: int) -> TransducerFiles:
    name = "{}-epoch-31-avg-11-chunk-" + str(frames) + "-left-128.fp16.onnx"
    return TransducerFiles(
        repo=_STREAMING_REPO, revision=_STREAMING_REVISION,
        encoder=name.format("encoder"), decoder=name.format("decoder"), joiner=name.format("joiner"),
        # Demo của tác giả dùng config.json làm bảng token (mỗi dòng "token id").
        tokens="config.json",
    )


class _HyntDecoding(SherpaTransducer):
    decoding_method = "modified_beam_search"
    max_active_paths = 15
    blank_penalty = 0.25


class Zipformer30M(_HyntDecoding):
    """Checkpoint offline `epoch-20-avg-10`, fp32. Không nhân quả nên không có chế độ streaming."""

    model_id = "zipformer-30m-rnnt-6000h"
    offline_files = TransducerFiles(
        repo="hynt/Zipformer-30M-RNNT-6000h",
        revision="ad6f873b5f5b6ed083821253a88d81afed2505c4",
        encoder="encoder-epoch-20-avg-10.onnx", decoder="decoder-epoch-20-avg-10.onnx",
        joiner="joiner-epoch-20-avg-10.onnx", tokens="config.json",
    )
    supports_streaming = False
    # Số phần tử của các tensor trọng số trong ba file ONNX. Model card ghi "~30M".
    param_count = 24_435_158


class Zipformer30MStreaming(_HyntDecoding):
    """Checkpoint streaming `epoch-31-avg-11`, một bản export cho mỗi cỡ chunk.

    Chế độ offline (`streaming_chunk_s=None`) vẫn dùng chính checkpoint streaming, giải mã streaming
    với cỡ chunk lớn nhất nó hỗ trợ (1,28 giây): checkpoint này không có đường giải mã cả câu, và
    chunk lớn nhất là cách tốt nhất để nó chép một câu khi được nhìn cả câu.

    Beam search chọn giả thuyết tốt nhất ở cuối câu, nên đôi khi đổi lại vài từ đã nhận ra trước đó
    khi audio phía sau khác đi; greedy thì không. Phép kiểm streaming của harness bắt được điều này,
    nên kết quả của nó có thể khác nhau giữa các cỡ chunk.
    """

    model_id = "zipformer-30m-rnnt-streaming-6000h"
    # Cỡ chunk tính bằng giây: 16, 32, 64 khung đầu ra của encoder_embed, mỗi khung 20 ms.
    streaming_files = {0.32: _streaming(16), 0.64: _streaming(32), 1.28: _streaming(64)}
    offline_chunk_s = 1.28
    supports_streaming = True
    # Số phần tử của các tensor trọng số (initializer và hằng số) trong ba file ONNX chunk 32;
    # ba bản export cùng kiến trúc.
    param_count = 24_873_382
