"""ZipFormer-150M-CR-CTC-RNNT-6000h tiếng Việt (hynt), chạy bằng sherpa-onnx.

Model card (huggingface.co/hynt/ZipFormer-150M-CR-CTC-RNNT-6000h, đọc ngày 2026-12-02) chỉ trỏ tới
tài liệu sherpa/sherpa-onnx và demo `huggingface.co/spaces/hynt/k2-automatic-speech-recognition-demo`.
Trong demo (model.py, mục "hynt/sherpa-onnx-zipformer-150m-vi-2026-09-09"), model chạy bằng
`OfflineRecognizer` với ba file `*-epoch-11-avg-2.onnx` (fp32, trùng mã băm với file trong repo
model), bảng token `config.json`, `blank_penalty=0.25`; app.py để mặc định `modified_beam_search`
với 15 đường tìm kiếm. Đây cũng là cấu hình của hai adapter Zipformer-30M cùng tác giả.

Không có streaming: tác giả chỉ dùng `OfflineRecognizer` cho checkpoint này và không phát hành bản
streaming của nó.
"""

from __future__ import annotations

from .sherpa_transducer import TransducerFiles
from .zipformer_30m import _HyntDecoding


class Zipformer150M(_HyntDecoding):
    model_id = "zipformer-150m-cr-ctc-rnnt-6000h"
    offline_files = TransducerFiles(
        repo="hynt/ZipFormer-150M-CR-CTC-RNNT-6000h",
        revision="8c3d474d3d74cb247f4b8c7b0f8b48598ac8c1c6",
        encoder="encoder-epoch-11-avg-2.onnx", decoder="decoder-epoch-11-avg-2.onnx",
        joiner="joiner-epoch-11-avg-2.onnx", tokens="config.json",
    )
    supports_streaming = False
    # Số phần tử của các tensor trọng số trong ba file ONNX trên. Model card ghi "~153M".
    param_count = 149_326_710
