"""Gipformer 1.5 (G-Group AI Lab), Zipformer RNN-T 68M, chạy bằng sherpa-onnx như `infer_onnx.py`.

Cách chạy theo đường "ONNX Inference (Recommended)" của github.com/ggroup-ai-lab/gipformer: ba
file ONNX fp32 (mặc định của `--quantize`), giải mã `modified_beam_search` (mặc định của
`--decoding-method`), số đường tìm kiếm để mặc định của sherpa-onnx là 4.

Không có streaming: tác giả chỉ dùng `OfflineRecognizer`, không phát hành checkpoint streaming;
file ONNX ghi "non-streaming zipformer2" và checkpoint `model.pt` không có mô-đun tích chập nhân quả.
"""

from __future__ import annotations

from .sherpa_transducer import SherpaTransducer, TransducerFiles


class Gipformer15(SherpaTransducer):
    model_id = "gipformer-1.5"
    offline_files = TransducerFiles(
        repo="g-group-ai-lab/gipformer1.5-68M-rnnt",
        revision="dd9227dcd8705c13f33bdbe59728d546ab94480f",
        encoder="encoder.onnx", decoder="decoder.onnx", joiner="joiner.onnx", tokens="tokens.txt",
    )
    # Số phần tử của các tensor trọng số trong ba file ONNX trên. State dict `model.pt` có
    # 66.573.511 tham số cho phần chạy suy luận, 69.651.511 nếu tính cả các đầu chỉ dùng lúc train.
    param_count = 66_567_734
    supports_streaming = False
    decoding_method = "modified_beam_search"
    max_active_paths = 4
