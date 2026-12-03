"""viet-asr (dangvansam), Zipformer2 transducer 86M, chạy bằng sherpa-onnx.

Nguồn cách gọi (đọc ngày 2026-12-02): model card huggingface.co/dangvansam/viet-asr (cùng nội dung
với bản sao coflar-ai/viet-asr). Repo chỉ phát hành ba file ONNX int8 kèm bảng token; card ghi SDK
của tác giả tải đúng các file đó và chạy được thẳng bằng sherpa-onnx. Bảng benchmark trên card giải
mã bằng `modified_beam_search` với 4 đường tìm kiếm, nên adapter dùng đúng cấu hình đó.

Không có streaming theo chunk: chế độ "stream" của SDK cắt câu bằng VAD rồi chép lời từng đoạn, và
card ghi kết quả cuối của stream giống hệt khi chạy cả file. Model xuất chữ viết (hoa thường, dấu
câu, chữ số); việc đưa về dạng chấm thuộc bộ chuẩn hóa chung của harness.
"""

from __future__ import annotations

from .sherpa_transducer import SherpaTransducer, TransducerFiles


class VietAsr86M(SherpaTransducer):
    model_id = "viet-asr-86m"
    offline_files = TransducerFiles(
        repo="dangvansam/viet-asr", revision="fe418359e096585707032c023cb4c0b0ff67f43e",
        encoder="int8/encoder.int8.onnx", decoder="int8/decoder.int8.onnx", joiner="int8/joiner.int8.onnx",
        tokens="int8/tokens.txt",
    )
    supports_streaming = False
    # Số phần tử của các tensor trọng số (initializer và hằng số) trong ba file ONNX int8 trên.
    # Model card ghi 86M. Metadata của encoder ghi "non-streaming zipformer2".
    param_count = 74_069_416
    decoding_method = "modified_beam_search"
    max_active_paths = 4
    # Encoder ONNX lỗi Reshape ở self-attention với audio từ khoảng 45 giây trở lên (đo 2026-12-02:
    # 40 giây chạy được, 45 giây lỗi). Cả suite chỉ có một câu dài hơn 40 giây (VietMed, 49 giây),
    # nên giới hạn này không đổi kết quả của câu nào khác.
    max_offline_seconds = 40.0
