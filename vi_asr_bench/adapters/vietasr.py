"""VietASR Zipformer 68M (Zhuo và cộng sự, Interspeech 2025), checkpoint `viet_iter3_pseudo_label`.

Đây là checkpoint duy nhất tác giả phát hành (github.com/zzasdf/VietASR, mục "Checkpoint usage"):
Zipformer RNN-T train trên 70.000 giờ nhãn giả do VietASR vòng 3 sinh ra. Adapter chạy ba file
ONNX `*-epoch-12-avg-8.onnx` (fp32) tác giả đặt trong cùng repo, bằng sherpa-onnx.

Không có streaming: bài báo có báo kết quả streaming (mục 4.4, bảng 5), nhưng đó là một model
khác, encoder Zipformer nhân quả, chưa được phát hành. Checkpoint này không nhân quả (mô-đun tích
chập là `depthwise_conv` thường, không có `causal_conv`/`chunkwise_conv`) và file ONNX ghi
"non-streaming zipformer2".
"""

from __future__ import annotations

from .sherpa_transducer import SherpaTransducer, TransducerFiles

_EXP = "exp/{}-epoch-12-avg-8.onnx"


class VietAsrZipformer(SherpaTransducer):
    model_id = "vietasr-zipformer-68m"
    offline_files = TransducerFiles(
        repo="zzasdf/viet_iter3_pseudo_label",
        revision="e827965a37aab92a4455566fac49c0e80a23afef",
        encoder=_EXP.format("encoder"), decoder=_EXP.format("decoder"), joiner=_EXP.format("joiner"),
        tokens="data/Vietnam_bpe_2000_new/tokens.txt",
    )
    # Số phần tử của các tensor trọng số trong ba file ONNX trên. State dict của cùng checkpoint
    # có 66.573.511 tham số cho phần chạy suy luận, 68.625.511 nếu tính cả hai lớp chiếu chỉ dùng
    # lúc train (simple_am_proj, simple_lm_proj); con số 68M của bài báo là con số sau.
    param_count = 66_567_734
    supports_streaming = False
    # README của tác giả giải mã bằng `--method modified_beam_search`, beam mặc định 4 (bài báo
    # cũng ghi beam 4).
    decoding_method = "modified_beam_search"
    max_active_paths = 4
