"""Parakeet-TDT-0.6B-v3 fine-tune tiếng Việt (nmcuong), chạy bằng NeMo như hướng dẫn trên model card.

Cùng cách nạp và cách gọi với adapter Parakeet-CTC của NVIDIA: tải file `.nemo` ở commit đã ghim rồi
`ASRModel.restore_from`, giải mã mặc định đóng gói trong checkpoint, không LM. Model card ghi 8.750 giờ tiếng Việt và
1.530 giờ tiếng Anh nhưng không liệt kê nguồn, nên chưa biết nó có trùng tập test nào không: chỉ dùng nội bộ để so
ứng viên chép lời, chưa đưa vào bảng chính.
"""

from __future__ import annotations

from .parakeet_ctc_vi import ParakeetCtcVi


class ParakeetTdtVi(ParakeetCtcVi):
    model_id = "parakeet-tdt-0.6b-v3-vi"
    hf_repo = "nmcuong/parakeet-tdt-0.6b-v3-vietnamese"
    revision = "e67157332f9d6a8b5c581efe90438115cc85937a"
    checkpoint_file = "parakeet-tdt-0.6b-v3-vietnamese-8192.nemo"
