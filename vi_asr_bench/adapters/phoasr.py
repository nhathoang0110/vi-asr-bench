"""PhoASR-whisper-small (Qualcomm AI Research), chạy bằng pipeline của transformers như model card.

Card gọi `pipeline("automatic-speech-recognition", ..., chunk_length_s=30,
generate_kwargs={"language": "vi"})` và không đặt kiểu số, tức float32. Adapter dùng đúng các tham số
đó qua `WhisperPipeline` (xem `whisper.py`). Card còn bật `return_timestamps="word"`; mốc thời gian theo
từ được tính sau khi sinh xong từ attention chéo và không đổi chuỗi token sinh ra, nên adapter chỉ
lấy văn bản và không xin mốc thời gian.

Model sinh văn bản có dấu câu và chữ hoa; việc chuẩn hóa thuộc về phần chấm.
"""

from __future__ import annotations

from .whisper import WhisperPipeline


class PhoAsrWhisperSmall(WhisperPipeline):
    model_id = "phoasr-whisper-small"
    hf_repo = "Qualcomm-AI-Research/PhoASR-whisper-small"
    revision = "da2d9ae0ac0a6a6faba20add61c2e980ccd85037"
    language = "vi"
