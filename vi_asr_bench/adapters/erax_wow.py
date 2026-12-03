"""EraX-WoW-Turbo V1.1 (EraX), bản Whisper-large-v3-turbo tinh chỉnh, chạy bằng pipeline của transformers.

Adapter dùng trọng số transformers gốc của repo `erax-ai/EraX-WoW-Turbo-V1.1`, không dùng bản
CTranslate2 (`-CT2`). Card không có đoạn mã gọi model, chỉ ghi model gốc là
`openai/whisper-large-v3-turbo`; adapter vì vậy gọi giống hệt adapter của model gốc (xem
`whisper.py`): float16 trên GPU (cũng là kiểu số trọng số được lưu trong repo), câu dài cắt thành đoạn
30 giây, khai tiếng Việt và tác vụ chép lời. Model được tinh chỉnh trên 11 ngôn ngữ, nên khai ngôn ngữ
để model không phải đoán trên câu ngắn, như với các model Whisper của OpenAI.
"""

from __future__ import annotations

from .whisper import WhisperPipeline


class EraXWowTurboV11(WhisperPipeline):
    model_id = "erax-wow-turbo-v1.1"
    hf_repo = "erax-ai/EraX-WoW-Turbo-V1.1"
    revision = "1b3a8daa1758490b19b20a63b09cdf8572a88a2c"
    gpu_dtype = "float16"
    language = "vietnamese"
    # Lô nhỏ để chạy chung card với job khác. Whisper đệm mọi đoạn về đủ 30 giây, nên cỡ lô chỉ đổi
    # tốc độ và bộ nhớ, không đổi cách giải mã.
    batch_size = 4
