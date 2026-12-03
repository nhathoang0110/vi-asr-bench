"""PhoWhisper (VinAI), chạy bằng pipeline của transformers như hướng dẫn của tác giả.

Cả năm cỡ dùng chung cách gọi (xem `whisper.py`): float32, cắt câu dài thành đoạn 30 giây, không
truyền ngôn ngữ. Card của các cỡ giống hệt nhau và chỉ trỏ về github.com/VinAIResearch/PhoWhisper,
nơi ví dụ là `pipeline("automatic-speech-recognition", model="vinai/PhoWhisper-small")`.
"""

from __future__ import annotations

from .whisper import WhisperPipeline


class PhoWhisperLarge(WhisperPipeline):
    model_id = "phowhisper-large"
    hf_repo = "vinai/PhoWhisper-large"
    revision = "b9136a44b5f2ca664bd0b8f74baecf1715f6eeeb"


class PhoWhisperMedium(WhisperPipeline):
    model_id = "phowhisper-medium"
    hf_repo = "vinai/PhoWhisper-medium"
    revision = "55a7e3eb6c906de891f8f06a107754427dd3be79"


class PhoWhisperSmall(WhisperPipeline):
    model_id = "phowhisper-small"
    hf_repo = "vinai/PhoWhisper-small"
    revision = "a86b604c346caf7148c37512eafe783a16420adb"


class PhoWhisperBase(WhisperPipeline):
    model_id = "phowhisper-base"
    hf_repo = "vinai/PhoWhisper-base"
    revision = "7ebdb9e88f5cc5271fb88f4d642c82ff9388650e"


class PhoWhisperTiny(WhisperPipeline):
    model_id = "phowhisper-tiny"
    hf_repo = "vinai/PhoWhisper-tiny"
    revision = "cc51d32be916efebde04ff549854fa1741cb5c02"
