"""ElevenLabs Scribe v2, gọi qua API speech-to-text của ElevenLabs.

API không trả chi phí của từng lệnh gọi, và khóa dùng ở đây không đọc được thông tin gói, nên
mỗi lệnh được chốt theo mức giá dưới đây. Mức này lấy cao hơn giá niêm yết thấp nhất (khoảng
0,22 USD mỗi giờ) để sổ chi tiêu không ghi thiếu.

Adapter khai ngôn ngữ là tiếng Việt và tắt việc chèn nhãn sự kiện âm thanh ("(tiếng cười)")
vào văn bản, vì suite chỉ chấm lời nói.
"""

from __future__ import annotations

import httpx

from .api_common import ApiAdapter, ApiNotCharged, require_key


class ElevenLabsScribeV2(ApiAdapter):
    model_id = "elevenlabs-scribe-v2"
    provider = "elevenlabs"
    usd_per_audio_hour = 0.40
    endpoint = "https://api.elevenlabs.io/v1/speech-to-text"

    def __init__(self, ledger=None) -> None:
        super().__init__(ledger)
        self._client = httpx.Client(timeout=300, headers={"xi-api-key": require_key("ELEVENTLAB_API_KEY")})

    def send(self, audio: bytes, seconds: float) -> tuple[str, float | None]:
        response = self._client.post(
            self.endpoint,
            data={"model_id": "scribe_v2", "language_code": "vi", "tag_audio_events": "false", "diarize": "false",
                  "timestamps_granularity": "none"},
            files={"file": ("audio.flac", audio, "audio/flac")},
        )
        if response.status_code == 429 or response.status_code >= 500:
            raise ApiNotCharged(f"HTTP {response.status_code}")
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
        return response.json().get("text") or "", None
