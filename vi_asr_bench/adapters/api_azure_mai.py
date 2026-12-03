"""MAI-Transcribe-2 của Microsoft, gọi qua API fast transcription của Azure Speech (chế độ enhanced).

Địa chỉ là URL fast transcription của tài nguyên Azure Speech, đọc từ biến `MAI_ENDPOINT_URL`, ví dụ
`https://<vùng>.api.cognitive.microsoft.com/speechtotext/transcriptions:transcribe?api-version=2025-10-15`.
Khóa đọc từ `MAI_API_KEY` và gửi trong header `Ocp-Apim-Subscription-Key` như tài liệu Azure; khi gọi
qua một proxy nhận token kiểu Bearer thì đặt `MAI_AUTH=bearer`.

API không trả chi phí của từng lệnh gọi. Mỗi lệnh được chốt theo giá thường 0,36 USD mỗi giờ
audio, cao hơn giá khuyến mãi 0,10 USD mỗi giờ, để sổ chi tiêu không ghi thiếu khi tài khoản
không được áp giá khuyến mãi.

Lỗi kết nối (mạng đứt, cổng không mở) nghĩa là yêu cầu chưa tới Azure, nên được thử lại
mà không tính tiền.
"""

from __future__ import annotations

import json
import os
import time

import httpx

from .api_common import ApiAdapter, ApiNotCharged, require_key

DEFINITION = json.dumps({"enhancedMode": {"enabled": True, "model": "MAI-Transcribe-2"}})


RATE_LIMIT_RETRIES = 8


def retry_after_seconds(response: httpx.Response, attempt: int) -> float:
    """Thời gian chờ sau một lần 429: theo header Retry-After nếu có, không thì lùi dần, tối đa 60 giây."""
    try:
        return min(60.0, max(1.0, float(response.headers.get("Retry-After", ""))))
    except ValueError:
        return min(60.0, 5.0 * 2**attempt)


def combined_text(payload: dict) -> str:
    """Nối các đoạn `combinedPhrases` (mỗi kênh một đoạn; audio của suite chỉ có một kênh)."""
    return " ".join((phrase.get("text") or "").strip() for phrase in payload.get("combinedPhrases") or []).strip()


class MaiTranscribe2(ApiAdapter):
    model_id = "mai-transcribe-2"
    provider = "azure-mai"
    usd_per_audio_hour = 0.36

    def __init__(self, ledger=None) -> None:
        super().__init__(ledger)
        self.endpoint = require_key("MAI_ENDPOINT_URL")
        # Mỗi lệnh mất vài giây, nên cho tăng số lệnh song song khi hạn mức của tài nguyên chịu được.
        self.concurrency = int(os.environ.get("MAI_CONCURRENCY", self.concurrency))
        key = require_key("MAI_API_KEY")
        auth = os.environ.get("MAI_AUTH", "subscription-key")
        if auth not in ("subscription-key", "bearer"):
            raise ValueError("MAI_AUTH phải là subscription-key hoặc bearer")
        headers = {"Authorization": f"Bearer {key}"} if auth == "bearer" else {"Ocp-Apim-Subscription-Key": key}
        self._client = httpx.Client(timeout=300, headers=headers)

    def send(self, audio: bytes, seconds: float) -> tuple[str, float | None]:
        # Azure trả 429 khi vượt hạn mức tốc độ; chờ theo Retry-After (hoặc lùi dần) ngay tại đây,
        # vì ba lần thử của lớp chung quá ít cho một hạn mức tính theo phút.
        for attempt in range(RATE_LIMIT_RETRIES):
            try:
                response = self._client.post(
                    self.endpoint,
                    files={"audio": ("audio.flac", audio, "audio/flac"),
                           "definition": (None, DEFINITION, "application/json")},
                )
            except (httpx.ConnectError, httpx.ConnectTimeout) as err:
                raise ApiNotCharged(f"không kết nối được cổng: {err}") from err
            if response.status_code != 429:
                break
            time.sleep(retry_after_seconds(response, attempt))
        if response.status_code == 429 or response.status_code >= 500:
            raise ApiNotCharged(f"HTTP {response.status_code}")
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
        return combined_text(response.json()), None
