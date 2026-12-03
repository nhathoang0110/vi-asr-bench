"""Gemini 3.5 Transcribe (Google), gọi qua Gemini API bằng khóa trả phí.

Giá niêm yết ngày 2026-11-23: 2 USD cho một triệu token audio đầu vào (25 token mỗi giây) và
12 USD cho một triệu token văn bản đầu ra, tức khoảng 0,30 USD mỗi giờ audio. Chi phí thật của
mỗi lệnh gọi được tính từ số token mà API trả về.
"""

from __future__ import annotations

import base64

import httpx

from .api_common import ApiAdapter, ApiNotCharged, ApiRefused, require_key

INPUT_USD_PER_TOKEN = 2.00 / 1_000_000
OUTPUT_USD_PER_TOKEN = 12.00 / 1_000_000


class GeminiTranscribe(ApiAdapter):
    model_id = "gemini-3.5-transcribe"
    provider = "gemini"
    # Cao hơn mức 0,30 USD ước tính của Google một chút, để dự chi không thấp hơn chi phí thật.
    usd_per_audio_hour = 0.36
    endpoint = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-transcribe:generateContent"

    def __init__(self, ledger=None) -> None:
        super().__init__(ledger)
        self._client = httpx.Client(timeout=180, headers={"x-goog-api-key": require_key("GEMINI_API_KEY")})

    def send(self, audio: bytes, seconds: float) -> tuple[str, float | None]:
        body = {"contents": [{"parts": [{"inline_data": {"mime_type": "audio/flac",
                                                          "data": base64.b64encode(audio).decode("ascii")}}]}]}
        response = self._client.post(self.endpoint, json=body)
        if response.status_code == 429 or response.status_code >= 500:
            raise ApiNotCharged(f"HTTP {response.status_code}")
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
        payload = response.json()
        usage = payload.get("usageMetadata", {})
        cost = (usage.get("promptTokenCount", 0) * INPUT_USD_PER_TOKEN
                + (usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)) * OUTPUT_USD_PER_TOKEN)
        candidates = payload.get("candidates") or []
        if not candidates:
            # Yêu cầu bị chặn bởi bộ lọc nội dung: đã tính tiền đầu vào, không có văn bản.
            raise ApiRefused(str(payload.get("promptFeedback", ""))[:200])
        parts = candidates[0].get("content", {}).get("parts") or []
        return " ".join(part.get("text", "") for part in parts).strip(), cost
