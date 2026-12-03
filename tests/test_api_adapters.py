"""Lớp chung của adapter API: mọi lệnh gọi đi qua sổ chi tiêu, đúng cho từng kiểu lỗi."""

import numpy as np
import pytest

from vi_asr_bench.adapters import api_common
from vi_asr_bench.adapters.api_common import ApiAdapter, ApiNotCharged, ApiRefused
from vi_asr_bench.api_budget import BudgetExceeded, Ledger

SECOND = np.zeros(16000, dtype=np.float32)


class FakeApi(ApiAdapter):
    model_id = "fake-api"
    provider = "x"
    usd_per_audio_hour = 3600.0      # 1 USD mỗi giây, cho dễ tính
    concurrency = 1

    def __init__(self, ledger, script):
        super().__init__(ledger)
        self.script = list(script)
        self.calls = 0

    def send(self, audio, seconds):
        self.calls += 1
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(api_common.time, "sleep", lambda _seconds: None)


def ledger(tmp_path, cap=100.0):
    return Ledger(tmp_path / "ledger.json", caps={"x": cap}, purpose_caps={})


def test_actual_cost_replaces_the_estimate(tmp_path):
    book = ledger(tmp_path)
    api = FakeApi(book, [(" xin chào ", 0.25), ("tạm biệt", None)])
    assert api.transcribe_waveforms([SECOND, SECOND]) == ["xin chào", "tạm biệt"]
    assert book.spent("x") == pytest.approx(0.25 + 1.0)     # lần hai không có chi phí thật: tính theo giá niêm yết


def test_refusal_gives_empty_text_and_is_charged(tmp_path):
    book = ledger(tmp_path)
    api = FakeApi(book, [ApiRefused("bị chặn")])
    assert api.transcribe_waveforms([SECOND]) == [""]
    assert api.calls == 1 and book.spent("x") == pytest.approx(1.0)


def test_rate_limit_is_retried_without_charge(tmp_path):
    book = ledger(tmp_path)
    api = FakeApi(book, [ApiNotCharged("429"), ApiNotCharged("503"), ("được rồi", 0.5)])
    assert api.transcribe_waveforms([SECOND]) == ["được rồi"]
    assert api.calls == 3 and book.spent("x") == pytest.approx(0.5)


def test_unknown_errors_are_charged_and_stop_after_three_tries(tmp_path):
    book = ledger(tmp_path)
    api = FakeApi(book, [ConnectionError("đứt mạng")] * 5)
    with pytest.raises(RuntimeError, match="sau 3 lần thử"):
        api.transcribe_waveforms([SECOND])
    assert api.calls == 3 and book.spent("x") == pytest.approx(3.0)


def test_no_request_is_sent_once_the_budget_is_used_up(tmp_path):
    book = ledger(tmp_path, cap=2.0)                        # dùng được 1,8 USD
    api = FakeApi(book, [("một", None), ("hai", None)])
    with pytest.raises(BudgetExceeded):
        api.transcribe_waveforms([SECOND, SECOND])
    assert api.calls == 1


def test_streaming_is_not_offered(tmp_path):
    with pytest.raises(ValueError, match="không có chế độ streaming"):
        FakeApi(ledger(tmp_path), []).transcribe_waveforms([SECOND], streaming_chunk_s=0.48)


def test_keys_are_loaded_from_file_without_overriding_environment(tmp_path, monkeypatch):
    keys = tmp_path / "keys"
    keys.write_text("# ghi chú\nFIRST_KEY=abc\nexport SECOND_KEY='def'\n\nTHIRD_KEY=from-file\n", encoding="utf-8")
    monkeypatch.setenv("VI_ASR_BENCH_KEYS", str(keys))
    monkeypatch.setenv("THIRD_KEY", "from-env")
    for name in ("FIRST_KEY", "SECOND_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert api_common.require_key("FIRST_KEY") == "abc"
    assert api_common.require_key("SECOND_KEY") == "def"
    assert api_common.require_key("THIRD_KEY") == "from-env"
    with pytest.raises(RuntimeError, match="thiếu biến môi trường MISSING_KEY"):
        api_common.require_key("MISSING_KEY")


def mai_adapter(tmp_path, monkeypatch, handler):
    import httpx

    from vi_asr_bench.adapters import api_azure_mai

    monkeypatch.setenv("MAI_ENDPOINT_URL", "https://example.invalid/speechtotext/transcriptions:transcribe")
    monkeypatch.setenv("MAI_API_KEY", "test-key")
    adapter = api_azure_mai.MaiTranscribe2(ledger(tmp_path))
    adapter.provider = "x"
    adapter._client = httpx.Client(transport=httpx.MockTransport(handler),
                                   headers=adapter._client.headers)
    return adapter


def test_mai_sends_enhanced_mode_and_reads_combined_phrases(tmp_path, monkeypatch):
    import httpx

    seen = {}

    def handler(request):
        seen["auth"] = request.headers["Ocp-Apim-Subscription-Key"]
        seen["body"] = request.read()
        return httpx.Response(200, json={"combinedPhrases": [{"text": " Xin chào. "}], "phrases": []})

    api = mai_adapter(tmp_path, monkeypatch, handler)
    assert api.transcribe_waveforms([SECOND]) == ["Xin chào."]
    assert seen["auth"] == "test-key"
    assert b'name="audio"' in seen["body"] and b'"model": "MAI-Transcribe-2"' in seen["body"]


def test_mai_connection_failure_is_retried_without_charge(tmp_path, monkeypatch):
    import httpx

    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectError("đường hầm đứt")
        return httpx.Response(200, json={"combinedPhrases": [{"text": "được"}]})

    api = mai_adapter(tmp_path, monkeypatch, handler)
    assert api.transcribe_waveforms([SECOND]) == ["được"]
    assert api.ledger.spent("x") == pytest.approx(0.36 / 3600)


def test_mai_sends_a_bearer_token_when_asked(tmp_path, monkeypatch):
    import httpx

    seen = {}

    def handler(request):
        seen["auth"] = request.headers["Authorization"]
        return httpx.Response(200, json={"combinedPhrases": [{"text": "ok"}]})

    monkeypatch.setenv("MAI_AUTH", "bearer")
    api = mai_adapter(tmp_path, monkeypatch, handler)
    assert api.transcribe_waveforms([SECOND]) == ["ok"]
    assert seen["auth"] == "Bearer test-key"


def test_mai_waits_out_rate_limits_before_giving_up(tmp_path, monkeypatch):
    import httpx

    from vi_asr_bench.adapters import api_azure_mai

    waits = []
    monkeypatch.setattr(api_azure_mai.time, "sleep", waits.append)
    replies = [httpx.Response(429, headers={"Retry-After": "7"}), httpx.Response(429),
               httpx.Response(200, json={"combinedPhrases": [{"text": "xong"}]})]
    api = mai_adapter(tmp_path, monkeypatch, lambda request: replies.pop(0))
    assert api.transcribe_waveforms([SECOND]) == ["xong"]
    assert waits == [7.0, 10.0]
    assert api.ledger.spent("x") == pytest.approx(0.36 / 3600)
