"""Sổ chi tiêu API: từ chối khi vượt trần, và không mất khoản nào khi nhiều tiến trình cùng ghi."""

import json
from multiprocessing import Pool

import pytest

from vi_asr_bench.api_budget import CAPS_USD, PURPOSE_CAPS_USD, BudgetExceeded, Ledger


def test_project_caps_are_the_agreed_ones():
    assert CAPS_USD == {"gemini": 100.0, "elevenlabs": 30.0, "azure-mai": 25.0}
    assert PURPOSE_CAPS_USD == {("gemini", "benchmark"): 40.0}


def test_reserve_settle_and_release(tmp_path):
    ledger = Ledger(tmp_path / "ledger.json", caps={"x": 10.0}, purpose_caps={})
    first = ledger.reserve("x", 2.0, "benchmark", note="tập a")
    assert ledger.spent("x") == 2.0
    ledger.settle(first, 1.25)
    assert ledger.spent("x") == 1.25
    second = ledger.reserve("x", 3.0, "benchmark")
    ledger.release(second)
    assert ledger.spent("x") == 1.25
    assert ledger.remaining("x") == pytest.approx(9.0 - 1.25)
    with pytest.raises(ValueError, match="đã được chốt"):
        ledger.settle(first, 5.0)
    with pytest.raises(KeyError):
        ledger.settle("khong-co", 1.0)


def test_refuses_when_next_reservation_would_pass_the_cap_minus_reserve(tmp_path):
    ledger = Ledger(tmp_path / "ledger.json", caps={"x": 10.0}, purpose_caps={})
    ledger.reserve("x", 8.5, "benchmark")
    with pytest.raises(BudgetExceeded, match="dự phòng"):
        ledger.reserve("x", 0.6, "benchmark")       # 9.1 > 9.0 (trần 10 trừ 10%)
    ledger.reserve("x", 0.5, "benchmark")           # đúng 9.0 thì còn được
    with pytest.raises(BudgetExceeded):
        ledger.reserve("x", 0.01, "benchmark")
    assert ledger.spent("x") == 9.0


def test_open_reservation_of_a_crashed_process_still_counts(tmp_path):
    path = tmp_path / "ledger.json"
    Ledger(path, caps={"x": 10.0}, purpose_caps={}).reserve("x", 9.0, "benchmark")
    with pytest.raises(BudgetExceeded):
        Ledger(path, caps={"x": 10.0}, purpose_caps={}).reserve("x", 0.5, "benchmark")


def test_purpose_cap_inside_provider_cap(tmp_path):
    ledger = Ledger(tmp_path / "ledger.json", caps={"gemini": 100.0}, purpose_caps={("gemini", "benchmark"): 40.0})
    ledger.reserve("gemini", 39.0, "benchmark")
    with pytest.raises(BudgetExceeded, match="trần riêng"):
        ledger.reserve("gemini", 2.0, "benchmark")
    ledger.reserve("gemini", 30.0, "label-audit")
    assert ledger.spent("gemini") == 69.0 and ledger.spent("gemini", "benchmark") == 39.0


def test_unknown_provider_and_negative_amounts(tmp_path):
    ledger = Ledger(tmp_path / "ledger.json", caps={"x": 10.0}, purpose_caps={})
    with pytest.raises(KeyError, match="chưa có trần chi"):
        ledger.reserve("y", 1.0, "benchmark")
    with pytest.raises(ValueError):
        ledger.reserve("x", -1.0, "benchmark")
    reservation = ledger.reserve("x", 1.0, "benchmark")
    with pytest.raises(ValueError):
        ledger.settle(reservation, -0.5)


def _reserve_many(job):
    path, count = job
    ledger = Ledger(path, caps={"x": 1000.0}, purpose_caps={})
    accepted = 0
    for _ in range(count):
        try:
            ledger.reserve("x", 1.0, "benchmark")
            accepted += 1
        except BudgetExceeded:
            pass
    return accepted


def test_concurrent_processes_lose_no_reservation(tmp_path):
    path = tmp_path / "ledger.json"
    with Pool(4) as pool:
        accepted = sum(pool.map(_reserve_many, [(path, 50)] * 4))
    entries = json.loads(path.read_text(encoding="utf-8"))["entries"]
    assert accepted == 200 and len(entries) == 200
    assert len({entry["id"] for entry in entries}) == 200
    assert Ledger(path, caps={"x": 1000.0}, purpose_caps={}).spent("x") == 200.0


def _reserve_until_refused(path):
    ledger = Ledger(path, caps={"x": 100.0}, purpose_caps={})
    accepted = 0
    for _ in range(60):
        try:
            ledger.reserve("x", 1.0, "benchmark")
            accepted += 1
        except BudgetExceeded:
            pass
    return accepted


def test_concurrent_processes_never_pass_the_cap(tmp_path):
    path = tmp_path / "ledger.json"
    with Pool(4) as pool:
        accepted = sum(pool.map(_reserve_until_refused, [path] * 4))
    assert accepted == 90          # trần 100 trừ 10% dự phòng, dù có 240 lần thử từ 4 tiến trình
    assert Ledger(path, caps={"x": 100.0}, purpose_caps={}).spent("x") == 90.0


def test_ledger_path_can_be_redirected(tmp_path, monkeypatch):
    from vi_asr_bench.api_budget import default_ledger_path

    monkeypatch.setenv("VI_ASR_BENCH_RESULTS", str(tmp_path / "results"))
    monkeypatch.delenv("VI_ASR_BENCH_LEDGER", raising=False)
    assert default_ledger_path() == tmp_path / "results" / "api-ledger.json"
    monkeypatch.setenv("VI_ASR_BENCH_LEDGER", str(tmp_path / "local.json"))
    assert default_ledger_path() == tmp_path / "local.json"
