"""Sổ chi tiêu cho các API trả phí, có trần cứng theo từng nhà cung cấp.

Mọi adapter API phải đi qua sổ này theo đúng ba bước:

    reservation = ledger.reserve("gemini", estimated_usd, purpose="benchmark", note="fleurs/123")
    ... gọi API ...
    ledger.settle(reservation, actual_usd)      # hoặc ledger.release(reservation) nếu không bị tính tiền

Khoản dự chi được ghi vào sổ trước khi gửi yêu cầu, nên một tiến trình chết giữa chừng để lại
khoản dự chi (vẫn bị tính vào tổng) chứ không để lại khoản chi không ai ghi. Sổ là một file
JSON được khóa khi đọc và ghi, nên nhiều tiến trình dùng chung được.

Mỗi nhà cung cấp giữ lại 10% trần làm dự phòng: `reserve` từ chối khi tổng đã chi cộng khoản
dự chi mới vượt 90% trần.
"""

from __future__ import annotations

import fcntl
import json
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from .hyps_io import results_dir

# Trần cứng của cả dự án, tính bằng USD. Cohere chạy bằng trọng số mở tại chỗ nên không có dòng nào
# ở đây. MAI-Transcribe-2 gọi qua Azure: suite test khoảng 54,9 giờ, tức 19,8 USD nếu tính giá thường
# 0,36 USD mỗi giờ (ngày 2026-12-01).
CAPS_USD = {"gemini": 100.0, "elevenlabs": 30.0, "azure-mai": 25.0}
# Trần riêng theo mục đích, nằm trong trần của nhà cung cấp.
PURPOSE_CAPS_USD = {("gemini", "benchmark"): 40.0}
RESERVE_FRACTION = 0.10
MAX_RETRIES = 3


class BudgetExceeded(RuntimeError):
    """Khoản dự chi kế tiếp sẽ làm vượt phần còn lại của trần."""


def default_ledger_path() -> Path:
    """Sổ nằm trong thư mục kết quả; `VI_ASR_BENCH_LEDGER` đổi được sang file khác.

    Mỗi lần ghi phải đọc và ghi lại cả file dưới khóa, nên khi sổ đã lớn mà nhiều tiến trình cùng
    gọi API thì nên cho lượt chạy dùng một sổ riêng trên đĩa cục bộ, mở đầu bằng một dòng ghi số
    đã chi của nhà cung cấp đó, rồi gộp lại vào sổ chính khi xong.
    """
    override = os.environ.get("VI_ASR_BENCH_LEDGER")
    return Path(override).expanduser() if override else results_dir() / "api-ledger.json"


class Ledger:
    def __init__(self, path: Path | None = None, caps: dict[str, float] | None = None,
                 purpose_caps: dict[tuple[str, str], float] | None = None):
        self.path = Path(path) if path else default_ledger_path()
        self.caps = dict(CAPS_USD if caps is None else caps)
        self.purpose_caps = dict(PURPOSE_CAPS_USD if purpose_caps is None else purpose_caps)

    @contextmanager
    def _locked(self):
        """Giữ khóa độc quyền trong lúc đọc, sửa và ghi sổ."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path.with_suffix(".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            entries = json.loads(self.path.read_text(encoding="utf-8"))["entries"] if self.path.exists() else []
            yield entries
            partial = self.path.with_suffix(".json.partial")
            partial.write_text(json.dumps({"entries": entries}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(partial, self.path)

    @staticmethod
    def _total(entries: list[dict], provider: str, purpose: str | None = None) -> float:
        """Tổng đã chi của một nhà cung cấp: chi phí thật của khoản đã chốt, dự chi của khoản còn mở."""
        return sum(entry["usd"] for entry in entries
                   if entry["provider"] == provider and (purpose is None or entry["purpose"] == purpose))

    def spent(self, provider: str, purpose: str | None = None) -> float:
        with self._locked() as entries:
            return self._total(entries, provider, purpose)

    def remaining(self, provider: str) -> float:
        """Phần còn dùng được của một nhà cung cấp, sau khi trừ 10% dự phòng."""
        return self.caps[provider] * (1 - RESERVE_FRACTION) - self.spent(provider)

    def reserve(self, provider: str, usd: float, purpose: str, note: str = "") -> str:
        """Ghi một khoản dự chi và trả về mã của nó; ném BudgetExceeded khi không còn đủ trần."""
        if provider not in self.caps:
            raise KeyError(f"nhà cung cấp chưa có trần chi: {provider}")
        if usd < 0:
            raise ValueError("khoản dự chi không được âm")
        with self._locked() as entries:
            limit = self.caps[provider] * (1 - RESERVE_FRACTION)
            total = self._total(entries, provider)
            if total + usd > limit + 1e-9:
                raise BudgetExceeded(f"{provider}: đã chi {total:.4f} USD, dự chi thêm {usd:.4f} sẽ vượt "
                                     f"{limit:.2f} USD (trần {self.caps[provider]:.0f} trừ dự phòng)")
            purpose_limit = self.purpose_caps.get((provider, purpose))
            purpose_total = self._total(entries, provider, purpose)
            if purpose_limit is not None and purpose_total + usd > purpose_limit + 1e-9:
                raise BudgetExceeded(f"{provider}/{purpose}: đã chi {purpose_total:.4f} USD, dự chi thêm {usd:.4f} "
                                     f"sẽ vượt trần riêng {purpose_limit:.2f} USD")
            reservation = uuid.uuid4().hex
            entries.append({"id": reservation, "provider": provider, "purpose": purpose, "usd": usd,
                            "status": "reserved", "note": note,
                            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            return reservation

    def _close(self, reservation: str, status: str, usd: float) -> None:
        with self._locked() as entries:
            for entry in entries:
                if entry["id"] == reservation:
                    if entry["status"] != "reserved":
                        raise ValueError(f"khoản {reservation} đã được chốt trước đó")
                    entry.update(status=status, usd=usd, reserved_usd=entry["usd"])
                    return
            raise KeyError(f"không có khoản dự chi {reservation}")

    def settle(self, reservation: str, actual_usd: float) -> None:
        """Thay khoản dự chi bằng chi phí thật, tính từ thông tin sử dụng mà API trả về."""
        if actual_usd < 0:
            raise ValueError("chi phí thật không được âm")
        self._close(reservation, "settled", actual_usd)

    def release(self, reservation: str) -> None:
        """Bỏ một khoản dự chi khi chắc chắn yêu cầu không bị tính tiền (ví dụ chưa gửi được)."""
        self._close(reservation, "released", 0.0)
