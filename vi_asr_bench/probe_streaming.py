"""Phép kiểm streaming chung cho mọi model.

"Stream được" do harness kiểm, không do model tự khai. Với mỗi câu thử và cỡ chunk `c`:

1. Chọn thời điểm T là bội số của `c` gần giữa câu.
2. Chép lời bốn biến thể bằng chế độ streaming của adapter:
   - câu gốc;
   - câu gốc đến T, sau T là phần còn lại bị đảo ngược theo thời gian;
   - câu gốc đến T, sau T là nhiễu trắng to;
   - riêng phần đầu của câu, dài T − c.
3. Model chỉ nhìn trước tối đa một chunk thì mọi âm tiết nó phát ra cho audio trước T − c phải
   giống hệt nhau giữa câu gốc và hai biến thể đổi đuôi. Số âm tiết đó được ước lượng bằng
   độ dài bản chép lời của phần đầu, trừ đi `BOUNDARY_TOLERANCE` âm tiết cho từ nằm vắt qua
   ranh giới và độ trễ phát của bộ giải mã.

Đây là điều kiện cần: nó bắt được model nhìn trước xa hơn một chunk hoặc chuẩn hóa theo cả
câu. Nó không chứng minh chi phí tính toán mỗi chunk là hằng số.

    python -m vi_asr_bench.probe_streaming --model <id> --chunk 0.48
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .adapters.base import SAMPLE_RATE, Adapter, read_audio
from .hyps_io import results_dir
from .suite import load_suite
from .text_normalize import normalize_tokens

PROBE_SUITE = "vi-asr-dev"
PROBE_SET = "fleurs-dev"
PROBE_UTTERANCES = 20
MIN_SECONDS = 8.0
MAX_CHUNK_SECONDS = 1.0
BOUNDARY_TOLERANCE = 2
# Trung bình mỗi câu phải có ít nhất chừng này âm tiết bị ràng buộc, nếu không phép kiểm vô nghĩa.
MIN_MEAN_REQUIRED = 3.0
NOISE_AMPLITUDE = 0.5
NOISE_SEED = 20261123


@dataclass
class ProbeResult:
    model_id: str
    chunk_s: float
    passed: bool
    reason: str
    utterances: int = 0
    required_syllables: int = 0
    failures: list[dict] = field(default_factory=list)


def build_variants(waveform: np.ndarray, chunk_s: float, rng: np.random.Generator) -> list[np.ndarray]:
    """Bốn biến thể của một câu: gốc, đuôi đảo ngược, đuôi nhiễu, phần đầu dài T − c."""
    chunk = round(chunk_s * SAMPLE_RATE)
    cut = chunk * max(2, round(len(waveform) / 2 / chunk))
    if cut >= len(waveform):
        raise ValueError("câu quá ngắn so với cỡ chunk")
    head, tail = waveform[:cut], waveform[cut:]
    noise = (rng.standard_normal(len(tail)) * NOISE_AMPLITUDE).clip(-1.0, 1.0).astype(np.float32)
    return [waveform, np.concatenate([head, tail[::-1]]), np.concatenate([head, noise]), waveform[:cut - chunk]]


def _common_prefix(a: list[str], b: list[str]) -> int:
    count = 0
    for left, right in zip(a, b):
        if left != right:
            break
        count += 1
    return count


def probe(adapter: Adapter, waveforms: list[np.ndarray], chunk_s: float) -> ProbeResult:
    result = ProbeResult(adapter.model_id, chunk_s, passed=False, reason="")
    if not adapter.supports_streaming:
        result.reason = "adapter không có chế độ streaming"
        return result
    if not 0 < chunk_s <= MAX_CHUNK_SECONDS:
        result.reason = f"cỡ chunk phải dương và không quá {MAX_CHUNK_SECONDS} giây"
        return result

    rng = np.random.default_rng(NOISE_SEED)
    for index, waveform in enumerate(waveforms):
        texts = adapter.transcribe_waveforms(build_variants(waveform, chunk_s, rng), SAMPLE_RATE, chunk_s)
        original, reversed_tail, noise_tail, head = (normalize_tokens(text) for text in texts)
        required = max(0, len(head) - BOUNDARY_TOLERANCE)
        result.utterances += 1
        result.required_syllables += required
        for name, variant in (("đuôi đảo ngược", reversed_tail), ("đuôi nhiễu", noise_tail)):
            stable = _common_prefix(original, variant)
            if stable < required:
                result.failures.append({"utterance": index, "variant": name, "stable": stable, "required": required})

    if result.failures:
        result.reason = "văn bản trước T − c đổi khi audio sau T đổi"
    elif result.utterances == 0 or result.required_syllables < MIN_MEAN_REQUIRED * result.utterances:
        result.reason = "quá ít âm tiết bị ràng buộc, phép kiểm không có ý nghĩa"
    else:
        result.passed = True
        result.reason = "văn bản trước T − c không đổi trên mọi câu thử"
    return result


def probe_waveforms(root: Path | None = None) -> list[np.ndarray]:
    """20 câu thử cố định: các câu dài từ 8 giây của tập dev FLEURS, lấy theo thứ tự id."""
    suite = load_suite(PROBE_SUITE)
    chosen = [utt for utt in sorted(suite.load_manifest(PROBE_SET, root), key=lambda u: u.id)
              if utt.seconds >= MIN_SECONDS][:PROBE_UTTERANCES]
    if len(chosen) < PROBE_UTTERANCES:
        raise ValueError(f"{PROBE_SET} không đủ {PROBE_UTTERANCES} câu dài từ {MIN_SECONDS} giây")
    return [read_audio(utt.audio) for utt in chosen]


def main(argv: list[str] | None = None) -> int:
    from .adapters import load_adapter

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--chunk", type=float, required=True, help="cỡ chunk tính bằng giây")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--results", type=Path, default=None)
    args = parser.parse_args(argv)

    adapter = load_adapter(args.model)
    waveforms = probe_waveforms(args.root) if adapter.supports_streaming else []
    result = probe(adapter, waveforms, args.chunk)
    out = (args.results or results_dir()) / "streaming-probe" / f"{adapter.model_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {**asdict(result), "param_count": adapter.param_count}
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
