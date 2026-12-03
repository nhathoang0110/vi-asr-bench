"""Chạy một model trên các tập của một suite và ghi bản chép lời.

    python -m vi_asr_bench.run_model --model phowhisper-large --suite vi-asr
    python -m vi_asr_bench.run_model --model <id> --suite vi-asr --mode streaming-0.48 --sets fleurs vivos

Chạy lại được: câu nào đã có trong file kết quả thì bỏ qua.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .adapters import load_adapter
from .adapters.base import Adapter, read_audio
from .hyps_io import append_hyps, hyps_path, read_hyps, streaming_chunk_seconds
from .suite import Suite, Utterance, data_root, load_suite


def make_batches(utterances: list[Utterance], batch_seconds: float) -> list[list[Utterance]]:
    """Gom câu theo độ dài giảm dần sao cho (số câu × câu dài nhất) không vượt `batch_seconds`."""
    batches: list[list[Utterance]] = []
    current: list[Utterance] = []
    for utterance in sorted(utterances, key=lambda u: (-u.seconds, u.id)):
        longest = current[0].seconds if current else utterance.seconds
        if current and (len(current) + 1) * longest > batch_seconds:
            batches.append(current)
            current = []
        current.append(utterance)
    if current:
        batches.append(current)
    return batches


def run_set(adapter: Adapter, suite: Suite, set_name: str, mode: str, results: Path | None = None,
            root: Path | None = None, limit: int | None = None) -> int:
    """Chép lời những câu chưa có kết quả của một tập; trả về số câu vừa chép."""
    chunk = streaming_chunk_seconds(mode)
    path = hyps_path(suite, adapter.model_id, mode, set_name, results)
    done = read_hyps(path) if path.exists() else {}
    todo = [utt for utt in suite.load_manifest(set_name, root) if utt.id not in done]
    if limit is not None:
        todo = todo[:limit]
    for batch in make_batches(todo, adapter.batch_seconds):
        texts = adapter.transcribe_waveforms([read_audio(utt.audio) for utt in batch], streaming_chunk_s=chunk)
        if len(texts) != len(batch):
            raise RuntimeError(f"{adapter.model_id}: trả về {len(texts)} kết quả cho {len(batch)} câu")
        append_hyps(path, [{"id": utt.id, "hyp_raw": text, "seconds": utt.seconds}
                           for utt, text in zip(batch, texts)])
    return len(todo)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--mode", default="offline", help="offline hoặc streaming-<giây>")
    parser.add_argument("--sets", nargs="+", default=None)
    parser.add_argument("--limit", type=int, default=None, help="chỉ chạy N câu đầu của mỗi tập (để thử)")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--results", type=Path, default=None)
    args = parser.parse_args(argv)

    suite = load_suite(args.suite)
    streaming_chunk_seconds(args.mode)
    adapter = load_adapter(args.model)
    for set_name in args.sets or list(suite.sets):
        if not (suite.set_dir(set_name, args.root or data_root()) / "manifest.jsonl").exists():
            print(f"{set_name}: chưa tải, bỏ qua", flush=True)
            continue
        start = time.time()
        count = run_set(adapter, suite, set_name, args.mode, args.results, args.root, args.limit)
        print(f"{set_name}: chép {count} câu trong {time.time() - start:.0f} giây", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
