#!/usr/bin/env python3
"""Tải các tập của một suite từ nguồn gốc, theo đúng revision đã ghim.

Mỗi tập được đưa về cùng một dạng: audio FLAC mono 16 kHz và `manifest.jsonl`
(id, đường dẫn audio, thời lượng, tham chiếu thô, cụm bootstrap nếu có). Harness không phân
phối lại audio hay tham chiếu; ai muốn chạy lại thì tự tải bằng script này.

    python scripts/download_test_sets.py --suite vi-asr
    python scripts/download_test_sets.py --suite vi-asr --only fleurs vivos

Tập có gate cần `huggingface-cli login` bằng tài khoản đã được cấp quyền. Tập chưa có quyền
bị bỏ qua và báo ở cuối; chạy lại sau khi có quyền. Số câu lệch con số đã ghim là lỗi.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import gzip
import io
import itertools
import json
import os
import shutil
import sys
import tarfile
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import GatedRepoError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vi_asr_bench.suite import SetSpec, data_root, load_suite  # noqa: E402

SAMPLE_RATE = 16000
# (id, audio đã nén ở dạng gốc, tham chiếu thô, cụm bootstrap)
Sample = tuple[str, bytes, str, str | None]


def _fetch(spec: SetSpec, filename: str, scratch: Path) -> Path:
    return Path(hf_hub_download(spec.repo, filename, repo_type="dataset", revision=spec.revision,
                                local_dir=scratch))


def _iter_parquet(spec: SetSpec, scratch: Path) -> Iterator[Sample]:
    import pyarrow.parquet as pq

    source = spec.source
    names = sorted(
        name for name in HfApi().list_repo_files(spec.repo, repo_type="dataset", revision=spec.revision)
        if fnmatch.fnmatch(name, source["files"])
    )
    if not names:
        raise FileNotFoundError(f"{spec.repo}: không file nào khớp {source['files']}")
    columns = ["audio", source["text_column"]]
    columns += [source[key] for key in ("id_column", "cluster_column") if source.get(key)]
    row_index = 0
    for name in names:
        table_file = pq.ParquetFile(_fetch(spec, name, scratch))
        for batch in table_file.iter_batches(batch_size=32, columns=columns):
            for row in batch.to_pylist():
                sample_id = str(row[source["id_column"]]) if source.get("id_column") else f"{spec.name}-{row_index:06d}"
                cluster = row[source["cluster_column"]] if source.get("cluster_column") else None
                audio = row["audio"]["bytes"]
                if not audio:
                    raise ValueError(f"{spec.name}: dòng {row_index} của {name} không có audio nhúng")
                yield sample_id, audio, row[source["text_column"]], None if cluster is None else str(cluster)
                row_index += 1


def _tar_members(path: Path) -> Iterator[tuple[str, bytes]]:
    mode = "r|gz" if path.name.endswith(".gz") else "r|"
    with tarfile.open(path, mode) as tar:
        for member in tar:
            if member.isfile():
                yield member.name, tar.extractfile(member).read()


def _iter_fleurs(spec: SetSpec, scratch: Path) -> Iterator[Sample]:
    # Cột: mã câu, tên file, câu gốc, câu đã chuẩn hóa, ký tự, số mẫu, giới tính.
    with open(_fetch(spec, spec.source["transcript"], scratch), encoding="utf-8", newline="") as handle:
        rows = {row[1]: row for row in csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)}
    for name, data in _tar_members(_fetch(spec, spec.source["audio_archive"], scratch)):
        row = rows.get(os.path.basename(name))
        if row is not None:
            yield Path(row[1]).stem, data, row[2], row[0]


def _iter_common_voice(spec: SetSpec, scratch: Path) -> Iterator[Sample]:
    with open(_fetch(spec, spec.source["transcript"], scratch), encoding="utf-8", newline="") as handle:
        rows = {row["path"]: row for row in csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)}
    for name, data in _tar_members(_fetch(spec, spec.source["audio_archive"], scratch)):
        row = rows.get(os.path.basename(name))
        if row is not None:
            yield Path(row["path"]).stem, data, row["sentence"], row["client_id"]


def _iter_gigaspeech2(spec: SetSpec, scratch: Path) -> Iterator[Sample]:
    with open(_fetch(spec, spec.source["transcript"], scratch), encoding="utf-8") as handle:
        texts = dict(line.rstrip("\n").split("\t", 1) for line in handle if line.strip())
    for name, data in _tar_members(_fetch(spec, spec.source["audio_archive"], scratch)):
        sample_id = Path(name).stem
        if sample_id in texts:
            yield sample_id, data, texts[sample_id], sample_id.rsplit("-", 1)[0]


def _iter_vivos(spec: SetSpec, scratch: Path) -> Iterator[Sample]:
    with gzip.open(_fetch(spec, spec.source["transcript"], scratch), "rt", encoding="utf-8") as handle:
        texts = dict(line.rstrip("\n").split(" ", 1) for line in handle if line.strip())
    for name, data in _tar_members(_fetch(spec, spec.source["audio_archive"], scratch)):
        sample_id = Path(name).stem
        if name.endswith(".wav") and sample_id in texts:
            yield sample_id, data, texts[sample_id], sample_id.split("_", 1)[0]


READERS = {
    "parquet": _iter_parquet,
    "fleurs": _iter_fleurs,
    "common_voice": _iter_common_voice,
    "gigaspeech2": _iter_gigaspeech2,
    "vivos": _iter_vivos,
}


def _safe_name(sample_id: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in sample_id)


def _convert(job: tuple[str, bytes, str]) -> tuple[str, float]:
    """Giải mã, trộn về mono, đổi về 16 kHz bằng soxr chất lượng HQ, ghi FLAC 16 bit."""
    sample_id, data, target = job
    waveform, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    mono = waveform.mean(axis=1)
    if rate != SAMPLE_RATE:
        mono = soxr.resample(mono, rate, SAMPLE_RATE, quality="HQ")
    sf.write(target, np.clip(mono, -1.0, 1.0), SAMPLE_RATE, format="FLAC", subtype="PCM_16")
    return sample_id, len(mono) / SAMPLE_RATE


def download_set(spec: SetSpec, directory: Path, procs: int) -> int:
    scratch = directory / "raw"
    audio_dir = directory / "audio"
    # Manifest là dấu hiệu "tập đã tải xong": bỏ nó trước khi đụng tới audio, để lần tải lại bị
    # ngắt giữa chừng không để lại manifest cũ trỏ tới audio đã xóa.
    (directory / "manifest.jsonl").unlink(missing_ok=True)
    if audio_dir.exists():
        shutil.rmtree(audio_dir)
    audio_dir.mkdir(parents=True)
    rows: dict[str, dict] = {}

    def jobs() -> Iterator[tuple[str, bytes, str]]:
        for sample_id, data, text, cluster in READERS[spec.source["format"]](spec, scratch):
            if sample_id in rows:
                raise ValueError(f"{spec.name}: id trùng {sample_id}")
            if text is None:
                raise ValueError(f"{spec.name}: câu {sample_id} không có tham chiếu")
            relative = f"audio/{_safe_name(sample_id)}.flac"
            rows[sample_id] = {"id": sample_id, "audio": relative, "ref_raw": text, "cluster": cluster}
            yield sample_id, data, str(directory / relative)

    # Nộp từng lô nhỏ: pool.map đọc hết đầu vào ngay, mà mỗi phần tử mang cả file audio gốc.
    pending = jobs()
    with ProcessPoolExecutor(procs) as pool:
        while batch := list(itertools.islice(pending, 256)):
            for sample_id, seconds in pool.map(_convert, batch, chunksize=4):
                rows[sample_id]["seconds"] = round(seconds, 3)

    if len(rows) != spec.expected_utterances:
        raise ValueError(f"{spec.name}: tải được {len(rows)} câu, suite ghim {spec.expected_utterances}")
    if len({row["audio"] for row in rows.values()}) != len(rows):
        raise ValueError(f"{spec.name}: hai id cho cùng một tên file audio")
    partial = directory / "manifest.jsonl.partial"
    with open(partial, "w", encoding="utf-8") as handle:
        for row in rows.values():
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(partial, directory / "manifest.jsonl")
    shutil.rmtree(scratch, ignore_errors=True)   # bản thô do chính script này tải về
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--only", nargs="+", default=None, help="chỉ tải các tập này")
    parser.add_argument("--root", type=Path, default=None, help="mặc định: VI_ASR_BENCH_DATA hoặc ./data")
    parser.add_argument("--procs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--force", action="store_true", help="tải lại cả tập đã có manifest")
    args = parser.parse_args()

    suite = load_suite(args.suite)
    root = args.root or data_root()
    names = args.only or list(suite.sets)
    unknown = [name for name in names if name not in suite.sets]
    if unknown:
        parser.error(f"suite {suite.name} không có tập: {unknown}")

    failed = []
    for name in names:
        spec = suite.sets[name]
        directory = suite.set_dir(name, root)
        if (directory / "manifest.jsonl").exists() and not args.force:
            print(f"{name}: đã có, bỏ qua", flush=True)
            continue
        directory.mkdir(parents=True, exist_ok=True)
        try:
            count = download_set(spec, directory, args.procs)
            print(f"{name}: {count} câu", flush=True)
        except GatedRepoError:
            failed.append(name)
            print(f"{name}: CHƯA CÓ QUYỀN vào {spec.repo}; xin quyền trên trang dataset rồi chạy lại", flush=True)
        except Exception as err:  # một tập hỏng không được chặn các tập còn lại
            failed.append(name)
            print(f"{name}: LỖI {type(err).__name__}: {err}", flush=True)
    if failed:
        print("Chưa xong:", ", ".join(failed), file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
