"""File kết quả: bản chép lời từng câu và số lỗi từng câu.

Đây là ranh giới ổn định của harness. Phần sinh bản chép lời (cần GPU hoặc API) chỉ ghi các
file này; phần chấm chỉ đọc chúng.

    results/hyps/<model>/<chế độ>/<tập>.jsonl           bản chép lời, công bố được
    results/private-hyps/<model>/<chế độ>/<tập>.jsonl   bản chép lời của tập cấm phân phối lại, không commit
    results/errors/<model>/<chế độ>/<tập>.jsonl         số lỗi từng câu của các tập đó, công bố được

Chế độ là `offline` hoặc `streaming-<số giây của một chunk>`, ví dụ `streaming-0.48`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

from .scoring import SetScores, UtteranceScore, score_set
from .suite import BENCH_ROOT, Suite

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_MODE = re.compile(r"offline|streaming-(\d+(?:\.\d+)?)")


def results_dir() -> Path:
    return Path(os.environ.get("VI_ASR_BENCH_RESULTS") or BENCH_ROOT / "results").expanduser()


def streaming_mode(chunk_seconds: float) -> str:
    """Tên chuẩn của chế độ streaming với cỡ chunk cho trước, ví dụ 0.48 -> "streaming-0.48"."""
    return f"streaming-{chunk_seconds:g}"


def streaming_chunk_seconds(mode: str) -> float | None:
    """Cỡ chunk của một chế độ; None với `offline`.

    Mỗi cỡ chunk chỉ có một tên: "streaming-1.0" bị từ chối vì tên chuẩn là "streaming-1".
    """
    match = _MODE.fullmatch(mode)
    if match is None:
        raise ValueError(f"chế độ phải là 'offline' hoặc 'streaming-<giây>', gặp {mode!r}")
    if match.group(1) is None:
        return None
    chunk = float(match.group(1))
    if chunk <= 0 or streaming_mode(chunk) != mode:
        raise ValueError(f"tên chế độ không chuẩn: {mode!r}; cỡ chunk phải dương và viết gọn như {streaming_mode(chunk or 0.48)!r}")
    return chunk


def _path(kind: str, model: str, mode: str, set_name: str, results: Path | None) -> Path:
    for value in (model, set_name):
        if _NAME.fullmatch(value) is None:
            raise ValueError(f"tên không hợp lệ: {value!r}")
    streaming_chunk_seconds(mode)
    return (results or results_dir()) / kind / model / mode / f"{set_name}.jsonl"


def hyps_path(suite: Suite, model: str, mode: str, set_name: str, results: Path | None = None) -> Path:
    kind = "hyps" if suite.sets[set_name].publish_hyps else "private-hyps"
    return _path(kind, model, mode, set_name, results)


def errors_path(model: str, mode: str, set_name: str, results: Path | None = None) -> Path:
    return _path("errors", model, mode, set_name, results)


def read_hyps(path: Path) -> dict[str, str]:
    """id -> bản chép lời thô. Một id xuất hiện hai lần là lỗi."""
    hyps: dict[str, str] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["id"] in hyps:
                raise ValueError(f"{path}: id trùng {row['id']}")
            hyps[row["id"]] = row["hyp_raw"]
    return hyps


def append_hyps(path: Path, rows: list[dict]) -> None:
    """Ghi nối thêm các dòng {"id", "hyp_raw", "seconds"}; lượt chạy bị ngắt thì chạy tiếp được."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps({"id": row["id"], "hyp_raw": row["hyp_raw"], "seconds": row["seconds"]},
                                    ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _cluster_tag(cluster: str | None) -> str | None:
    # File số lỗi được công bố: chỉ giữ một mã băm ngắn của cụm, đủ để bootstrap theo cụm.
    return None if cluster is None else hashlib.sha256(cluster.encode("utf-8")).hexdigest()[:10]


def write_errors(path: Path, scores: list[UtteranceScore]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".jsonl.partial")
    with open(partial, "w", encoding="utf-8") as handle:
        for score in scores:
            handle.write(json.dumps({
                "id": score.id, "ref_len": score.ref_len, "sub": score.substitutions,
                "del": score.deletions, "ins": score.insertions, "digit_free": score.digit_free,
                "cluster": _cluster_tag(score.cluster),
            }) + "\n")
    os.replace(partial, path)


def read_errors(path: Path) -> list[UtteranceScore]:
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return [UtteranceScore(row["id"], row["ref_len"], row["sub"], row["del"], row["ins"],
                           row["digit_free"], row["cluster"]) for row in rows]


def load_set_scores(suite: Suite, model: str, mode: str, set_name: str,
                    results: Path | None = None, root: Path | None = None) -> list[UtteranceScore] | None:
    """Điểm từng câu của một model trên một tập; None khi chưa có kết quả.

    Có bản chép lời thì chấm lại từ văn bản. Với tập không công bố bản chép lời, kết quả
    chấm được ghi ra file số lỗi; người không có bản chép lời sẽ đọc file đó.
    """
    spec = suite.sets[set_name]
    hyps_file = hyps_path(suite, model, mode, set_name, results)
    errors_file = errors_path(model, mode, set_name, results)
    label = f"{model} / {mode} / {set_name}"
    if hyps_file.exists():
        try:
            scores = score_set(suite.load_manifest(set_name, root), read_hyps(hyps_file))
        except FileNotFoundError:
            # Có bản chép lời nhưng chưa tải dữ liệu của tập: chỉ chấm được từ file số lỗi (nếu có).
            scores = None
        except ValueError as err:
            # Thiếu câu thì tập chưa được chấm; không coi câu thiếu là câu rỗng.
            print(f"CHƯA CHẤM {label}: {err}", file=sys.stderr)
            return None
        if scores is not None:
            if not spec.publish_hyps:
                write_errors(errors_file, scores)
                # Đọc lại để cụm mang cùng mã băm như phía chỉ có file số lỗi.
                return read_errors(errors_file)
            return scores
    if not spec.publish_hyps and errors_file.exists():
        scores = read_errors(errors_file)
        if len(scores) != spec.expected_utterances or len({score.id for score in scores}) != len(scores):
            print(f"CHƯA CHẤM {label}: file số lỗi có {len(scores)} câu, tập có {spec.expected_utterances}",
                  file=sys.stderr)
            return None
        return scores
    if hyps_file.exists():
        print(f"CHƯA CHẤM {label}: có bản chép lời nhưng chưa tải dữ liệu của tập", file=sys.stderr)
    return None


def load_scores(suite: Suite, model: str, mode: str, results: Path | None = None,
                root: Path | None = None, sets: list[str] | None = None) -> SetScores:
    """Điểm của một model trên các tập đã có kết quả; tập chưa có thì vắng mặt."""
    scores: SetScores = {}
    for set_name in sets or list(suite.sets):
        loaded = load_set_scores(suite, model, mode, set_name, results, root)
        if loaded is not None:
            scores[set_name] = loaded
    return scores
