"""Định nghĩa suite: các tập, nhóm, đơn vị tính trung bình, và nơi để dữ liệu đã tải."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

BENCH_ROOT = Path(__file__).resolve().parents[1]
SUITES_DIR = BENCH_ROOT / "suites"
METRICS = ("full", "digit_free")
# Hai trường được phép điền sau khi luật đã ghim; mã băm ghim bỏ qua hai dòng này.
POST_FREEZE_FIELDS = ("primary_metric", "primary_metric_chosen_on")


@dataclass(frozen=True)
class SetSpec:
    name: str
    group: str
    unit: str
    repo: str
    revision: str
    split: str
    license: str
    gated: bool
    no_redistribution: bool
    publish_hyps: bool
    expected_utterances: int
    source: dict


@dataclass(frozen=True)
class Utterance:
    id: str
    audio: Path
    seconds: float
    ref_raw: str
    cluster: str | None


@dataclass(frozen=True)
class Suite:
    name: str
    version: int
    data_subdir: str
    primary_metric: str | None
    primary_metric_chosen_on: str | None
    sets: dict[str, SetSpec]

    def groups(self) -> list[str]:
        return sorted({spec.group for spec in self.sets.values()})

    def units(self, group: str) -> dict[str, list[str]]:
        """Đơn vị tính trung bình của một nhóm -> các tập thuộc đơn vị đó."""
        units: dict[str, list[str]] = {}
        for spec in self.sets.values():
            if spec.group == group:
                units.setdefault(spec.unit, []).append(spec.name)
        return units

    def set_dir(self, set_name: str, root: Path | None = None) -> Path:
        return (root or data_root()) / self.data_subdir / set_name

    def load_manifest(self, set_name: str, root: Path | None = None) -> list[Utterance]:
        directory = self.set_dir(set_name, root)
        manifest = directory / "manifest.jsonl"
        if not manifest.exists():
            raise FileNotFoundError(
                f"Chưa có {manifest}. Chạy scripts/download_test_sets.py --suite {self.name} --only {set_name}."
            )
        utterances = []
        with open(manifest, encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                utterances.append(Utterance(row["id"], directory / row["audio"], row["seconds"],
                                            row["ref_raw"], row.get("cluster")))
        return utterances


def data_root() -> Path:
    """Thư mục dữ liệu đã tải: biến môi trường VI_ASR_BENCH_DATA, mặc định ./data."""
    return Path(os.environ.get("VI_ASR_BENCH_DATA") or "data").expanduser()


def suite_path(name_or_path: str) -> Path:
    path = Path(name_or_path)
    return path if path.suffix in (".yaml", ".yml") else SUITES_DIR / f"{name_or_path}.yaml"


def load_suite(name_or_path: str) -> Suite:
    raw = yaml.safe_load(suite_path(name_or_path).read_text(encoding="utf-8"))
    metric = raw.get("primary_metric")
    if metric is not None and metric not in METRICS:
        raise ValueError(f"primary_metric phải là một trong {METRICS}, gặp {metric!r}")
    sets = {name: SetSpec(name=name, **fields) for name, fields in raw["sets"].items()}
    chosen_on = raw.get("primary_metric_chosen_on")
    return Suite(
        name=raw["suite"], version=raw["version"], data_subdir=raw["data_subdir"],
        primary_metric=metric, primary_metric_chosen_on=str(chosen_on) if chosen_on else None, sets=sets,
    )


def frozen_suite_text(path: Path) -> str:
    """Nội dung file suite sau khi bỏ các trường được phép điền sau khi ghim."""
    lines = path.read_text(encoding="utf-8").splitlines()
    kept = [line for line in lines if not line.startswith(tuple(f"{field}:" for field in POST_FREEZE_FIELDS))]
    return "\n".join(kept) + "\n"
