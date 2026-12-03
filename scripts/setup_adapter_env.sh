#!/usr/bin/env bash
# Dựng môi trường Python của một adapter từ file khóa có mã băm.
#   scripts/setup_adapter_env.sh <tên môi trường>      ví dụ: phowhisper, qwen3-asr
# Môi trường nằm ở $VI_ASR_BENCH_ENVS/<tên> (mặc định: adapter-envs/<tên>).
# Cần uv (https://docs.astral.sh/uv/). File khóa được sinh bằng:
#   uv pip compile envs/<tên>.in -o envs/<tên>.lock --generate-hashes --emit-index-url \
#       --python-version 3.12 --python-platform x86_64-manylinux_2_28 \
#       --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match
set -euo pipefail

if [ $# -ne 1 ]; then
    echo "Cách dùng: scripts/setup_adapter_env.sh <tên môi trường>" >&2
    exit 64
fi
name="$1"
bench="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
lock="$bench/envs/$name.lock"
if [ ! -f "$lock" ]; then
    echo "Không có file khóa $lock" >&2
    exit 66
fi
target="${VI_ASR_BENCH_ENVS:-$bench/adapter-envs}/$name"

[ -x "$target/bin/python" ] || uv venv --python 3.12 "$target"
uv pip sync --python "$target/bin/python" --require-hashes --index-strategy unsafe-best-match "$lock"
# Chính harness: chỉ cài mã, mọi phụ thuộc đã nằm trong file khóa.
uv pip install --python "$target/bin/python" --no-deps -e "$bench"
echo "Môi trường $name sẵn sàng ở $target"
