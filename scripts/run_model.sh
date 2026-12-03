#!/usr/bin/env bash
# Chạy một model bằng đúng môi trường của adapter đó.
#   scripts/run_model.sh <model-id> --suite vi-asr [--mode ...] [--sets ...]
#   scripts/run_model.sh --probe <model-id> --chunk 0.48
set -euo pipefail

bench="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
module="vi_asr_bench.run_model"
if [ "${1:-}" = "--probe" ]; then
    module="vi_asr_bench.probe_streaming"
    shift
fi
if [ $# -lt 1 ]; then
    echo "Cách dùng: scripts/run_model.sh [--probe] <model-id> [tham số...]" >&2
    exit 64
fi
model="$1"; shift

# Sổ đăng ký không cần thư viện ngoài, nên Python của hệ thống tra được tên môi trường.
environment="$(cd "$bench" && python3 -m vi_asr_bench.adapters "$model")"
python="${VI_ASR_BENCH_ENVS:-$bench/adapter-envs}/$environment/bin/python"
if [ ! -x "$python" ]; then
    echo "Chưa có môi trường $environment; chạy scripts/setup_adapter_env.sh $environment" >&2
    exit 69
fi
cd "$bench"
exec "$python" -m "$module" --model "$model" "$@"
