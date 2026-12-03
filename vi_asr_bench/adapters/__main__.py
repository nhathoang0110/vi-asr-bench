"""In tên môi trường Python của một model: `python -m vi_asr_bench.adapters <model-id>`."""

import sys

from . import entry_for

if len(sys.argv) != 2:
    sys.exit("Cách dùng: python -m vi_asr_bench.adapters <model-id>")
try:
    print(entry_for(sys.argv[1]).environment)
except KeyError as err:
    sys.exit(err.args[0])
