#!/usr/bin/env bash
set -euo pipefail
source_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
build="$HOME/.cache/socmulator-phase4-20261127/potal-int8-d16-protocol-final"
taskset -c 8 nice -n 19 cmake -S "$source_root" -B "$build" \
  -DNPU_PROTOCOL=ON -DGGML_NPU=POTAL -DNPU_API_ONLY=ON -DNPU_PRECISION=INT8 \
  -DNPU_TRANSPORT=REFERENCE -DNPU_D=16 -DNPU_SPAD_BANKS=4 -DNPU_SPAD_BANK_ROWS=4096 \
  -DNPU_ACC_BANKS=2 -DNPU_ACC_ROWS=1024 -DNPU_DMA_MAX_BYTES=64 \
  -DNPU_INDEX_ENTRIES=32 -DNPU_SCALE_ENTRIES=256 \
  -DCMAKE_C_FLAGS=-Werror -DCMAKE_CXX_FLAGS=-Werror
taskset -c 8 nice -n 19 cmake --build "$build" --target potal-protocol-test potal-api-test --parallel 1
taskset -c 8 nice -n 19 ctest --test-dir "$build" \
  -R '^potal-(protocol|api)-test$' --output-on-failure
