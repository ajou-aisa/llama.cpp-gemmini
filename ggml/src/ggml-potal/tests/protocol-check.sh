#!/usr/bin/env bash
set -euo pipefail
source_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
precision="${1:-INT8}"
case "$precision" in
  INT8|INT4) ;;
  *) echo "usage: $0 [INT8|INT4]" >&2; exit 2 ;;
esac
build="$HOME/.cache/socmulator-phase4-20261127/potal-${precision,,}-unified-protocol"
taskset -c 8 nice -n 19 cmake -S "$source_root" -B "$build" \
  -DNPU_PROTOCOL=ON -DGGML_NPU=POTAL -DNPU_API_ONLY=ON -DNPU_PRECISION="$precision" \
  -DNPU_TRANSPORT=REFERENCE -DNPU_D=32 -DNPU_SPAD_BANKS=4 -DNPU_SPAD_BANK_ROWS=2048 \
  -DNPU_ACC_BANKS=2 -DNPU_ACC_ROWS=512 -DNPU_DMA_MAX_BYTES=64 \
  -DNPU_INDEX_ENTRIES=64 -DNPU_SCALE_ENTRIES=256 \
  -DCMAKE_C_FLAGS=-Werror -DCMAKE_CXX_FLAGS=-Werror
taskset -c 8 nice -n 19 cmake --build "$build" --target \
  potal-protocol-test potal-api-test potal-scale-window-test potal-attention-api-test --parallel 1
taskset -c 8 nice -n 19 ctest --test-dir "$build" \
  -R '^potal-(protocol|api|scale-window|attention-api)-test$' --output-on-failure
