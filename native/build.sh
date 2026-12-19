#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-$SCRIPT_DIR/build}"
mkdir -p "$OUT_DIR"

# Prepare MUSA 4.3.5 MTRTC include/bin paths cleanly inside container
mkdir -p /usr/local/musa/bin /usr/local/musa/include /usr/local/musa/mtgpu/bitcode
ln -sf /opt/dpa-fast/musa/bin/lld /usr/local/musa/bin/lld
ln -sf /opt/dpa-fast/musa/bin/lld /usr/local/musa/bin/ld.lld
ln -sf /opt/dpa-fast/musa/bin/llc /usr/local/musa/bin/llc
ln -sf /opt/dpa-fast/musa/mtgpu/bitcode/libdevice.bc /usr/local/musa/mtgpu/bitcode/libdevice.bc
cp -f "$SCRIPT_DIR/musa_rtc_header.h" /usr/local/musa/include/__clang_musa_runtime_wrapper.h
printf '#pragma once\n' > /usr/local/musa/include/assert.h

# 1. Build offline MUBIN compiler using container's MUSA 4.3.5 libmtrtc.so
/opt/ub/bin/g++ -O2 -I/opt/ub-musa/include "$SCRIPT_DIR/compile_mubin.cpp" \
  -L/usr/local/musa/lib -Wl,-rpath,/usr/local/musa/lib -lmtrtc \
  -o "$OUT_DIR/compile_mubin"

# 2. Compile pure MUSA C++ kernels -> MP31 .mubin
"$OUT_DIR/compile_mubin" "$SCRIPT_DIR/dpa4c_train_kernels.mu" "$OUT_DIR/dpa4c_train_kernels.mubin" --use_fast_math ${EXTRA_DEFS:-}

# 3. Build C++ training engine shared library (.so) linked to MUSA 4.3.5 Driver API
/opt/ub/bin/g++ -O3 -std=c++17 -fPIC -shared ${EXTRA_DEFS:-} -I/opt/dpa-fast/musa/include "$SCRIPT_DIR/dpa4c_train_engine.cpp" \
  -L/usr/lib/x86_64-linux-gnu -lmusa \
  -o "$OUT_DIR/libdpa4c_train.so"

ls -la "$OUT_DIR/dpa4c_train_kernels.mubin" "$OUT_DIR/libdpa4c_train.so"

rm -f /usr/local/musa/include/assert.h
