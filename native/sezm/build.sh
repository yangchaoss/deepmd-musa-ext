#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NATIVE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_DIR="${1:-$SCRIPT_DIR/build}"
KIT_DIR="${DP_KIT_DIR:-$SCRIPT_DIR/../../../deepmd-kit}"
mkdir -p "$OUT_DIR"

# Prepare MUSA 4.3.5 MTRTC include/bin paths cleanly inside container
mkdir -p /usr/local/musa/bin /usr/local/musa/include /usr/local/musa/mtgpu/bitcode
ln -sf /opt/dpa-fast/musa/bin/lld /usr/local/musa/bin/lld
ln -sf /opt/dpa-fast/musa/bin/lld /usr/local/musa/bin/ld.lld
ln -sf /opt/dpa-fast/musa/bin/llc /usr/local/musa/bin/llc
ln -sf /opt/dpa-fast/musa/mtgpu/bitcode/libdevice.bc /usr/local/musa/mtgpu/bitcode/libdevice.bc
cp -f "$NATIVE_DIR/musa_rtc_header.h" /usr/local/musa/include/__clang_musa_runtime_wrapper.h
printf '#pragma once\n' > /usr/local/musa/include/assert.h

# Build offline MUBIN compiler if not present
COMPILE_MUBIN="${COMPILE_MUBIN:-$OUT_DIR/compile_mubin}"
if [ ! -x "$COMPILE_MUBIN" ]; then
  /opt/ub/bin/g++ -O2 -I/opt/ub-musa/include "$NATIVE_DIR/compile_mubin.cpp" \
    -L/usr/local/musa/lib -Wl,-rpath,/usr/local/musa/lib -lmtrtc \
    -o "$COMPILE_MUBIN"
fi

# Generate .mu files from kit CUDA sources
DP_KIT_DIR="$KIT_DIR" DP_SEZM_OUT_DIR="$OUT_DIR" python3 "$SCRIPT_DIR/gen_rm_all.py"
DP_KIT_DIR="$KIT_DIR" DP_SEZM_OUT_DIR="$OUT_DIR" python3 "$SCRIPT_DIR/gen_grid_pair.py"
DP_KIT_DIR="$KIT_DIR" DP_SEZM_OUT_DIR="$OUT_DIR" python3 "$SCRIPT_DIR/gen_zonal_scatter.py"

# Compile .mu -> .mubin
for name in sezm_competition sezm_segment_softmax sezm_flash_atten sezm_mixing sezm_norm; do
  "$COMPILE_MUBIN" "$SCRIPT_DIR/${name}.mu" "$OUT_DIR/${name}.mubin" --use_fast_math
done
for name in sezm_rotate_mix sezm_grid_pair sezm_zonal_scatter; do
  "$COMPILE_MUBIN" "$OUT_DIR/${name}.mu" "$OUT_DIR/${name}.mubin" --use_fast_math
done
rm -f /usr/local/musa/include/assert.h

# Compile .cpp -> lib*.so
COMMON_CXXFLAGS="-O3 -std=c++17 -fPIC -shared -I$SCRIPT_DIR -I/opt/dpa-fast/musa/include"
for name in sezm_competition sezm_segment_softmax sezm_flash_atten sezm_rotate_mix sezm_grid_pair sezm_zonal_scatter sezm_norm; do
  /opt/ub/bin/g++ $COMMON_CXXFLAGS "$SCRIPT_DIR/${name}.cpp" \
    -L/usr/lib/x86_64-linux-gnu -lmusa -ldl \
    -o "$OUT_DIR/lib${name}.so"
done

/opt/ub/bin/g++ $COMMON_CXXFLAGS -I/opt/ub-musa/include "$SCRIPT_DIR/sezm_mixing.cpp" \
  -L/usr/lib/x86_64-linux-gnu -L/usr/local/musa/lib -Wl,-rpath,/usr/local/musa/lib \
  -lmusa -lmublas -ldl \
  -o "$OUT_DIR/libsezm_mixing.so"

TORCH_DIR="$(python3 -c 'import torch, os; print(os.path.dirname(torch.__file__))')"
/opt/ub/bin/g++ -O3 -std=c++17 -fPIC -shared \
  -I"$TORCH_DIR/include" \
  -I"$TORCH_DIR/include/torch/csrc/api/include" \
  "$SCRIPT_DIR/sezm_bf16_cb.cpp" \
  -L"$TORCH_DIR/lib" -Wl,-rpath,"$TORCH_DIR/lib" \
  -ltorch -ltorch_cpu -lc10 \
  -o "$OUT_DIR/libsezm_bf16_cb.so"

ls -la "$OUT_DIR"/*.mubin "$OUT_DIR"/libsezm_*.so
