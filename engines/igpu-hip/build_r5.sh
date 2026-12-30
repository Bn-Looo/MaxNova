#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(cd "$ROOT/../.." && pwd)"
TR="${THEROCK:-/c/therock-dist-windows-gfx1151-10.1.0}"
HIPCC="$TR/bin/hipcc.exe"
TOK_CXX="$TR/lib/llvm/bin/clang++.exe"
export HIP_PATH="$(cygpath -w "$TR")"
unset ROCM_PATH HIP_PATH_64 HIP_PATH_71 HIP_PATH_72
GPU_ARCH="gfx1151"
QWENOX_VER="$(tr -d ' \r\n' < "$BASE/VERSION" 2>/dev/null || echo 5.0.0)"
QWENOX_GITREV="r5perf"
VER_FLAGS=(-DQWENOX_VERSION_RAW="$QWENOX_VER" -DQWENOX_GIT_RAW="$QWENOX_GITREV")
LTO_PARTITIONS="${QWENOX_LTO_PARTITIONS:-16}"
HIP_LTO_FLAGS=(-Xoffload-linker "--lto-partitions=$LTO_PARTITIONS")

mkdir -p "$ROOT/obj" "$ROOT/bin"

echo "[1/3] Compiling r5-perf qwenox.o (41_dflash2.inc + 51_host_cfg.inc)..."
"$TOK_CXX" -O3 -std=c++17 -D__HIP_PLATFORM_AMD__ \
  -D_CRT_SECURE_NO_WARNINGS -D_CRT_NONSTDC_NO_DEPRECATE "${VER_FLAGS[@]}" \
  -I"$TR/include" -I"$ROOT/src" -DQWENOX_SPLIT_TU=1 \
  -c "$ROOT/src/engine/qwenox.cpp" -o "$ROOT/obj/qwenox.o.tmp" \
  && mv -f "$ROOT/obj/qwenox.o.tmp" "$ROOT/obj/qwenox.o" &
PID_HOST=$!

echo "[2/3] Compiling r5-perf tu_moe_gguf.o (26_kernels_moe_gguf.inc)..."
"$HIPCC" -O3 -std=c++17 --offload-arch="$GPU_ARCH" "${HIP_LTO_FLAGS[@]}" \
  -D_CRT_SECURE_NO_WARNINGS -D_CRT_NONSTDC_NO_DEPRECATE "${VER_FLAGS[@]}" \
  -I"$TR/include" -I"$ROOT/src" \
  -c "$ROOT/src/engine/tu_moe_gguf.hip" -o "$ROOT/obj/tu_moe_gguf.o.tmp" \
  && mv -f "$ROOT/obj/tu_moe_gguf.o.tmp" "$ROOT/obj/tu_moe_gguf.o" &
PID_MOE=$!

wait "$PID_HOST"
wait "$PID_MOE"

echo "[3/3] Linking maxnova-igpu-engine-r5.exe..."
OBJS=(
  "$ROOT/obj/qwenox.o"
  "$ROOT/obj/tu_moe_gguf.o"
  "$BASE/build/.engine-obj/tu_moe_lut.o"
  "$BASE/build/.engine-obj/tu_dense_gguf_gemv.o"
  "$BASE/build/.engine-obj/tu_dense_gguf_wmma_k.o"
  "$BASE/build/.engine-obj/tu_dense_gguf_wmma_iq.o"
  "$BASE/build/.engine-obj/tu_vision.o"
  "$BASE/build/.engine-obj/tu_dflash2.o"
  "$BASE/build/.engine-obj/tu_gdn.o"
  "$BASE/build/.engine-obj/tu_hgn_v2_ht.o"
  "$BASE/build/.engine-obj/tu_hgn_v2_q6.o"
  "$BASE/build/.engine-obj/tu_hgn_v2_q8.o"
  "$BASE/build/.engine-obj/tu_prefill.o"
  "$BASE/build/.engine-obj/tu_gemv.o"
  "$BASE/build/.engine-obj/tu_index_ple.o"
  "$BASE/build/.engine-obj/tu_moe_misc.o"
)
HOST_XLINK=()
for f in "$BASE"/build/.engine-obj/host_*.o; do
  HOST_XLINK+=(-Xlinker "$f")
done

OUT="$ROOT/bin/maxnova-igpu-engine-r5.exe"
"$HIPCC" -O3 -std=c++17 --offload-arch="$GPU_ARCH" \
  -L"$BASE/build/winlibs" -lrocblas -lhipblaslt \
  "${OBJS[@]}" "${HOST_XLINK[@]}" \
  -o "$OUT.tmp" && mv -f "$OUT.tmp" "$OUT"

echo "[DONE] Built: $OUT"
ls -la "$OUT"
