#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

target=wasm32-unknown-emscripten
variant="${1:?usage: scripts/build-wasm.sh <variant> [output directory]}"
out="${2:-dist/wasm/$variant}"
case "$variant" in
  kp128) feature=nnue_kp_128x2_32_32 ;;
  kp256) feature=nnue_kp_256x2_32_32 ;;
  halfkp128) feature=nnue_halfkp_128x2_32_32 ;;
  halfkp256) feature=nnue_halfkp_256x2_32_32 ;;
  halfkp768) feature=nnue_halfkp_768x2_16_64 ;;
  sfnn1536) feature=sfnn_halfkahm2_1536_15_32_k3k3 ;;
  halfka1024) feature=sfnn_halfkahm2_1024_15_64_progress8kpabs ;;
  halfka1024ek) feature=sfnn_halfkahm2_1024_15_64_progress8ek ;;
  halfka2304) feature=sfnn_halfkahm2_2304_15_64_progress8ek ;;
  ka2048) feature=sfnn_ka2_2048_8_64_progress8x ;;
  ka4096) feature=sfnn_ka2_4096_8_64_progress8x ;;
  sirius) feature=sfnn_halfkahm2_threat_1024_15_64_8gp ;;
  rijin) feature=sfnn_halfkahm2txd_768_15_32_k3k3 ;;
  p2shogi) feature=p2nnue_halfkahm_1024_15_32_opn_kh ;;
  threat32) feature=sfnn_halfkahm2_threat_1024_32_32_progress8 ;;
  hce) feature=hce_material_17 ;;
  hce-mobility) feature=hce_mobility_107_57 ;;
  *) echo "Unknown WASM variant: $variant" >&2; exit 2 ;;
esac

# The Rust standard library must be rebuilt with atomics so Rust's thread-local
# storage is not shared by all pthreads. Keep the unstable Cargo flag scoped to
# this build and use the same pinned compiler as the native builds.
export RUSTFLAGS="-C target-feature=+atomics,+bulk-memory,+mutable-globals,+simd128 -C link-arg=-pthread"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target}"
shim="$(mktemp -d)"
trap 'rm -rf "$shim"' EXIT
emcc -pthread -c wasm/main.c -o "$shim/main.o"
RUSTC_BOOTSTRAP=1 cargo rustc -Z build-std=std,panic_abort --locked --release --target "$target" -p attic --bin attic \
  --no-default-features --features "$feature" -- \
  -C "link-arg=$shim/main.o" \
  -C link-arg=-sMODULARIZE=1 -C link-arg=-sEXPORT_ES6=1 \
  -C link-arg=-sPROXY_TO_PTHREAD=1 -C link-arg=-sPTHREAD_POOL_SIZE=2 \
  -C link-arg=-sALLOW_MEMORY_GROWTH=1 -C link-arg=-sSTACK_SIZE=2097152 \
  -C link-arg=-sFORCE_FILESYSTEM=1 \
  -C 'link-arg=-sINCOMING_MODULE_JS_API=["wasmBinary","locateFile","mainScriptUrlOrBlob","print","printErr","onRuntimeInitialized","postRun"]' \
  -C 'link-arg=-sEXPORTED_FUNCTIONS=["_main","_attic_command"]' \
  -C 'link-arg=-sEXPORTED_RUNTIME_METHODS=["ccall","FS","PThread"]'

mkdir -p "$out"
built="$CARGO_TARGET_DIR/$target/release"
cp "$built/attic.js" "$out/attic.js"
cp "$built/attic.wasm" "$out/attic.wasm"
cp wasm/engine.mjs wasm/engine.d.mts LICENSE "$out/"
version="$(sed -n 's/^version = "\([^"]*\)"/\1/p' Cargo.toml)"
cat > "$out/package.json" <<JSON
{
  "name": "@rshogi/attic-wasm-$variant",
  "version": "$version",
  "type": "module",
  "license": "GPL-3.0-only",
  "exports": { ".": "./engine.mjs", "./engine": "./engine.mjs", "./wasm": "./attic.wasm" }
}
JSON
