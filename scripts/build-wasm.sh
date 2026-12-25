#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

target=wasm32-unknown-emscripten
variant="${1:?usage: scripts/build-wasm.sh <variant-or-feature> [output directory]}"
out="${2:-dist/wasm/$variant}"
case "$variant" in
  kp128) feature=nnue_kp_128x2_32_32 ;;
  kp256) feature=nnue_kp_256x2_32_32 ;;
  halfkp128) feature=nnue_halfkp_128x2_32_32 ;;
  halfkp256) feature=nnue_halfkp_256x2_32_32 ;;
  halfkp768) feature=nnue_halfkp_768x2_16_64 ;;
  halfkp1024) feature=nnue_halfkp_1024x2_8_32 ;;
  halfkp512) feature=nnue_halfkp_512x2_8_64 ;;
  halfkpe9) feature=nnue_halfkpe9_256x2_32_32 ;;
  sfnn1536) feature=sfnn_halfkahm2_1536_15_32_k3k3 ;;
  halfka1024) feature=sfnn_halfkahm2_1024_15_64_progress8kpabs ;;
  halfka1024ek) feature=sfnn_halfkahm2_1024_15_64_progress8ek ;;
  halfka2304) feature=sfnn_halfkahm2_2304_15_64_progress8ek ;;
  ka2048) feature=sfnn_ka2_2048_8_64_progress8x ;;
  ka4096) feature=sfnn_ka2_4096_8_64_progress8x ;;
  threat15) feature=sfnn_halfkahm2_threat_1024_15_64_8gp ;;
  txd768) feature=sfnn_halfkahm2txd_768_15_32_k3k3 ;;
  opnkh1024) feature=p2nnue_halfkahm_1024_15_32_opn_kh ;;
  threat32) feature=sfnn_halfkahm2_threat_1024_32_32_progress8 ;;
  aonly1024) feature=aonly_1024_i8_progress8 ;;
  hce) feature=hce_material_17 ;;
  hce-mobility) feature=hce_mobility_107_57 ;;
  nnue_kp_128x2_32_32 | \
  nnue_kp_256x2_32_32 | \
  nnue_halfkp_128x2_32_32 | \
  nnue_halfkp_256x2_32_32 | \
  nnue_halfkp_768x2_16_64 | \
  nnue_halfkp_1024x2_8_32 | \
  nnue_halfkp_512x2_8_64 | \
  nnue_halfkpe9_256x2_32_32 | \
  sfnn_halfkahm2_1536_15_32_k3k3 | \
  sfnn_halfkahm2_1024_15_64_progress8kpabs | \
  sfnn_halfkahm2_1024_15_64_progress8ek | \
  sfnn_halfkahm2_2304_15_64_progress8ek | \
  sfnn_ka2_2048_8_64_progress8x | \
  sfnn_ka2_4096_8_64_progress8x | \
  sfnn_halfkahm2_threat_1024_15_64_8gp | \
  sfnn_halfkahm2txd_768_15_32_k3k3 | \
  p2nnue_halfkahm_1024_15_32_opn_kh | \
  sfnn_halfkahm2_threat_1024_32_32_progress8 | \
  aonly_1024_i8_progress8 | \
  synn_token_128x2_32_32 | \
  synn_token_256x2_32_32 | \
  synn_kp_128x2_32_32 | \
  synn_kp_256x2_32_32 | \
  synn_halfkp_128x2_32_32 | \
  synn_token_128x2_32_32_pair16 | \
  synn_token_128x2_32_32_pair16_o1 | \
  synn_token_128x2_32_32_pair16_o1_hm | \
  synn_token_128x2_32_32_pair16_m8_f2 | \
  hce_material_17 | \
  hce_mobility_107_57) feature="$variant" ;;
  *) echo "Unknown WASM variant or feature: $variant" >&2; exit 2 ;;
esac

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
