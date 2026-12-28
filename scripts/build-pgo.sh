#!/usr/bin/env bash
# Reproducible 2-stage LLVM PGO build helper for `attic`.
#
# Usage:
#   scripts/build-pgo.sh --eval-dir <EVAL_DIR> --train-sfen <TRAIN_SFEN> [options]
#
# Options:
#   --eval-dir <DIR>       Directory containing evaluation files (e.g. nn.bin + progress.bin)
#   --train-sfen <FILE>    SFEN file for PGO profile generation (keep disjoint from bench set)
#   --feature <NAME>       Cargo feature (default: sfnn_halfkahm_merged_threat_1024_16_64_progress8ek3)
#   --nodes <N>            Nodes per training position (default: 5000)
#   --hash <MB>            USI_Hash in MB for training (default: 64)
#   --target-cpu <CPU>     rustc -C target-cpu value (default: native)
#   --out <PATH>           Optional destination path to copy the final PGO binary
#   --work-dir <DIR>       Scratch directory for .profraw/.profdata (default: mktemp -d)
set -euo pipefail

EVAL_DIR=""
TRAIN_SFEN=""
FEATURE="sfnn_halfkahm_merged_threat_1024_16_64_progress8ek3"
NODES=5000
HASH_MB=64
TARGET_CPU="native"
OUT_BIN=""
WORK_DIR=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --eval-dir) EVAL_DIR="$2"; shift 2 ;;
        --train-sfen) TRAIN_SFEN="$2"; shift 2 ;;
        --feature) FEATURE="$2"; shift 2 ;;
        --nodes) NODES="$2"; shift 2 ;;
        --hash) HASH_MB="$2"; shift 2 ;;
        --target-cpu) TARGET_CPU="$2"; shift 2 ;;
        --out) OUT_BIN="$2"; shift 2 ;;
        --work-dir) WORK_DIR="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ -z "$EVAL_DIR" || -z "$TRAIN_SFEN" ]]; then
    echo "error: --eval-dir and --train-sfen are required" >&2
    exit 2
fi

if [[ ! -d "$EVAL_DIR" ]]; then
    echo "error: eval dir not found: $EVAL_DIR" >&2
    exit 2
fi
if [[ ! -f "$TRAIN_SFEN" ]]; then
    echo "error: train sfen not found: $TRAIN_SFEN" >&2
    exit 2
fi

find_llvm_profdata() {
    if [[ -n "${LLVM_PROFDATA:-}" && -x "${LLVM_PROFDATA}" ]]; then
        echo "${LLVM_PROFDATA}"
        return 0
    fi
    local sysroot host candidate
    sysroot="$(rustc --print sysroot)"
    host="$(rustc -vV | awk '/^host:/ { print $2 }')"
    candidate="${sysroot}/lib/rustlib/${host}/bin/llvm-profdata"
    if [[ -x "$candidate" ]]; then
        echo "$candidate"
        return 0
    fi
    if command -v llvm-profdata >/dev/null 2>&1; then
        command -v llvm-profdata
        return 0
    fi
    for candidate in /opt/homebrew/opt/llvm/bin/llvm-profdata /usr/local/opt/llvm/bin/llvm-profdata; do
        if [[ -x "$candidate" ]]; then
            echo "$candidate"
            return 0
        fi
    done
    if command -v xcrun >/dev/null 2>&1 && xcrun -f llvm-profdata >/dev/null 2>&1; then
        xcrun -f llvm-profdata
        return 0
    fi
    echo "error: llvm-profdata not found (install rustup component llvm-tools or Homebrew llvm)" >&2
    return 1
}

PROFDATA_BIN="$(find_llvm_profdata)"
CLEANUP_WORK=0
if [[ -z "$WORK_DIR" ]]; then
    WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/attic-pgo.XXXXXX")"
    CLEANUP_WORK=1
else
    mkdir -p "$WORK_DIR"
fi
trap '[[ "$CLEANUP_WORK" -eq 1 ]] && rm -rf "$WORK_DIR"' EXIT

RAW_DIR="${WORK_DIR}/raw"
MERGED="${WORK_DIR}/merged.profdata"
mkdir -p "$RAW_DIR"
rm -f "${RAW_DIR}"/*.profraw "$MERGED"

# Prevent cc-rs (e.g. libmimalloc-sys) from inheriting incompatible C compiler PGO flags
# from RUSTFLAGS (on macOS, Apple clang's __llvm_prf_data ABI conflicts with rustc's LLVM
# runtime and causes SIGSEGV inside __llvm_profile_instrument_target).
GEN_CFLAGS="${CFLAGS:+${CFLAGS} }-fno-profile-generate"
USE_CFLAGS="${CFLAGS:+${CFLAGS} }-fno-profile-use"

echo "[pgo 1/3] Building instrumented binary (feature=${FEATURE}, target-cpu=${TARGET_CPU})"
CFLAGS="${GEN_CFLAGS}" \
RUSTFLAGS="-C target-cpu=${TARGET_CPU} -C profile-generate=${RAW_DIR}" \
    cargo build --release -p attic --bin attic \
    --no-default-features --features "${FEATURE}" \
    --target-dir "${WORK_DIR}/target-gen"

# Drop any .profraw files emitted by build scripts during stage 1.
rm -f "${RAW_DIR}"/*.profraw

GEN_BIN="${WORK_DIR}/target-gen/release/attic"
echo "[pgo 2/3] Collecting profile on ${TRAIN_SFEN} (${NODES} nodes/pos, Hash=${HASH_MB}MB)"
{
    printf 'usi\n'
    printf 'setoption name EvalDir value %s\n' "$EVAL_DIR"
    printf 'setoption name Threads value 1\n'
    printf 'setoption name USI_Hash value %s\n' "$HASH_MB"
    printf 'setoption name USI_OwnBook value false\n'
    printf 'isready\n'
    printf 'bench %s 1 %s %s nodes\n' "$HASH_MB" "$NODES" "$TRAIN_SFEN"
    printf 'quit\n'
} | "$GEN_BIN" >/dev/null

"$PROFDATA_BIN" merge -o "$MERGED" "${RAW_DIR}"/*.profraw

echo "[pgo 3/3] Building PGO-optimized binary"
CFLAGS="${USE_CFLAGS}" \
RUSTFLAGS="-C target-cpu=${TARGET_CPU} -C profile-use=${MERGED}" \
    cargo build --release -p attic --bin attic \
    --no-default-features --features "${FEATURE}"

FINAL_BIN="target/release/attic"
if [[ -n "$OUT_BIN" ]]; then
    cp "$FINAL_BIN" "$OUT_BIN"
    FINAL_BIN="$OUT_BIN"
fi
echo "[pgo] Done: ${FINAL_BIN}"
