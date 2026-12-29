#!/usr/bin/env bash
# Build the embedded attic engine as one dynamic `.xcframework` per network
# shape, plus a macOS host dylib for integration tests on this machine.
#
#   --variant  xcframework / module name              Cargo feature (network ID)
#   HCE        hce_mobility107_57                     hce_mobility_107_57
#   HalfKP128  halfkp128x2_32_32                      nnue_halfkp_128x2_32_32
#   HalfKP256  halfkp256x2_32_32                      nnue_halfkp_256x2_32_32
#   SFNN1536   halfkahm2_1536_15_32_k3k3              sfnn_halfkahm2_1536_15_32_k3k3
#   KP256      kp256x2_32_32                          nnue_kp_256x2_32_32
#   HalfKP768  halfkp768x2_16_64                      nnue_halfkp_768x2_16_64
#   HalfKP1024 halfkp1024x2_8_32                      nnue_halfkp_1024x2_8_32
#   HalfKP512  halfkp512x2_8_64                       nnue_halfkp_512x2_8_64
#   HalfKPE9   halfkpe9_256x2_32_32                   nnue_halfkpe9_256x2_32_32
#   Threat15   halfkahm2_threat_1024_15_64_8gp        sfnn_halfkahm2_threat_1024_15_64_8gp
#   TXD768     halfkahm2txd_768_15_32_k3k3            sfnn_halfkahm2txd_768_15_32_k3k3
#   SFNN1024   halfkahm2_1024_15_64_progress8kpabs    sfnn_halfkahm2_1024_15_64_progress8kpabs
#   SFNN1024EK halfkahm2_1024_15_64_progress8ek       sfnn_halfkahm2_1024_15_64_progress8ek
#   KA2048     ka2_2048_8_64_progress8x               sfnn_ka2_2048_8_64_progress8x
#   KA4096     ka2_4096_8_64_progress8x               sfnn_ka2_4096_8_64_progress8x
#   SFNN2304   halfkahm2_2304_15_64_progress8ek       sfnn_halfkahm2_2304_15_64_progress8ek
#   OpnKH1024  halfkahm_1024_15_32_opn_kh             p2nnue_halfkahm_1024_15_32_opn_kh
#   Threat32   halfkahm2_threat_1024_32_32_progress8  sfnn_halfkahm2_threat_1024_32_32_progress8
#   AOnly1024  aonly_1024_i8_progress8                aonly_1024_i8_progress8
#
# HCE is a local-only build: `scripts/package-attic-release.sh` and the SwiftPM
# manifests leave it out, so consumers copy its xcframework by hand.
#
# Outputs: Frameworks/<name>.xcframework and
#   Frameworks/macos-host/libartemis_attic_hce.dylib
#
# `--all-host` additionally builds one macOS host dylib per selected variant,
# `Frameworks/macos-host/libartemis_attic_<lowercase variant>.dylib` (the HCE
# one is always built unless `--skip-host`).
#
# Runs share the Cargo target directory and overwrite each other's dylib, so give
# every concurrent run its own absolute `ARTEMIS_ATTIC_TARGET_DIR`.
#
# Each framework slice (aarch64-apple-ios, aarch64-apple-ios-sim) is a cdylib
# linked with an @rpath install name and an exported-symbols list, so only the
# six `artemis_attic_*` C symbols are visible.
#
# Rustflags: the repository's `.cargo/config.toml` compiles for the build
# machine's CPU (`-C target-cpu=native`). The iOS slices run elsewhere, so they
# are built with no rustflags at all (RUSTFLAGS and Cargo config flags are both
# ignored). Host dylibs never leave this machine and keep the inherited flags.
#
# Usage: scripts/build-attic-xcframeworks.sh [--variant <name>]... [--skip-host] [--all-host]
#   <name>: HCE HalfKP128 HalfKP256 SFNN1536 KP256 HalfKP768 HalfKP1024 HalfKP512 HalfKPE9 Threat15 TXD768 SFNN1024 SFNN1024EK KA2048 KA4096 SFNN2304 OpnKH1024 Threat32 AOnly1024
set -euo pipefail

# Homebrew's cargo is broken on some machines; always prefer rustup's.
export PATH="$HOME/.cargo/bin:$PATH"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BRIDGE="$ROOT/apple/attic-bridge"
OUT="$ROOT/Frameworks"
EXP="$BRIDGE/artemis_attic.exp"
HEADER="$BRIDGE/include/artemis_attic.h"
TARGET_DIR="${ARTEMIS_ATTIC_TARGET_DIR:-$BRIDGE/target}"
BUNDLE_PREFIX="${ARTEMIS_ATTIC_BUNDLE_PREFIX:-org.rshogi.attic}"
IOS_MIN="17.0"
MACOS_MIN="14.0"
IOS_TARGETS=(aarch64-apple-ios aarch64-apple-ios-sim)
EXPECTED_SYMBOLS="_artemis_attic_abi_version
_artemis_attic_arch_id
_artemis_attic_convert_book_archive
_artemis_attic_create
_artemis_attic_destroy
_artemis_attic_send"

ALL_VARIANTS=(HCE HalfKP128 HalfKP256 SFNN1536 KP256 HalfKP768 HalfKP1024 HalfKP512 HalfKPE9 Threat15 TXD768 SFNN1024 SFNN1024EK KA2048 KA4096 SFNN2304 OpnKH1024 Threat32 AOnly1024)
feature_for() {
  case "$1" in
    HCE) echo hce_mobility_107_57 ;;
    HalfKP128) echo nnue_halfkp_128x2_32_32 ;;
    HalfKP256) echo nnue_halfkp_256x2_32_32 ;;
    SFNN1536) echo sfnn_halfkahm2_1536_15_32_k3k3 ;;
    KP256) echo nnue_kp_256x2_32_32 ;;
    HalfKP768) echo nnue_halfkp_768x2_16_64 ;;
    HalfKP1024) echo nnue_halfkp_1024x2_8_32 ;;
    HalfKP512) echo nnue_halfkp_512x2_8_64 ;;
    HalfKPE9) echo nnue_halfkpe9_256x2_32_32 ;;
    Threat15) echo sfnn_halfkahm2_threat_1024_15_64_8gp ;;
    TXD768) echo sfnn_halfkahm2txd_768_15_32_k3k3 ;;
    SFNN1024) echo sfnn_halfkahm2_1024_15_64_progress8kpabs ;;
    SFNN1024EK) echo sfnn_halfkahm2_1024_15_64_progress8ek ;;
    KA2048) echo sfnn_ka2_2048_8_64_progress8x ;;
    KA4096) echo sfnn_ka2_4096_8_64_progress8x ;;
    SFNN2304) echo sfnn_halfkahm2_2304_15_64_progress8ek ;;
    OpnKH1024) echo p2nnue_halfkahm_1024_15_32_opn_kh ;;
    Threat32) echo sfnn_halfkahm2_threat_1024_32_32_progress8 ;;
    AOnly1024) echo aonly_1024_i8_progress8 ;;
    *) echo "unknown variant: $1" >&2; return 1 ;;
  esac
}

# name_for <variant>
# Framework, module and SwiftPM product name; lowercase, and a valid Swift/C identifier.
name_for() {
  case "$1" in
    HCE) echo hce_mobility107_57 ;;
    HalfKP128) echo halfkp128x2_32_32 ;;
    HalfKP256) echo halfkp256x2_32_32 ;;
    SFNN1536) echo halfkahm2_1536_15_32_k3k3 ;;
    KP256) echo kp256x2_32_32 ;;
    HalfKP768) echo halfkp768x2_16_64 ;;
    HalfKP1024) echo halfkp1024x2_8_32 ;;
    HalfKP512) echo halfkp512x2_8_64 ;;
    HalfKPE9) echo halfkpe9_256x2_32_32 ;;
    Threat15) echo halfkahm2_threat_1024_15_64_8gp ;;
    TXD768) echo halfkahm2txd_768_15_32_k3k3 ;;
    SFNN1024) echo halfkahm2_1024_15_64_progress8kpabs ;;
    SFNN1024EK) echo halfkahm2_1024_15_64_progress8ek ;;
    KA2048) echo ka2_2048_8_64_progress8x ;;
    KA4096) echo ka2_4096_8_64_progress8x ;;
    SFNN2304) echo halfkahm2_2304_15_64_progress8ek ;;
    OpnKH1024) echo halfkahm_1024_15_32_opn_kh ;;
    Threat32) echo halfkahm2_threat_1024_32_32_progress8 ;;
    AOnly1024) echo aonly_1024_i8_progress8 ;;
    *) echo "unknown variant: $1" >&2; return 1 ;;
  esac
}

variants=()
build_host=1
all_host=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant) variants+=("$2"); shift 2 ;;
    --skip-host) build_host=0; shift ;;
    --all-host) all_host=1; shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ ${#variants[@]} -gt 0 ]] || variants=("${ALL_VARIANTS[@]}")
for variant in "${variants[@]}"; do feature_for "$variant" >/dev/null || exit 2; done

log() { printf '\n==> %s\n' "$*"; }

for tool in cargo rustup xcodebuild codesign nm otool plutil lipo; do
  command -v "$tool" >/dev/null || { echo "error: $tool not found" >&2; exit 1; }
done
for file in "$BRIDGE/Cargo.toml" "$EXP" "$HEADER"; do
  [[ -f "$file" ]] || { echo "error: missing $file" >&2; exit 1; }
done
# Queried from inside the repo so rustup reports the `rust-toolchain.toml` pin.
installed_targets="$(cd "$BRIDGE" && rustup target list --installed)"
for t in "${IOS_TARGETS[@]}"; do
  grep -qx "$t" <<<"$installed_targets" \
    || { echo "error: run 'rustup target add $t' inside $ROOT (pinned toolchain)" >&2; exit 1; }
done

package_version="$(sed -n 's/^version = "\(.*\)"/\1/p' "$BRIDGE/Cargo.toml" | head -n1)"
[[ -n "$package_version" ]] || { echo "error: no version in $BRIDGE/Cargo.toml" >&2; exit 1; }
build_number="${ARTEMIS_ATTIC_BUILD_NUMBER:-1}"

# cargo_cdylib <target> <feature> <install-name>
# Builds the cdylib for one target; link args apply to the final crate only.
# Runs in the main shell (never inside `$(...)`, where errexit is not inherited), and fails
# explicitly so a cargo error always aborts the script. Pass deployment-target and rustflags
# env vars as `VAR=value cargo_cdylib ...`.
cargo_cdylib() {
  local target="$1" feature="$2" install_name="$3"
  (
    cd "$BRIDGE"
    cargo rustc --locked --quiet --release --lib --crate-type cdylib \
      --target "$target" --features "$feature" --target-dir "$TARGET_DIR" -- \
      -C "link-arg=-Wl,-install_name,$install_name" \
      -C "link-arg=-Wl,-exported_symbols_list,$EXP" \
      -C "link-arg=-Wl,-dead_strip"
  ) || { echo "error: cargo build failed for $target ($feature)" >&2; exit 1; }
  local built
  built="$(cdylib_path "$target")"
  [[ -f "$built" ]] || { echo "error: cargo produced no dylib at $built" >&2; exit 1; }
}

# cdylib_path <target>
cdylib_path() {
  echo "$TARGET_DIR/$1/release/libartemis_attic.dylib"
}

# verify_exports <binary>
verify_exports() {
  local bin="$1" actual
  actual="$(nm -gU "$bin" | awk '{print $NF}' | sort)"
  if [[ "$actual" != "$EXPECTED_SYMBOLS" ]]; then
    echo "error: unexpected exported symbols in $bin:" >&2
    echo "$actual" >&2
    exit 1
  fi
  echo "   exports OK ($(wc -l <<<"$actual" | tr -d ' ') symbols): $(tr '\n' ' ' <<<"$actual")"
}

# verify_install_name <binary> <expected>
verify_install_name() {
  local id
  id="$(otool -D "$1" | tail -n +2)"
  [[ "$id" == "$2" ]] || { echo "error: install name '$id' != '$2'" >&2; exit 1; }
  echo "   install name OK: $id"
}

# write_info_plist <plist> <name> <platform>
write_info_plist() {
  local plist="$1" name="$2" platform="$3"
  # Bundle identifiers allow only alphanumerics, hyphens and periods.
  local bundle_id="$BUNDLE_PREFIX.${name//_/-}"
  cat > "$plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleDevelopmentRegion</key>
	<string>en</string>
	<key>CFBundleExecutable</key>
	<string>$name</string>
	<key>CFBundleIdentifier</key>
	<string>$bundle_id</string>
	<key>CFBundleInfoDictionaryVersion</key>
	<string>6.0</string>
	<key>CFBundleName</key>
	<string>$name</string>
	<key>CFBundlePackageType</key>
	<string>FMWK</string>
	<key>CFBundleShortVersionString</key>
	<string>$package_version</string>
	<key>CFBundleSupportedPlatforms</key>
	<array>
		<string>$platform</string>
	</array>
	<key>CFBundleVersion</key>
	<string>$build_number</string>
	<key>MinimumOSVersion</key>
	<string>$IOS_MIN</string>
	<key>UIDeviceFamily</key>
	<array>
		<integer>1</integer>
		<integer>2</integer>
	</array>
</dict>
</plist>
PLIST
  plutil -lint "$plist" >/dev/null
}

# write_modulemap <framework> <name>
# Lets Swift / Clang `import <name>` from the SwiftPM binary target.
write_modulemap() {
  local fw="$1" name="$2"
  mkdir -p "$fw/Modules"
  cat > "$fw/Modules/module.modulemap" <<MODULEMAP
framework module $name {
    header "artemis_attic.h"
    export *
}
MODULEMAP
}

STAGE="$TARGET_DIR/frameworks"
mkdir -p "$OUT"

for variant in "${variants[@]}"; do
  feature="$(feature_for "$variant")"
  name="$(name_for "$variant")"
  install_name="@rpath/$name.framework/$name"
  xcargs=()
  for target in "${IOS_TARGETS[@]}"; do
    log "$name: building $target ($feature)"
    # An empty CARGO_ENCODED_RUSTFLAGS outranks RUSTFLAGS and every Cargo config.
    CARGO_ENCODED_RUSTFLAGS="" IPHONEOS_DEPLOYMENT_TARGET="$IOS_MIN" \
      cargo_cdylib "$target" "$feature" "$install_name"
    dylib="$(cdylib_path "$target")"
    platform="iPhoneOS"
    [[ "$target" == *-sim ]] && platform="iPhoneSimulator"
    fw="$STAGE/$target/$name.framework"
    rm -rf "$fw"
    mkdir -p "$fw/Headers"
    cp "$dylib" "$fw/$name"
    cp "$HEADER" "$fw/Headers/"
    write_modulemap "$fw" "$name"
    write_info_plist "$fw/Info.plist" "$name" "$platform"
    verify_exports "$fw/$name"
    verify_install_name "$fw/$name" "$install_name"
    echo "   $(lipo -archs "$fw/$name") $(du -h "$fw/$name" | cut -f1)"
    xcargs+=(-framework "$fw")
  done
  log "$name: packaging xcframework"
  rm -rf "$OUT/$name.xcframework"
  xcodebuild -create-xcframework "${xcargs[@]}" -output "$OUT/$name.xcframework" >/dev/null
  echo "   $OUT/$name.xcframework"
done

# build_host_dylib <variant>
build_host_dylib() {
  local feature host_name host_install dylib
  feature="$(feature_for "$1")"
  host_name="libartemis_attic_$(tr '[:upper:]' '[:lower:]' <<<"$1").dylib"
  host_install="@rpath/$host_name"
  log "macOS host: building aarch64-apple-darwin ($feature)"
  MACOSX_DEPLOYMENT_TARGET="$MACOS_MIN" cargo_cdylib aarch64-apple-darwin "$feature" "$host_install"
  dylib="$(cdylib_path aarch64-apple-darwin)"
  mkdir -p "$OUT/macos-host"
  cp "$dylib" "$OUT/macos-host/$host_name"
  # The linker's ad-hoc signature covers the binary; copying keeps it valid.
  codesign --verify "$OUT/macos-host/$host_name"
  verify_exports "$OUT/macos-host/$host_name"
  verify_install_name "$OUT/macos-host/$host_name" "$host_install"
  echo "   $OUT/macos-host/$host_name"
}

if [[ $build_host -eq 1 ]]; then
  build_host_dylib HCE
  if [[ $all_host -eq 1 ]]; then
    for variant in "${variants[@]}"; do
      [[ "$variant" == HCE ]] || build_host_dylib "$variant"
    done
  fi
fi

log "Done"
