//! The A-only network's inference kernels: the accumulator update, the pairwise product
//! pool with its list of non-zero input groups, the dense layers, the activation and the
//! output dot product.
//!
//! * `aarch64`: [`neon`]. The dense layers and the dot product use `sdot` when the CPU has
//!   `dotprod` and widening multiplies when it does not.
//! * `x86_64`: [`avx2`] when the CPU has it, else [`scalar`].
//! * `wasm32` built with `simd128`: [`wasm`].
//! * anything else: [`scalar`].
//!
//! CPU features the build enables are assumed. The others are detected at run time, so a
//! `target-cpu=generic` release still gets the fast kernels.
//!
//! The arithmetic is that of `rsshogi-nnue-mini` (MIT), restated in [`scalar`]; every
//! backend returns exactly the scalar values.
//!
//! ## Why the vector arithmetic is exact
//!
//! * Accumulator sums wrap in `i16`, so the order in which columns are applied does not
//!   matter.
//! * The pool clamps both factors to `[0, 255]`. Their product fits a `u16`, and `>> 9`
//!   leaves at most 127.
//! * Dense inputs are therefore at most 127: they read the same as `i8`, and two
//!   `u8 x i8` products sum to `[-32512, 32258]`, which never saturates an `i16`. An input
//!   above 127 breaks this contract; it gives a wrong sum but stays memory-safe.
//! * The activation first saturates to `i16`. Both of its outputs are already at their
//!   limits for every value that changes (`32767^2 >> 21 = 511`, `32767 >> 7 = 255`).

use super::{Column, CompactColumn, FC1_INPUTS, FC2_INPUTS, HIDDEN, WIDTH};

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "aarch64")]
mod neon;
// Vector builds only use these as the reference of tests and benchmarks.
#[allow(dead_code)]
pub(crate) mod scalar;
#[cfg(test)]
mod tests;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

/// Four-byte input groups of the first dense layer.
pub(crate) const GROUPS: usize = WIDTH / 4;
/// Weights of one input group: four inputs for each output.
const BLOCK: usize = 4 * HIDDEN;

/// The first dense layer's input: 1,024 pooled bytes, each at most 127, and the ascending
/// indices of the four-byte groups that are not all zero.
#[repr(C, align(64))]
pub(crate) struct PooledInput {
    pub(crate) bytes: [u8; WIDTH],
    /// Only the first `nnz_len` entries mean anything. The kernels store eight indices at a
    /// time and leave leftovers behind them, for which there are eight spare slots.
    pub(crate) nnz: [u16; GROUPS + 8],
    pub(crate) nnz_len: usize,
}

impl PooledInput {
    /// The non-zero groups, in ascending order.
    #[inline]
    pub(crate) fn nnz(&self) -> &[u16] {
        &self.nnz[..self.nnz_len]
    }
}

impl Default for PooledInput {
    #[inline]
    fn default() -> Self {
        Self {
            bytes: [0; WIDTH],
            nnz: [0; GROUPS + 8],
            nnz_len: 0,
        }
    }
}

/// For every 8-bit mask, the positions of its set bits in ascending order, then zeros.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
static MASK_POSITIONS: [[u16; 8]; 256] = {
    let mut table = [[0; 8]; 256];
    let mut mask = 0;
    while mask < 256 {
        let (mut count, mut bit) = (0, 0);
        while bit < 8 {
            if mask >> bit & 1 == 1 {
                table[mask][count] = bit as u16;
                count += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    table
};

/// The number of set bits of every 8-bit mask. `aarch64` counts bits in a vector register
/// and baseline `x86_64` has no `popcnt`, so a load is cheaper on both.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
static MASK_COUNT: [u8; 256] = {
    let mut table = [0; 256];
    let mut mask = 0;
    while mask < 256 {
        table[mask] = mask.count_ones() as u8;
        mask += 1;
    }
    table
};

/// A dense layer's weights as one block per input group. Panics on any other length.
#[inline(always)]
fn blocks(weights: &[i8], inputs: usize) -> &[[i8; BLOCK]] {
    assert_eq!(weights.len(), inputs * HIDDEN, "a dense layer's weights");
    weights.as_chunks().0
}

/// Whether every group of `input` that is not all zero is in the ascending `nnz`, for debug
/// assertions.
fn lists_nonzero_groups(nnz: &[u16], input: &[u8; WIDTH]) -> bool {
    let mut groups = input.as_chunks::<4>().0.iter().zip(0..);
    let mut listed = nnz.iter();
    groups.all(|(bytes, group)| *bytes == [0; 4] || listed.any(|&g| g == group))
}

/// Calls the kernel of the best backend this CPU has.
macro_rules! dispatch {
    ($kernel:ident $(::<$generic:ident>)? ($($arg:expr),*)) => {
        cfg_select! {
            target_arch = "aarch64" => { neon::$kernel $(::<$generic>)? ($($arg),*) }
            target_arch = "x86_64" => {
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2, the kernel's only requirement, was just detected.
                    unsafe { avx2::$kernel $(::<$generic>)? ($($arg),*) }
                } else {
                    scalar::$kernel $(::<$generic>)? ($($arg),*)
                }
            }
            all(target_arch = "wasm32", target_feature = "simd128") => {
                wasm::$kernel $(::<$generic>)? ($($arg),*)
            }
            _ => { scalar::$kernel $(::<$generic>)? ($($arg),*) }
        }
    };
}

/// `dst = src - Σ removed + Σ added`, wrapping in `i16`.
#[inline]
pub(crate) fn update(
    dst: &mut Column,
    src: &Column,
    removed: &[&CompactColumn],
    added: &[&CompactColumn],
) {
    dispatch!(update(dst, src, removed, added))
}

/// Overwrites `out` with the pooled products of both accumulators (the side to move's
/// first) and their non-zero groups: `clamp(a, 0, 255) * clamp(b, 0, 255) / 512` for each
/// channel `i < 512` and its partner `i + 512`.
#[inline]
pub(crate) fn pool_nnz(accumulators: [&Column; 2], out: &mut PooledInput) {
    dispatch!(pool_nnz(accumulators, out))
}

/// `out = bias + W input`, where `nnz` lists the non-zero groups of `input` once each, as
/// [`pool_nnz`] does. A backend may skip the others or not. `weights` is
/// `[GROUPS][32][4]`; panics if its length is anything else.
#[inline]
pub(crate) fn dense_sparse(
    weights: &[i8],
    bias: &[i32; HIDDEN],
    input: &[u8; WIDTH],
    nnz: &[u16],
    out: &mut [i32; HIDDEN],
) {
    debug_assert!(input.iter().all(|&byte| byte <= 127));
    debug_assert!(nnz.is_sorted_by(|a, b| a < b) && lists_nonzero_groups(nnz, input));
    dispatch!(dense_sparse(weights, bias, input, nnz, out))
}

/// `out = bias + W input` over every input. `weights` is `[IN / 4][32][4]`. Panics if its
/// length is anything else.
#[inline]
pub(crate) fn dense_all<const IN: usize>(
    weights: &[i8],
    bias: &[i32; HIDDEN],
    input: &[u8; IN],
    out: &mut [i32; HIDDEN],
) {
    debug_assert!(input.iter().all(|&byte| byte <= 127));
    dispatch!(dense_all::<IN>(weights, bias, input, out))
}

/// Each input `z` twice: `clamp(z^2 >> (2 * SCALE_BITS + 7), 0, 127)` in the first half of
/// `out` and `clamp(z >> SCALE_BITS, 0, 127)` in the second. `SCALE_BITS` is 6 or 7.
#[inline]
pub(crate) fn activate<const SCALE_BITS: u32>(input: &[i32; HIDDEN], out: &mut [u8; FC1_INPUTS]) {
    dispatch!(activate::<SCALE_BITS>(input, out))
}

/// `Σ weights[i] * input[i]`.
#[inline]
pub(crate) fn dot128(weights: &[i8; FC2_INPUTS], input: &[u8; FC2_INPUTS]) -> i32 {
    debug_assert!(input.iter().all(|&byte| byte <= 127));
    dispatch!(dot128(weights, input))
}

/// The backend this process runs: `neon-dotprod`, `neon`, `avx2`, `wasm-simd128` or
/// `scalar`.
#[allow(dead_code)]
pub(crate) fn backend_name() -> &'static str {
    dispatch!(backend_name())
}
