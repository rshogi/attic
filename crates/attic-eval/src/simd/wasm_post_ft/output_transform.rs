//! The accumulator's output transforms for WebAssembly SIMD128.
//!
//! Each transform is written once, as the function that makes one 16-byte block, and driven by
//! [`fill`], or by [`fill_with_nnz`], which lists fc_0's non-zero chunks in the same pass.

use core::arch::wasm32::*;

use super::sparse::emit_nnz;
use crate::types::HIDDEN_SIZE;

const EWM_CLAMP: u16 = 127 * 2;
const EWM_SHIFT: u32 = 9;
const HALF: usize = HIDDEN_SIZE / 2;

/// Write `block(j)` to `out[j..j + 16]` for every `j` in `0..n` by 16.
///
/// # Safety
/// `n` is a multiple of 16, `out` is writable for `n` bytes, and `block` is sound for every
/// such `j`.
#[inline(always)]
unsafe fn fill(n: usize, out: *mut u8, block: impl Fn(usize) -> v128) {
    let mut j = 0usize;
    while j < n {
        // SAFETY: `j + 16 <= n`.
        unsafe { v128_store(out.add(j).cast::<v128>(), block(j)) };
        j += 16;
    }
}

/// [`fill`], also writing the index (from `base_chunk`) of each non-zero 4-byte chunk to
/// `nnz_out`. Returns how many there are.
///
/// # Safety
/// As [`fill`] with `n` a multiple of 32, and `nnz_out` is writable for `n / 4` `u16`s.
#[inline(always)]
unsafe fn fill_with_nnz(
    n: usize,
    out: *mut u8,
    nnz_out: *mut u16,
    base_chunk: u16,
    block: impl Fn(usize) -> v128,
) -> usize {
    let mut count = 0usize;
    let mut j = 0usize;
    while j < n {
        // SAFETY: `j + 32 <= n`, and `count <= j / 4`, so the eight slots `emit_nnz` writes
        // end at or before `n / 4`.
        unsafe {
            let (a, b) = (block(j), block(j + 16));
            v128_store(out.add(j).cast::<v128>(), a);
            v128_store(out.add(j + 16).cast::<v128>(), b);
            count += emit_nnz(a, b, base_chunk + (j / 4) as u16, nnz_out.add(count));
        }
        j += 32;
    }
    count
}

/// Bytes `j..j + 16` of the standard shapes' output transform, `clamp(half[j], 0, 127)`.
///
/// # Safety
/// `half` is readable for `j + 16` lanes.
#[inline(always)]
unsafe fn clip_block(half: *const i16, j: usize) -> v128 {
    // SAFETY: the caller upholds this function's `# Safety` contract.
    unsafe {
        let a = v128_load(half.add(j).cast::<v128>());
        let b = v128_load(half.add(j + 8).cast::<v128>());
        u8x16_min(u8x16_narrow_i16x8(a, b), u8x16_splat(127))
    }
}

/// `(clamp(a, 0, MAX) * clamp(b, 0, MAX)) >> SHIFT` per `i16` lane.
///
/// `MAX * MAX < 2^16`, so the product is exact in the low 16 bits of
/// `i16x8_mul` and a logical shift recovers it; no widening multiply is needed.
#[inline(always)]
fn mul_shift<const MAX: u16, const SHIFT: u32>(a: v128, b: v128) -> v128 {
    const { assert!(MAX as u32 * MAX as u32 <= 0xffff) };
    let clamp = |v| i16x8_min(i16x8_max(v, i16x8_splat(0)), i16x8_splat(MAX as i16));
    u16x8_shr(i16x8_mul(clamp(a), clamp(b)), SHIFT)
}

/// Bytes `j..j + 16` of the pairwise element-wise multiply of one perspective.
///
/// # Safety
/// `half` is readable for `HIDDEN_SIZE` lanes and `j + 16 <= HALF`.
#[inline(always)]
unsafe fn ewm_block<const MAX: u16, const SHIFT: u32>(half: *const i16, j: usize) -> v128 {
    // SAFETY: the caller upholds this function's `# Safety` contract.
    unsafe {
        let load = |i: usize| v128_load(half.add(i).cast::<v128>());
        u8x16_narrow_i16x8(
            mul_shift::<MAX, SHIFT>(load(j), load(HALF + j)),
            mul_shift::<MAX, SHIFT>(load(j + 8), load(HALF + j + 8)),
        )
    }
}

/// Standard NNUE output transform: clip each `i16` accumulator lane to a `[0, 127]` byte.
#[inline]
pub fn clip_i16_to_u7(half: &[i16], out: &mut [u8]) {
    const { assert!(HIDDEN_SIZE.is_multiple_of(16)) };
    assert_eq!(half.len(), HIDDEN_SIZE);
    assert_eq!(out.len(), HIDDEN_SIZE);
    let p = half.as_ptr();
    // SAFETY: both slices are `HIDDEN_SIZE` long.
    unsafe { fill(HIDDEN_SIZE, out.as_mut_ptr(), |j| clip_block(p, j)) }
}

/// [`clip_i16_to_u7`] with the values kept as `i16`, for [`super::affine_u7_pairs`], fused
/// with the scan for its non-zero input pairs, numbered from `base_pair`. Returns how many
/// there are.
///
/// # Safety
/// `half` is readable and `out` writable for `HIDDEN_SIZE` `i16`s, and `nnz_out` is writable
/// for `HIDDEN_SIZE / 2` `u16`s.
#[inline]
pub unsafe fn clip_i16_to_u7_pairs_with_nnz_ptr(
    half: *const i16,
    out: *mut i16,
    nnz_out: *mut u16,
    base_pair: u16,
) -> usize {
    const { assert!(HIDDEN_SIZE.is_multiple_of(16)) };
    // SAFETY: a pair of `i16`s is a 4-byte chunk, so this is `fill_with_nnz` over
    // `2 * HIDDEN_SIZE` bytes; byte `j` is lane `j / 2`.
    unsafe {
        fill_with_nnz(2 * HIDDEN_SIZE, out.cast::<u8>(), nnz_out, base_pair, |j| {
            let v = v128_load(half.add(j / 2).cast::<v128>());
            i16x8_min(i16x8_max(v, i16x8_splat(0)), i16x8_splat(127))
        })
    }
}

/// [`ewm_block`] over a whole perspective.
#[inline(always)]
fn ewm<const MAX: u16, const SHIFT: u32>(half: &[i16], out: &mut [u8]) {
    const { assert!(HALF.is_multiple_of(32)) };
    assert_eq!(half.len(), HIDDEN_SIZE);
    assert_eq!(out.len(), HALF);
    let p = half.as_ptr();
    // SAFETY: the slices are `HIDDEN_SIZE` and `HALF` long.
    unsafe { fill(HALF, out.as_mut_ptr(), |j| ewm_block::<MAX, SHIFT>(p, j)) }
}

/// Pairwise element-wise multiply for one perspective (`[0, 254]`, `>> 9`).
#[inline]
pub fn ewm_one_perspective(half: &[i16], out: &mut [u8]) {
    ewm::<EWM_CLAMP, EWM_SHIFT>(half, out);
}

/// [`ewm_one_perspective`] fused with the non-zero chunk scan.
///
/// # Safety
/// `half` is readable for `HIDDEN_SIZE` `i16`s, `out` writable for `HIDDEN_SIZE / 2` bytes and
/// `nnz_out` for `HIDDEN_SIZE / 8` `u16`s.
#[inline]
pub unsafe fn ewm_one_perspective_with_nnz_ptr(
    half: *const i16,
    out: *mut u8,
    nnz_out: *mut u16,
    base_chunk: u16,
) -> usize {
    const { assert!(HALF.is_multiple_of(32)) };
    // SAFETY: forwarded contract.
    unsafe {
        fill_with_nnz(HALF, out, nnz_out, base_chunk, |j| {
            ewm_block::<EWM_CLAMP, EWM_SHIFT>(half, j)
        })
    }
}

/// Pairwise element-wise multiply for one perspective at file scale (`[0, 127]`, `>> 7`).
#[cfg(feature = "sfnn_threat")]
#[inline]
pub fn ewm_one_perspective_file_scale(half: &[i16], out: &mut [u8]) {
    ewm::<127, 7>(half, out);
}

/// [`ewm_one_perspective_file_scale`] fused with the non-zero chunk scan.
///
/// # Safety
/// See [`ewm_one_perspective_with_nnz_ptr`].
#[cfg(feature = "sfnn_threat")]
#[inline]
pub unsafe fn ewm_one_perspective_file_scale_with_nnz_ptr(
    half: *const i16,
    out: *mut u8,
    nnz_out: *mut u16,
    base_chunk: u16,
) -> usize {
    const { assert!(HALF.is_multiple_of(32)) };
    // SAFETY: forwarded contract.
    unsafe {
        fill_with_nnz(HALF, out, nnz_out, base_chunk, |j| {
            ewm_block::<127, 7>(half, j)
        })
    }
}

/// Panic unless `half` is a whole perspective and every row lies inside `weights`, which is
/// all [`txd_block`] relies on.
#[cfg(feature = "sfnn_txd")]
#[inline(always)]
fn check_txd(half: &[i16], weights: &[i8], rows: &[u32]) {
    use crate::threat_txd::{HALF_WIDTH, THREAT_WIDTH};
    const { assert!(HALF.is_multiple_of(32) && HALF_WIDTH.is_multiple_of(16)) };
    const { assert!(THREAT_WIDTH == 2 * HALF_WIDTH) };
    assert_eq!(half.len(), HIDDEN_SIZE);
    let n = weights.len() / THREAT_WIDTH;
    assert!(
        rows.iter().all(|&r| (r as usize) < n),
        "a threat row is out of range"
    );
}

/// [`ewm_block`] for Rijin's shape: the doubled threat rows are added onto the first
/// `HALF_WIDTH` lanes of each half before the clamp.
///
/// # Safety
/// The arguments passed [`check_txd`], and `j + 16 <= HALF`.
#[cfg(feature = "sfnn_txd")]
#[inline(always)]
unsafe fn txd_block(half: *const i16, weights: *const i8, rows: &[u32], j: usize) -> v128 {
    use crate::threat_txd::{HALF_WIDTH, THREAT_WIDTH};
    // SAFETY: the caller upholds this function's `# Safety` contract.
    unsafe {
        if j >= HALF_WIDTH || rows.is_empty() {
            return ewm_block::<EWM_CLAMP, EWM_SHIFT>(half, j);
        }
        let mut sums = [i16x8_splat(0); 4];
        for &r in rows {
            let row = weights.add(r as usize * THREAT_WIDTH + j);
            let lo = v128_load(row.cast::<v128>());
            let hi = v128_load(row.add(HALF_WIDTH).cast::<v128>());
            sums[0] = i16x8_add(sums[0], i16x8_extend_low_i8x16(lo));
            sums[1] = i16x8_add(sums[1], i16x8_extend_high_i8x16(lo));
            sums[2] = i16x8_add(sums[2], i16x8_extend_low_i8x16(hi));
            sums[3] = i16x8_add(sums[3], i16x8_extend_high_i8x16(hi));
        }
        let lane = |i: usize, sum: v128| {
            i16x8_add(v128_load(half.add(i).cast::<v128>()), i16x8_shl(sum, 1))
        };
        u8x16_narrow_i16x8(
            mul_shift::<EWM_CLAMP, EWM_SHIFT>(lane(j, sums[0]), lane(HALF + j, sums[2])),
            mul_shift::<EWM_CLAMP, EWM_SHIFT>(lane(j + 8, sums[1]), lane(HALF + j + 8, sums[3])),
        )
    }
}

/// Rijin's element-wise multiply with the threat rows fused in (no intermediate
/// `HIDDEN_SIZE` copy).
#[cfg(feature = "sfnn_txd")]
#[inline]
pub fn ewm_one_perspective_txd(half: &[i16], weights: &[i8], rows: &[u32], out: &mut [u8]) {
    check_txd(half, weights, rows);
    assert_eq!(out.len(), HALF);
    let (h, w) = (half.as_ptr(), weights.as_ptr());
    // SAFETY: the inputs were just checked, and `out` is `HALF` long.
    unsafe { fill(HALF, out.as_mut_ptr(), |j| txd_block(h, w, rows, j)) }
}

/// [`ewm_one_perspective_txd`] fused with the non-zero chunk scan.
///
/// # Safety
/// `out` is writable for `HIDDEN_SIZE / 2` bytes and `nnz_out` for `HIDDEN_SIZE / 8` `u16`s.
#[cfg(feature = "sfnn_txd")]
#[inline]
pub unsafe fn ewm_one_perspective_txd_with_nnz_ptr(
    half: &[i16],
    weights: &[i8],
    rows: &[u32],
    out: *mut u8,
    nnz_out: *mut u16,
    base_chunk: u16,
) -> usize {
    check_txd(half, weights, rows);
    let (h, w) = (half.as_ptr(), weights.as_ptr());
    // SAFETY: the inputs were just checked; the output bounds are the caller's.
    unsafe { fill_with_nnz(HALF, out, nnz_out, base_chunk, |j| txd_block(h, w, rows, j)) }
}
