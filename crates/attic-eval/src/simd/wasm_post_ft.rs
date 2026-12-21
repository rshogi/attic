//! WebAssembly SIMD128 (`simd128`) post-FT kernels.
//!
//! Matches [`crate::simd::scalar_post_ft`] bit for bit while exploiting
//! `i32x4_dot_i16x8` and sparse 4-byte chunk skipping on `fc_0`.

use core::arch::wasm32::*;

mod dense;
mod pairs;
mod sparse;

use crate::simd::scalar_post_ft;
use crate::types::HIDDEN_SIZE;

const WEIGHT_SCALE_BITS: u32 = 6;
const EWM_CLAMP: i16 = 127 * 2;
const EWM_SHIFT: u32 = 9;

/// Sparse-input `fc_0` kernel over column-major `weights_col` (`[in/4][out][4]`),
/// matching [`scalar_post_ft::affine`] bit for bit for 7-bit inputs (`0..=127`).
///
/// `input.len()` must be a multiple of 32 (`<= 4096`), `output.len()` a
/// multiple of 8 (`<= 64`), and `weights_col.len() == input.len() * output.len()`.
#[inline]
pub fn affine_u7_sparse(output: &mut [i32], biases: &[i32], weights_col: &[i8], input: &[u8]) {
    sparse::affine_u7_sparse(output, biases, weights_col, input);
}

/// Sparse-input `fc_0` over `i16` inputs and weights packed `[input pair][output][2]`, matching
/// [`scalar_post_ft::affine`] bit for bit for inputs in `0..=127`. See [`pairs`].
///
/// `input.len()` must be a multiple of 16 (`<= 2048`), `output.len()` a multiple of 4, and
/// `weights_pairs.len() == input.len() * output.len()`.
#[inline]
pub fn affine_u7_pairs(output: &mut [i32], biases: &[i32], weights_pairs: &[i16], input: &[i16]) {
    pairs::affine_u7_pairs(output, biases, weights_pairs, input);
}

/// Dense row-major `affine_u7` using WASM SIMD128 `i32x4_dot_i16x8`.
#[inline]
pub fn affine_u7(
    output: &mut [i32],
    biases: &[i32],
    weights: &[i8],
    input: &[u8],
    in_dims: usize,
    padded_in: usize,
) {
    debug_assert_eq!(output.len(), biases.len());
    debug_assert_eq!(weights.len(), output.len() * padded_in);
    debug_assert!(in_dims <= padded_in);
    debug_assert!(input.len() >= in_dims);
    debug_assert!(input[..in_dims].iter().all(|&x| x <= 127));

    if !in_dims.is_multiple_of(16) {
        scalar_post_ft::affine_u7(output, biases, weights, input, in_dims, padded_in);
        return;
    }
    // `dense::affine_u7` reads `in_dims` input bytes and `padded_in` weights per
    // row, and writes `output.len()` lanes; the asserts make that unconditional.
    assert!(input.len() >= in_dims && in_dims <= padded_in);
    assert_eq!(biases.len(), output.len());
    assert_eq!(
        Some(weights.len()),
        output.len().checked_mul(padded_in),
        "weights must be `output.len() * padded_in` long"
    );
    // SAFETY: bounds were just checked and `in_dims` is a multiple of 16.
    unsafe {
        dense::affine_u7(
            output.as_mut_ptr(),
            biases.as_ptr(),
            weights.as_ptr(),
            input.as_ptr(),
            output.len(),
            in_dims,
            padded_in,
        );
    }
}

/// [`affine_u7`] for weights that passed `pair_sums_fit_i16`.
#[inline]
pub fn affine_u7_wide(
    output: &mut [i32],
    biases: &[i32],
    weights: &[i8],
    input: &[u8],
    in_dims: usize,
    padded_in: usize,
) {
    affine_u7(output, biases, weights, input, in_dims, padded_in);
}

/// Narrow 16 `i32` lanes (as four vectors) to bytes clamped to `[0, 127]`.
#[inline(always)]
fn pack16(v0: v128, v1: v128, v2: v128, v3: v128) -> v128 {
    let p0 = i16x8_narrow_i32x4(v0, v1);
    let p1 = i16x8_narrow_i32x4(v2, v3);
    u8x16_min(u8x16_narrow_i16x8(p0, p1), u8x16_splat(127))
}

/// Run `f` over `input` in 16-lane blocks, with the tail handled by overlapping
/// narrower blocks (the kernels are pure per-lane maps, so recomputing a lane is
/// harmless) instead of a scalar loop.
///
/// `f` maps four `i32x4` to sixteen clamped bytes; `scalar` is the same map for
/// the fewer-than-four-lane case.
#[inline(always)]
fn map16(
    input: &[i32],
    output: &mut [u8],
    f: impl Fn(v128, v128, v128, v128) -> v128,
    scalar: impl Fn(i32) -> u8,
) {
    assert_eq!(input.len(), output.len());
    let len = input.len();
    let ip = input.as_ptr();
    let op = output.as_mut_ptr();
    // SAFETY: every load/store below stays inside `[0, len)` of the slices.
    unsafe {
        let load4 = |i: usize| v128_load(ip.add(i).cast::<v128>());
        let block = |i: usize| f(load4(i), load4(i + 4), load4(i + 8), load4(i + 12));
        if len >= 16 {
            let mut i = 0usize;
            while i + 16 <= len {
                v128_store(op.add(i).cast::<v128>(), block(i));
                i += 16;
            }
            if i < len {
                // Overlap the final block with the previous one.
                v128_store(op.add(len - 16).cast::<v128>(), block(len - 16));
            }
        } else if len >= 8 {
            let z = i32x4_splat(0);
            let lo = f(load4(0), load4(4), z, z);
            let hi = f(load4(len - 8), load4(len - 4), z, z);
            v128_store64_lane::<0>(lo, op.cast::<u64>());
            v128_store64_lane::<0>(hi, op.add(len - 8).cast::<u64>());
        } else if len >= 4 {
            let z = i32x4_splat(0);
            let lo = f(load4(0), z, z, z);
            let hi = f(load4(len - 4), z, z, z);
            v128_store32_lane::<0>(lo, op.cast::<u32>());
            v128_store32_lane::<0>(hi, op.add(len - 4).cast::<u32>());
        } else {
            for i in 0..len {
                *op.add(i) = scalar(*ip.add(i));
            }
        }
    }
}

/// Clipped ReLU: `output = clamp(input >> 6, 0, 127)`.
#[inline]
pub fn clipped_relu(input: &[i32], output: &mut [u8]) {
    map16(
        input,
        output,
        |a, b, c, d| {
            pack16(
                i32x4_shr(a, WEIGHT_SCALE_BITS),
                i32x4_shr(b, WEIGHT_SCALE_BITS),
                i32x4_shr(c, WEIGHT_SCALE_BITS),
                i32x4_shr(d, WEIGHT_SCALE_BITS),
            )
        },
        |x| (x >> WEIGHT_SCALE_BITS).clamp(0, 127) as u8,
    );
}

/// Squared clipped ReLU: `output = clamp(input² >> 19, 0, 127)`.
///
/// `|x| >= 8160` already saturates (`8160² >> 19 == 127`), so `|x|` is capped at
/// `16383` (whose square fits `i32`) and the exact `i64` square is not needed.
#[inline]
pub fn sqr_clipped_relu(input: &[i32], output: &mut [u8]) {
    const SQR_SHIFT: u32 = 2 * WEIGHT_SCALE_BITS + 7;
    #[inline(always)]
    fn sq(x: v128) -> v128 {
        // `i32::MIN` has no positive `i32` abs, but as `u32` it is just large.
        let a = u32x4_min(i32x4_abs(x), u32x4_splat(16_383));
        u32x4_shr(i32x4_mul(a, a), SQR_SHIFT)
    }
    map16(
        input,
        output,
        |a, b, c, d| pack16(sq(a), sq(b), sq(c), sq(d)),
        |x| {
            let x = i64::from(x);
            ((x * x) >> SQR_SHIFT).clamp(0, 127) as u8
        },
    );
}

/// Pairwise element-wise multiply for one perspective (`[0, 254]`, `>> 9`).
#[inline]
pub fn ewm_one_perspective(half: &[i16], out: &mut [u8]) {
    ewm_scaled::<{ EWM_CLAMP as u16 }, EWM_SHIFT>(half, out);
}

/// `out[j] = (clamp(half[j], 0, MAX) * clamp(half[j + HALF], 0, MAX)) >> SHIFT`.
///
/// `MAX * MAX < 2^16`, so the product is exact in the low 16 bits of
/// `i16x8_mul` and a logical shift recovers it; no widening multiply is needed.
#[inline(always)]
fn ewm_scaled<const MAX: u16, const SHIFT: u32>(half: &[i16], out: &mut [u8]) {
    const { assert!(MAX as u32 * MAX as u32 <= 0xffff) };
    const HALF: usize = HIDDEN_SIZE / 2;
    assert_eq!(half.len(), HIDDEN_SIZE);
    assert_eq!(out.len(), HALF);
    let zero = i16x8_splat(0);
    let max_v = i16x8_splat(MAX as i16);
    // SAFETY: `j + 16 <= HALF` keeps both halves of `half` and `out` in bounds.
    unsafe {
        let lo_ptr = half.as_ptr();
        let hi_ptr = half.as_ptr().add(HALF);
        let out_ptr = out.as_mut_ptr();
        let mut j = 0usize;
        while j + 16 <= HALF {
            let clamp =
                |p: *const i16| i16x8_min(i16x8_max(v128_load(p.cast::<v128>()), zero), max_v);
            let q0 = u16x8_shr(i16x8_mul(clamp(lo_ptr.add(j)), clamp(hi_ptr.add(j))), SHIFT);
            let q1 = u16x8_shr(
                i16x8_mul(clamp(lo_ptr.add(j + 8)), clamp(hi_ptr.add(j + 8))),
                SHIFT,
            );
            v128_store(out_ptr.add(j).cast::<v128>(), u8x16_narrow_i16x8(q0, q1));
            j += 16;
        }
        while j < HALF {
            let s0 = (*lo_ptr.add(j) as i32).clamp(0, MAX as i32);
            let s1 = (*hi_ptr.add(j) as i32).clamp(0, MAX as i32);
            *out_ptr.add(j) = ((s0 * s1) >> SHIFT) as u8;
            j += 1;
        }
    }
}

/// Pairwise element-wise multiply for one perspective at file scale (`[0, 127]`, `>> 7`).
#[cfg(feature = "sfnn_threat")]
#[inline]
pub fn ewm_one_perspective_file_scale(half: &[i16], out: &mut [u8]) {
    ewm_scaled::<127, 7>(half, out);
}

/// Rijin's element-wise multiply: add threat rows onto `half`, then run SIMD EWM.
#[cfg(feature = "sfnn_txd")]
#[inline]
pub fn ewm_one_perspective_txd(half: &[i16], weights: &[i8], rows: &[u32], out: &mut [u8]) {
    let mut with_threats = [0i16; HIDDEN_SIZE];
    crate::threat_txd::add_rows_scalar(half, weights, rows, &mut with_threats);
    ewm_one_perspective(&with_threats, out);
}

/// Clip each accumulator lane to a byte: `out[i] = clamp(half[i], 0, 127)`, the
/// standard shapes' output transform. Exact: signed 16-bit saturating narrow to
/// `u8` clamps at `[0, 255]`, and `u8x16_min` caps at 127.
#[inline]
pub fn clamp_i16_to_u7(half: &[i16], out: &mut [u8]) {
    assert_eq!(half.len(), out.len());
    let len = half.len();
    let cap = u8x16_splat(127);
    let mut i = 0usize;
    // SAFETY: `i + 16 <= len` bounds both the two 128-bit loads and the store.
    unsafe {
        let hp = half.as_ptr();
        let op = out.as_mut_ptr();
        while i + 16 <= len {
            let a = v128_load(hp.add(i).cast::<v128>());
            let b = v128_load(hp.add(i + 8).cast::<v128>());
            v128_store(
                op.add(i).cast::<v128>(),
                u8x16_min(u8x16_narrow_i16x8(a, b), cap),
            );
            i += 16;
        }
    }
    for (slot, &v) in out[i..].iter_mut().zip(&half[i..]) {
        *slot = v.clamp(0, 127) as u8;
    }
}

/// `out[i] = clamp(half[i], 0, 127)` as `i16`, the standard shapes' output transform for the
/// pair kernel [`affine_u7_pairs`], which reads `i16` inputs directly.
#[inline]
pub fn clamp_i16_to_u7_i16(half: &[i16], out: &mut [i16]) {
    assert_eq!(half.len(), out.len());
    let len = half.len();
    let zero = i16x8_splat(0);
    let cap = i16x8_splat(127);
    let mut i = 0usize;
    // SAFETY: `i + 8 <= len` bounds the load and the store.
    unsafe {
        let hp = half.as_ptr();
        let op = out.as_mut_ptr();
        while i + 8 <= len {
            let v = v128_load(hp.add(i).cast::<v128>());
            v128_store(op.add(i).cast::<v128>(), i16x8_min(i16x8_max(v, zero), cap));
            i += 8;
        }
    }
    for (slot, &v) in out[i..].iter_mut().zip(&half[i..]) {
        *slot = v.clamp(0, 127);
    }
}
