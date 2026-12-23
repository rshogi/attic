//! WebAssembly SIMD128 (`simd128`) post-FT kernels.
//!
//! Matches [`crate::simd::scalar_post_ft`] bit for bit. The affine kernels live in the
//! submodules: [`sparse`] (fc_0 over byte chunks), [`pairs`] (the standard shapes' fc_0 over
//! `i16` pairs) and [`dense`] (fc_1 and fc_2); the accumulator's in [`output_transform`]; the
//! activations are here.

use core::arch::wasm32::*;

mod dense;
mod output_transform;
mod pairs;
mod sparse;

use crate::simd::scalar_post_ft;
pub use output_transform::*;
pub use pairs::affine_u7_pairs;
pub use sparse::{affine_u7_sparse, affine_u7_sparse_with_nnz};

const WEIGHT_SCALE_BITS: u32 = 6;
const SQR_SHIFT: u32 = 2 * WEIGHT_SCALE_BITS + 7;

/// Dense row-major `affine_u7`: `output[j] = biases[j] + Σ weights[j][i] * input[i]` for
/// inputs in `0..=127`.
#[inline]
pub fn affine_u7(
    output: &mut [i32],
    biases: &[i32],
    weights: &[i8],
    input: &[u8],
    in_dims: usize,
    padded_in: usize,
) {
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
    debug_assert!(input[..in_dims].iter().all(|&x| x <= 127));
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

/// Four `i32x4` to sixteen bytes of `clamp(x >> 6, 0, 127)`.
#[inline(always)]
fn relu16(a: v128, b: v128, c: v128, d: v128) -> v128 {
    pack16(
        i32x4_shr(a, WEIGHT_SCALE_BITS),
        i32x4_shr(b, WEIGHT_SCALE_BITS),
        i32x4_shr(c, WEIGHT_SCALE_BITS),
        i32x4_shr(d, WEIGHT_SCALE_BITS),
    )
}

/// Four `i32x4` to sixteen bytes of `clamp(x² >> 19, 0, 127)`.
///
/// `|x| >= 8160` already saturates (`8160² >> 19 == 127`), so `|x|` is capped at
/// `16383` (whose square fits `i32`) and the exact `i64` square is not needed.
#[inline(always)]
fn sqr16(a: v128, b: v128, c: v128, d: v128) -> v128 {
    #[inline(always)]
    fn sq(x: v128) -> v128 {
        // `i32::MIN` has no positive `i32` abs, but as `u32` it is just large.
        let a = u32x4_min(i32x4_abs(x), u32x4_splat(16_383));
        u32x4_shr(i32x4_mul(a, a), SQR_SHIFT)
    }
    pack16(sq(a), sq(b), sq(c), sq(d))
}

/// Clipped ReLU: `output = clamp(input >> 6, 0, 127)`.
#[inline]
pub fn clipped_relu(input: &[i32], output: &mut [u8]) {
    map16(input, output, relu16, |x| {
        (x >> WEIGHT_SCALE_BITS).clamp(0, 127) as u8
    });
}

/// Squared clipped ReLU: `output = clamp(input² >> 19, 0, 127)`.
#[inline]
pub fn sqr_clipped_relu(input: &[i32], output: &mut [u8]) {
    map16(input, output, sqr16, |x| {
        let x = i64::from(x);
        ((x * x) >> SQR_SHIFT).clamp(0, 127) as u8
    });
}

/// Fused squared + linear clipped ReLU for SFNN `fc_0 -> fc_1`.
///
/// Writes `sqr_clipped_relu(fc_0_out[..hidden1])` into `fc_1_in[..hidden1]` and
/// `clipped_relu(fc_0_out[..hidden1])` into `fc_1_in[hidden1..2 * hidden1]`. Bytes past
/// `2 * hidden1` must already be zero, and stay so.
#[inline]
pub fn sqr_and_clipped_relu_into(fc_0_out: &[i32], fc_1_in: &mut [u8], hidden1: usize) {
    // SAFETY (both arms): the guards bound every load and store.
    if hidden1 == 15 && fc_0_out.len() >= 16 && fc_1_in.len() >= 32 {
        unsafe {
            let p = fc_0_out.as_ptr();
            let load = |i: usize| v128_load(p.add(i).cast::<v128>());
            let (a, b, c, d) = (load(0), load(4), load(8), load(12));
            let out = fc_1_in.as_mut_ptr();
            // The sixteenth lane is the shortcut: the linear half overwrites the squared
            // half's copy of it, and its own is cleared.
            v128_store(out.cast::<v128>(), sqr16(a, b, c, d));
            v128_store(out.add(15).cast::<v128>(), relu16(a, b, c, d));
            *out.add(30) = 0;
        }
    } else if hidden1 == 8 && fc_0_out.len() >= 8 && fc_1_in.len() >= 16 {
        unsafe {
            let p = fc_0_out.as_ptr();
            let a = v128_load(p.cast::<v128>());
            let b = v128_load(p.add(4).cast::<v128>());
            let sqr = sqr16(a, b, a, b);
            let lin = relu16(a, b, a, b);
            v128_store(
                fc_1_in.as_mut_ptr().cast::<v128>(),
                i64x2_shuffle::<0, 2>(sqr, lin),
            );
        }
    } else {
        sqr_clipped_relu(&fc_0_out[..hidden1], &mut fc_1_in[..hidden1]);
        clipped_relu(&fc_0_out[..hidden1], &mut fc_1_in[hidden1..2 * hidden1]);
    }
}

#[cfg(test)]
mod tests;
