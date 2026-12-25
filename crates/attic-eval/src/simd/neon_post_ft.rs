//! NEON output-transform and dense-layer kernels, for every `aarch64` CPU, with `sdot` where the
//! CPU has `dotprod`.
//!
//! ## Why each is exact
//!
//! * A saturating narrow followed by a maximum with zero is `clamp(0, 127)`: saturation keeps
//!   the order of values and only moves those already past 127 or below zero. That holds for
//!   the accumulator's `i16` lanes and, after `>> 6`, for every `i32` a layer can produce.
//! * Every byte a dense layer reads is at most 127 (see [`crate::network`]), so it reads the
//!   same as `i8`. `sdot` adds four `i8 x i8` products to an `i32` lane without rounding or
//!   saturating. Without it, two products sum to at least `-2 * 127 * 128 = -32512` and at
//!   most `32258`, inside `i16`, before they are widened.
//! * `i32` sums wrap, as the scalar ones do, so their order does not matter.

use std::arch::aarch64::*;

#[cfg(test)]
use crate::simd::scalar_post_ft;
use crate::types::HIDDEN_SIZE;

mod dense;
#[cfg(test)]
mod tests;

/// Right-shift of a layer's output before the clipped ReLU (`kWeightScaleBits`).
const WEIGHT_SCALE_BITS: i32 = 6;

/// Accumulator lanes the output transform takes at a time: eight 4-byte chunks.
const STEP: usize = 32;
const _: () = assert!(HIDDEN_SIZE.is_multiple_of(STEP));

/// For every 8-bit mask, the positions of its set bits in ascending order, then zeros.
static MASK_POSITIONS: [[u16; 8]; 256] = {
    let mut table = [[0; 8]; 256];
    let mut mask = 0;
    while mask < 256 {
        let (mut bit, mut len) = (0, 0);
        while bit < 8 {
            if mask >> bit & 1 == 1 {
                table[mask][len] = bit;
                len += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    table
};

/// Set bits of every 8-bit mask. A load, where a population count is a trip through a vector
/// register.
static MASK_COUNT: [u8; 256] = {
    let mut table = [0; 256];
    let mut mask = 0;
    while mask < 256 {
        table[mask] = (mask as u8).count_ones() as u8;
        mask += 1;
    }
    table
};

/// Sixteen lanes from `half`, each clamped to `[0, 127]`.
///
/// # Safety
/// `half` must be readable for sixteen lanes.
#[inline(always)]
unsafe fn clamp16(half: *const i16) -> uint8x16_t {
    // SAFETY: the two loads are the sixteen lanes.
    unsafe {
        let narrow = vqmovn_high_s16(vqmovn_s16(vld1q_s16(half)), vld1q_s16(half.add(8)));
        vreinterpretq_u8_s8(vmaxq_s8(narrow, vdupq_n_s8(0)))
    }
}

/// Clamp `HIDDEN_SIZE` accumulator lanes to `[0, 127]` bytes.
#[inline]
pub fn clip_i16_to_u7(half: &[i16], out: &mut [u8]) {
    assert_eq!(half.len(), HIDDEN_SIZE);
    assert_eq!(out.len(), HIDDEN_SIZE);
    for i in (0..HIDDEN_SIZE).step_by(16) {
        // SAFETY: `i + 16 <= HIDDEN_SIZE`, the length of both.
        unsafe { vst1q_u8(out.as_mut_ptr().add(i), clamp16(half.as_ptr().add(i))) };
    }
}

/// [`clip_i16_to_u7`], also listing the output's non-zero 4-byte chunks, numbered from
/// `base_chunk`, at `nnz_out`. Returns how many there are.
///
/// # Safety
/// `half` must be readable for `HIDDEN_SIZE` lanes, `out` writable for as many bytes, and
/// `nnz_out` for `HIDDEN_SIZE / 4` indices: eight are stored for every eight chunks, however
/// many of them count.
#[inline]
pub unsafe fn clip_i16_to_u7_with_nnz_ptr(
    half: *const i16,
    out: *mut u8,
    nnz_out: *mut u16,
    base_chunk: u16,
) -> usize {
    let mut len = 0;
    // SAFETY: `i + STEP <= HIDDEN_SIZE` for the lanes and the bytes. `len` grows by at most
    // eight a step, so step `n` stores its eight indices at or before `8 * n`.
    unsafe {
        let bits = vld1q_u16([1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
        let mut base = vdupq_n_u16(base_chunk);
        for i in (0..HIDDEN_SIZE).step_by(STEP) {
            let (v0, v1) = (clamp16(half.add(i)), clamp16(half.add(i + 16)));
            vst1q_u8(out.add(i), v0);
            vst1q_u8(out.add(i + 16), v1);
            let (c0, c1) = (vreinterpretq_u32_u8(v0), vreinterpretq_u32_u8(v1));
            // One all-ones or all-zeros `u16` per chunk.
            let nonzero = vuzp1q_u16(
                vreinterpretq_u16_u32(vtstq_u32(c0, c0)),
                vreinterpretq_u16_u32(vtstq_u32(c1, c1)),
            );
            let mask = usize::from(vaddvq_u16(vandq_u16(nonzero, bits)) as u8);
            let positions = vld1q_u16(MASK_POSITIONS[mask].as_ptr());
            vst1q_u16(nnz_out.add(len), vaddq_u16(base, positions));
            len += usize::from(MASK_COUNT[mask]);
            base = vaddq_u16(base, vdupq_n_u16(8));
        }
    }
    len
}

/// Eight outputs shifted by [`WEIGHT_SCALE_BITS`] and saturated to `i16`.
///
/// # Safety
/// `input` must be readable for eight values.
#[inline(always)]
unsafe fn shift8(input: *const i32) -> int16x8_t {
    // SAFETY: the two loads are the eight values.
    unsafe {
        let low = vqshrn_n_s32::<WEIGHT_SCALE_BITS>(vld1q_s32(input));
        vqshrn_high_n_s32::<WEIGHT_SCALE_BITS>(low, vld1q_s32(input.add(4)))
    }
}

/// Clipped ReLU: `output = clamp(input >> 6, 0, 127)`.
#[inline]
pub fn clipped_relu(input: &[i32], output: &mut [u8]) {
    assert_eq!(input.len(), output.len());
    let (wide, rest) = input.as_chunks::<16>();
    let (wide_out, rest_out) = output.as_chunks_mut::<16>();
    for (x, y) in wide.iter().zip(wide_out) {
        // SAFETY: `x` is sixteen values and `y` sixteen bytes.
        unsafe {
            let narrow = vqmovn_high_s16(vqmovn_s16(shift8(x.as_ptr())), shift8(x.as_ptr().add(8)));
            let clipped = vmaxq_s8(narrow, vdupq_n_s8(0));
            vst1q_u8(y.as_mut_ptr(), vreinterpretq_u8_s8(clipped));
        }
    }
    let (eight, rest) = rest.as_chunks::<8>();
    let (eight_out, rest_out) = rest_out.as_chunks_mut::<8>();
    for (x, y) in eight.iter().zip(eight_out) {
        // SAFETY: `x` is eight values and `y` eight bytes.
        unsafe {
            let clipped = vmax_s8(vqmovn_s16(shift8(x.as_ptr())), vdup_n_s8(0));
            vst1_u8(y.as_mut_ptr(), vreinterpret_u8_s8(clipped));
        }
    }
    for (x, y) in rest.iter().zip(rest_out) {
        *y = (x >> WEIGHT_SCALE_BITS).clamp(0, 127) as u8;
    }
}

/// Whether the CPU has `sdot`: a constant when the build promises it, else asked of the OS once
/// and cached by `std`.
#[inline(always)]
fn has_dotprod() -> bool {
    std::arch::is_aarch64_feature_detected!("dotprod")
}

/// `output[j] = biases[j] + sum(weights[j][i] * input[i])` over the first `in_dims` of
/// `padded_in` columns, for inputs of at most 127.
#[inline]
pub fn affine_u7(
    output: &mut [i32],
    biases: &[i32],
    weights: &[i8],
    input: &[u8],
    in_dims: usize,
    padded_in: usize,
) {
    debug_assert!(input[..in_dims].iter().all(|&x| x <= 127));
    // SAFETY: NEON is part of every aarch64 target, and `dotprod` is checked.
    unsafe {
        if has_dotprod() {
            dense::sdot::affine(output, biases, weights, input, in_dims, padded_in);
        } else {
            dense::widening::affine(output, biases, weights, input, in_dims, padded_in);
        }
    }
}

/// [`affine_u7`]: there is no wider sum to take when the weights allow it.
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

/// fc_0 over the column-major `weights_col` (`[input chunk][output][4]`) and the listed
/// non-zero 4-byte chunks of `input`, whose bytes are at most 127.
///
/// # Safety
/// Every index in `nnz` must be below `input.len() / 4`.
#[inline]
pub unsafe fn affine_u7_sparse_with_nnz(
    output: &mut [i32],
    biases: &[i32],
    weights_col: &[i8],
    input: &[u8],
    nnz: &[u16],
) {
    // SAFETY: NEON is part of every aarch64 target, and `dotprod` is checked. The caller
    // answers for `nnz`.
    unsafe {
        if has_dotprod() {
            dense::sdot::sparse(output, biases, weights_col, input, nnz);
        } else {
            dense::widening::sparse(output, biases, weights_col, input, nnz);
        }
    }
}

/// fc_0 over the column-major `weights_col` and the whole of `input`, whose bytes are at most
/// 127.
#[inline]
pub fn affine_u7_sparse(output: &mut [i32], biases: &[i32], weights_col: &[i8], input: &[u8]) {
    // SAFETY: NEON is part of every aarch64 target, and `dotprod` is checked.
    unsafe {
        if has_dotprod() {
            dense::sdot::full(output, biases, weights_col, input);
        } else {
            dense::widening::full(output, biases, weights_col, input);
        }
    }
}
