//! WebAssembly SIMD128 (`simd128`) post-FT kernels.
//!
//! Matches [`crate::simd::scalar_post_ft`] bit for bit while exploiting
//! `i32x4_dot_i16x8` and sparse 4-byte chunk skipping on `fc_0`.

use core::arch::wasm32::*;
use std::mem::MaybeUninit;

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
    let in_dims = input.len();
    let out_dims = output.len();
    assert_eq!(biases.len(), out_dims);
    assert_eq!(in_dims % 32, 0);
    assert!(in_dims / 4 <= 1024);
    assert_eq!(out_dims % 8, 0);
    assert!(out_dims <= 64);
    assert_eq!(weights_col.len(), in_dims * out_dims);

    // Find non-zero 4-byte input chunks using 128-bit SIMD equality + bitmask.
    let mut nnz = [MaybeUninit::<u16>::uninit(); 1024];
    let mut count = 0usize;
    let zero = i32x4_splat(0);
    let in_ptr = input.as_ptr();
    let num_chunks16 = in_dims / 16;

    // SAFETY: `in_dims` is a multiple of 32 (so also 16), `count <= in_dims / 4 <= 1024`.
    unsafe {
        for g in 0..num_chunks16 {
            let v = v128_load(in_ptr.add(g * 16).cast::<v128>());
            let eq = i32x4_eq(v, zero);
            let mut mask = (!i32x4_bitmask(eq)) & 0xF;
            let base = (g * 4) as u16;
            while mask != 0 {
                let bit = mask.trailing_zeros() as u16;
                nnz[count].write(base + bit);
                count += 1;
                mask &= mask - 1;
            }
        }
    }

    let nnz_ptr = nnz.as_ptr().cast::<u16>();
    let w_ptr = weights_col.as_ptr();

    // Helper closure-style macro: fold pair-accumulated `acc_lo` (rows 0, 1) and
    // `acc_hi` (rows 2, 3) with `biases[off..off+4]` and store to `output[off..off+4]`.
    macro_rules! finish_4 {
        ($acc_lo:expr, $acc_hi:expr, $off:expr) => {{
            let lo = i32x4_shuffle::<0, 2, 4, 6>($acc_lo, $acc_hi);
            let hi = i32x4_shuffle::<1, 3, 5, 7>($acc_lo, $acc_hi);
            let b = v128_load(biases.as_ptr().add($off).cast::<v128>());
            v128_store(
                output.as_mut_ptr().add($off).cast::<v128>(),
                i32x4_add(i32x4_add(lo, hi), b),
            );
        }};
    }

    // SAFETY: every index in `nnz[0..count]` is `< in_dims / 4`, `weights_col.len() == in_dims * out_dims`,
    // and `biases`/`output` have length `out_dims` (a multiple of 8).
    unsafe {
        if out_dims == 16 {
            let mut a0 = zero;
            let mut a1 = zero;
            let mut a2 = zero;
            let mut a3 = zero;
            let mut a4 = zero;
            let mut a5 = zero;
            let mut a6 = zero;
            let mut a7 = zero;
            for j in 0..count {
                let idx = *nnz_ptr.add(j) as usize;
                let x32 = core::ptr::read_unaligned(in_ptr.add(idx * 4).cast::<i32>());
                let xv = u16x8_extend_low_u8x16(i32x4_splat(x32));
                let col = w_ptr.add(idx * 64);

                let w0 = v128_load(col.cast::<v128>());
                a0 = i32x4_add(a0, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w0), xv));
                a1 = i32x4_add(a1, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w0), xv));

                let w1 = v128_load(col.add(16).cast::<v128>());
                a2 = i32x4_add(a2, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w1), xv));
                a3 = i32x4_add(a3, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w1), xv));

                let w2 = v128_load(col.add(32).cast::<v128>());
                a4 = i32x4_add(a4, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w2), xv));
                a5 = i32x4_add(a5, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w2), xv));

                let w3 = v128_load(col.add(48).cast::<v128>());
                a6 = i32x4_add(a6, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w3), xv));
                a7 = i32x4_add(a7, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w3), xv));
            }
            finish_4!(a0, a1, 0);
            finish_4!(a2, a3, 4);
            finish_4!(a4, a5, 8);
            finish_4!(a6, a7, 12);
            return;
        }

        if out_dims == 8 {
            let mut a0 = zero;
            let mut a1 = zero;
            let mut a2 = zero;
            let mut a3 = zero;
            for j in 0..count {
                let idx = *nnz_ptr.add(j) as usize;
                let x32 = core::ptr::read_unaligned(in_ptr.add(idx * 4).cast::<i32>());
                let xv = u16x8_extend_low_u8x16(i32x4_splat(x32));
                let col = w_ptr.add(idx * 32);

                let w0 = v128_load(col.cast::<v128>());
                a0 = i32x4_add(a0, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w0), xv));
                a1 = i32x4_add(a1, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w0), xv));

                let w1 = v128_load(col.add(16).cast::<v128>());
                a2 = i32x4_add(a2, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w1), xv));
                a3 = i32x4_add(a3, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w1), xv));
            }
            finish_4!(a0, a1, 0);
            finish_4!(a2, a3, 4);
            return;
        }

        // General path (`out_dims == 24, 32, 48, 64`): tile 16 outputs per pass so
        // accumulators stay in registers.
        let col_stride = out_dims * 4;
        let mut base_out = 0usize;
        while base_out + 16 <= out_dims {
            let mut a0 = zero;
            let mut a1 = zero;
            let mut a2 = zero;
            let mut a3 = zero;
            let mut a4 = zero;
            let mut a5 = zero;
            let mut a6 = zero;
            let mut a7 = zero;
            let tile_off = base_out * 4;
            for j in 0..count {
                let idx = *nnz_ptr.add(j) as usize;
                let x32 = core::ptr::read_unaligned(in_ptr.add(idx * 4).cast::<i32>());
                let xv = u16x8_extend_low_u8x16(i32x4_splat(x32));
                let col = w_ptr.add(idx * col_stride + tile_off);

                let w0 = v128_load(col.cast::<v128>());
                a0 = i32x4_add(a0, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w0), xv));
                a1 = i32x4_add(a1, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w0), xv));

                let w1 = v128_load(col.add(16).cast::<v128>());
                a2 = i32x4_add(a2, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w1), xv));
                a3 = i32x4_add(a3, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w1), xv));

                let w2 = v128_load(col.add(32).cast::<v128>());
                a4 = i32x4_add(a4, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w2), xv));
                a5 = i32x4_add(a5, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w2), xv));

                let w3 = v128_load(col.add(48).cast::<v128>());
                a6 = i32x4_add(a6, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w3), xv));
                a7 = i32x4_add(a7, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w3), xv));
            }
            finish_4!(a0, a1, base_out);
            finish_4!(a2, a3, base_out + 4);
            finish_4!(a4, a5, base_out + 8);
            finish_4!(a6, a7, base_out + 12);
            base_out += 16;
        }
        if base_out < out_dims {
            let mut a0 = zero;
            let mut a1 = zero;
            let mut a2 = zero;
            let mut a3 = zero;
            let tile_off = base_out * 4;
            for j in 0..count {
                let idx = *nnz_ptr.add(j) as usize;
                let x32 = core::ptr::read_unaligned(in_ptr.add(idx * 4).cast::<i32>());
                let xv = u16x8_extend_low_u8x16(i32x4_splat(x32));
                let col = w_ptr.add(idx * col_stride + tile_off);

                let w0 = v128_load(col.cast::<v128>());
                a0 = i32x4_add(a0, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w0), xv));
                a1 = i32x4_add(a1, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w0), xv));

                let w1 = v128_load(col.add(16).cast::<v128>());
                a2 = i32x4_add(a2, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w1), xv));
                a3 = i32x4_add(a3, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w1), xv));
            }
            finish_4!(a0, a1, base_out);
            finish_4!(a2, a3, base_out + 4);
        }
    }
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

    if !in_dims.is_multiple_of(16) {
        scalar_post_ft::affine_u7(output, biases, weights, input, in_dims, padded_in);
        return;
    }

    let zero = i32x4_splat(0);
    let in_ptr = input.as_ptr();
    let w_ptr = weights.as_ptr();
    let chunks = in_dims / 16;

    // SAFETY: `in_dims == chunks * 16 <= padded_in`, `input.len() >= in_dims`,
    // `weights.len() == output.len() * padded_in`.
    unsafe {
        for (j, out_slot) in output.iter_mut().enumerate() {
            let row = w_ptr.add(j * padded_in);
            let mut acc = zero;
            for c in 0..chunks {
                let off = c * 16;
                let xv = v128_load(in_ptr.add(off).cast::<v128>());
                let wv = v128_load(row.add(off).cast::<v128>());
                let x_lo = u16x8_extend_low_u8x16(xv);
                let x_hi = u16x8_extend_high_u8x16(xv);
                let w_lo = i16x8_extend_low_i8x16(wv);
                let w_hi = i16x8_extend_high_i8x16(wv);
                acc = i32x4_add(acc, i32x4_dot_i16x8(w_lo, x_lo));
                acc = i32x4_add(acc, i32x4_dot_i16x8(w_hi, x_hi));
            }
            let hi = i32x4_shuffle::<2, 3, 0, 1>(acc, acc);
            let s2 = i32x4_add(acc, hi);
            let s1 = i32x4_add(s2, i32x4_shuffle::<1, 0, 3, 2>(s2, s2));
            *out_slot = biases[j].wrapping_add(i32x4_extract_lane::<0>(s1));
        }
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

/// Clipped ReLU: `output = clamp(input >> 6, 0, 127)`.
#[inline]
pub fn clipped_relu(input: &[i32], output: &mut [u8]) {
    assert_eq!(input.len(), output.len());
    let len = input.len();
    let cap = u8x16_splat(127);
    let mut i = 0usize;
    // SAFETY: `i + 16 <= len` guarantees 16 `i32` reads and 16 `u8` writes.
    unsafe {
        let in_ptr = input.as_ptr();
        let out_ptr = output.as_mut_ptr();
        while i + 16 <= len {
            let v0 = i32x4_shr(v128_load(in_ptr.add(i).cast::<v128>()), WEIGHT_SCALE_BITS);
            let v1 = i32x4_shr(
                v128_load(in_ptr.add(i + 4).cast::<v128>()),
                WEIGHT_SCALE_BITS,
            );
            let v2 = i32x4_shr(
                v128_load(in_ptr.add(i + 8).cast::<v128>()),
                WEIGHT_SCALE_BITS,
            );
            let v3 = i32x4_shr(
                v128_load(in_ptr.add(i + 12).cast::<v128>()),
                WEIGHT_SCALE_BITS,
            );
            let p0 = i16x8_narrow_i32x4(v0, v1);
            let p1 = i16x8_narrow_i32x4(v2, v3);
            let bytes = u8x16_min(u8x16_narrow_i16x8(p0, p1), cap);
            v128_store(out_ptr.add(i).cast::<v128>(), bytes);
            i += 16;
        }
    }
    if i < len {
        scalar_post_ft::clipped_relu(&input[i..], &mut output[i..]);
    }
}

/// Pairwise element-wise multiply for one perspective (`[0, 254]`, `>> 9`).
#[inline]
pub fn ewm_one_perspective(half: &[i16], out: &mut [u8]) {
    const HALF: usize = HIDDEN_SIZE / 2;
    assert_eq!(half.len(), HIDDEN_SIZE);
    assert_eq!(out.len(), HALF);
    let zero = i16x8_splat(0);
    let max_v = i16x8_splat(EWM_CLAMP);
    let mut j = 0usize;
    // SAFETY: `j + 16 <= HALF` guarantees both halves and `out` are in bounds.
    unsafe {
        let lo_ptr = half.as_ptr();
        let hi_ptr = half.as_ptr().add(HALF);
        let out_ptr = out.as_mut_ptr();
        while j + 16 <= HALF {
            let a0 = i16x8_min(
                i16x8_max(v128_load(lo_ptr.add(j).cast::<v128>()), zero),
                max_v,
            );
            let b0 = i16x8_min(
                i16x8_max(v128_load(hi_ptr.add(j).cast::<v128>()), zero),
                max_v,
            );
            let q0 = i16x8_narrow_i32x4(
                u32x4_shr(i32x4_extmul_low_i16x8(a0, b0), EWM_SHIFT),
                u32x4_shr(i32x4_extmul_high_i16x8(a0, b0), EWM_SHIFT),
            );

            let a1 = i16x8_min(
                i16x8_max(v128_load(lo_ptr.add(j + 8).cast::<v128>()), zero),
                max_v,
            );
            let b1 = i16x8_min(
                i16x8_max(v128_load(hi_ptr.add(j + 8).cast::<v128>()), zero),
                max_v,
            );
            let q1 = i16x8_narrow_i32x4(
                u32x4_shr(i32x4_extmul_low_i16x8(a1, b1), EWM_SHIFT),
                u32x4_shr(i32x4_extmul_high_i16x8(a1, b1), EWM_SHIFT),
            );

            v128_store(out_ptr.add(j).cast::<v128>(), u8x16_narrow_i16x8(q0, q1));
            j += 16;
        }
    }
    while j < HALF {
        let s0 = (half[j] as i32).clamp(0, EWM_CLAMP as i32);
        let s1 = (half[j + HALF] as i32).clamp(0, EWM_CLAMP as i32);
        out[j] = ((s0 * s1) >> EWM_SHIFT) as u8;
        j += 1;
    }
}

/// Pairwise element-wise multiply for one perspective at file scale (`[0, 127]`, `>> 7`).
#[cfg(feature = "sfnn_threat")]
#[inline]
pub fn ewm_one_perspective_file_scale(half: &[i16], out: &mut [u8]) {
    const HALF: usize = HIDDEN_SIZE / 2;
    assert_eq!(half.len(), HIDDEN_SIZE);
    assert_eq!(out.len(), HALF);
    let zero = i16x8_splat(0);
    let max_v = i16x8_splat(127);
    let mut j = 0usize;
    // SAFETY: `j + 16 <= HALF` guarantees both halves and `out` are in bounds.
    unsafe {
        let lo_ptr = half.as_ptr();
        let hi_ptr = half.as_ptr().add(HALF);
        let out_ptr = out.as_mut_ptr();
        while j + 16 <= HALF {
            let a0 = i16x8_min(
                i16x8_max(v128_load(lo_ptr.add(j).cast::<v128>()), zero),
                max_v,
            );
            let b0 = i16x8_min(
                i16x8_max(v128_load(hi_ptr.add(j).cast::<v128>()), zero),
                max_v,
            );
            let q0 = i16x8_narrow_i32x4(
                u32x4_shr(i32x4_extmul_low_i16x8(a0, b0), 7),
                u32x4_shr(i32x4_extmul_high_i16x8(a0, b0), 7),
            );

            let a1 = i16x8_min(
                i16x8_max(v128_load(lo_ptr.add(j + 8).cast::<v128>()), zero),
                max_v,
            );
            let b1 = i16x8_min(
                i16x8_max(v128_load(hi_ptr.add(j + 8).cast::<v128>()), zero),
                max_v,
            );
            let q1 = i16x8_narrow_i32x4(
                u32x4_shr(i32x4_extmul_low_i16x8(a1, b1), 7),
                u32x4_shr(i32x4_extmul_high_i16x8(a1, b1), 7),
            );

            v128_store(out_ptr.add(j).cast::<v128>(), u8x16_narrow_i16x8(q0, q1));
            j += 16;
        }
    }
    while j < HALF {
        let s0 = (half[j] as i32).clamp(0, 127);
        let s1 = (half[j + HALF] as i32).clamp(0, 127);
        out[j] = ((s0 * s1) >> 7) as u8;
        j += 1;
    }
}

/// Rijin's element-wise multiply: add threat rows onto `half`, then run SIMD EWM.
#[cfg(feature = "sfnn_txd")]
#[inline]
pub fn ewm_one_perspective_txd(half: &[i16], weights: &[i8], rows: &[u32], out: &mut [u8]) {
    let mut with_threats = [0i16; HIDDEN_SIZE];
    crate::threat_txd::add_rows_scalar(half, weights, rows, &mut with_threats);
    ewm_one_perspective(&with_threats, out);
}
