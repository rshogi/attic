//! WebAssembly SIMD128 (`simd128`) post-FT kernels.
//!
//! Matches [`crate::simd::scalar_post_ft`] bit for bit while exploiting
//! `i32x4_dot_i16x8`, branchless LUT-based fused `find_nnz`, and 4-row tiled
//! `affine_u7`.

use core::arch::wasm32::*;
use std::mem::MaybeUninit;

use crate::simd::scalar_post_ft;
use crate::types::HIDDEN_SIZE;

const WEIGHT_SCALE_BITS: u32 = 6;
const SQR_SHIFT: u32 = 19;
const SQR_MAX_ABS: u32 = 8192;
const EWM_CLAMP: i16 = 127 * 2;
const EWM_SHIFT: u32 = 9;

/// Branchless 4-bit mask -> packed `u16` lane offsets (`0..4`) for SIMD `find_nnz`.
#[repr(align(16))]
struct NnzLut([[u16; 4]; 16]);

static NNZ_LUT: NnzLut = NnzLut([
    [0, 0, 0, 0], // 0b0000
    [0, 0, 0, 0], // 0b0001
    [1, 0, 0, 0], // 0b0010
    [0, 1, 0, 0], // 0b0011
    [2, 0, 0, 0], // 0b0100
    [0, 2, 0, 0], // 0b0101
    [1, 2, 0, 0], // 0b0110
    [0, 1, 2, 0], // 0b0111
    [3, 0, 0, 0], // 0b1000
    [0, 3, 0, 0], // 0b1001
    [1, 3, 0, 0], // 0b1010
    [0, 1, 3, 0], // 0b1011
    [2, 3, 0, 0], // 0b1100
    [0, 2, 3, 0], // 0b1101
    [1, 2, 3, 0], // 0b1110
    [0, 1, 2, 3], // 0b1111
]);

/// Emit non-zero 4-byte chunk indices for a 16-byte `v128` vector into `nnz_out`
/// using a branchless 16-entry LUT + 64-bit lane store.
///
/// # Safety
/// `nnz_out` must have at least 4 writable `u16` slots.
#[inline(always)]
unsafe fn emit_nnz_4(bytes: v128, zero: v128, base_v: v128, nnz_out: *mut u16) -> usize {
    unsafe {
        let eq = i32x4_eq(bytes, zero);
        let mask = (!i32x4_bitmask(eq)) & 0xF;
        let lut = v128_load64_zero(NNZ_LUT.0.as_ptr().add(mask as usize).cast::<u64>());
        let idx_v = i16x8_add(base_v, lut);
        v128_store64_lane::<0>(idx_v, nnz_out.cast::<u64>());
        mask.count_ones() as usize
    }
}

/// Sparse-input `fc_0` kernel over column-major `weights_col` (`[in/4][out][4]`)
/// using precomputed non-zero 4-byte chunk indices `nnz`.
///
/// # Safety
/// Every index in `nnz` must be `< input.len() / 4`.
#[inline]
pub unsafe fn affine_u7_sparse_with_nnz(
    output: &mut [i32],
    biases: &[i32],
    weights_col: &[i8],
    input: &[u8],
    nnz: &[u16],
) {
    unsafe {
        let in_dims = input.len();
        let out_dims = output.len();
        debug_assert_eq!(biases.len(), out_dims);
        debug_assert_eq!(in_dims % 32, 0);
        debug_assert_eq!(out_dims % 8, 0);
        debug_assert!(out_dims <= 64);
        debug_assert_eq!(weights_col.len(), in_dims * out_dims);

        let zero = i32x4_splat(0);
        let in_ptr = input.as_ptr();
        let nnz_ptr = nnz.as_ptr();
        let count = nnz.len();
        let w_ptr = weights_col.as_ptr();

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
                let xv =
                    u16x8_extend_low_u8x16(v128_load32_splat(in_ptr.add(idx * 4).cast::<u32>()));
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
            let mut b0 = zero;
            let mut b1 = zero;
            let mut b2 = zero;
            let mut b3 = zero;
            let mut j = 0usize;
            while j + 2 <= count {
                let i0 = *nnz_ptr.add(j) as usize;
                let i1 = *nnz_ptr.add(j + 1) as usize;
                let xv0 =
                    u16x8_extend_low_u8x16(v128_load32_splat(in_ptr.add(i0 * 4).cast::<u32>()));
                let xv1 =
                    u16x8_extend_low_u8x16(v128_load32_splat(in_ptr.add(i1 * 4).cast::<u32>()));
                let c0 = w_ptr.add(i0 * 32);
                let c1 = w_ptr.add(i1 * 32);

                let w00 = v128_load(c0.cast::<v128>());
                let w10 = v128_load(c1.cast::<v128>());
                a0 = i32x4_add(a0, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w00), xv0));
                b0 = i32x4_add(b0, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w10), xv1));
                a1 = i32x4_add(a1, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w00), xv0));
                b1 = i32x4_add(b1, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w10), xv1));

                let w01 = v128_load(c0.add(16).cast::<v128>());
                let w11 = v128_load(c1.add(16).cast::<v128>());
                a2 = i32x4_add(a2, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w01), xv0));
                b2 = i32x4_add(b2, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w11), xv1));
                a3 = i32x4_add(a3, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w01), xv0));
                b3 = i32x4_add(b3, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w11), xv1));
                j += 2;
            }
            a0 = i32x4_add(a0, b0);
            a1 = i32x4_add(a1, b1);
            a2 = i32x4_add(a2, b2);
            a3 = i32x4_add(a3, b3);
            if j < count {
                let idx = *nnz_ptr.add(j) as usize;
                let xv =
                    u16x8_extend_low_u8x16(v128_load32_splat(in_ptr.add(idx * 4).cast::<u32>()));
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

        if out_dims == 32 {
            for pass in 0..2 {
                let base_out = pass * 16;
                let tile_off = base_out * 4;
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
                    let xv = u16x8_extend_low_u8x16(v128_load32_splat(
                        in_ptr.add(idx * 4).cast::<u32>(),
                    ));
                    let col = w_ptr.add(idx * 128 + tile_off);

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
            }
            return;
        }

        // General path (`out_dims == 24, 48, 64`): tile 16 outputs per pass so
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
                let xv =
                    u16x8_extend_low_u8x16(v128_load32_splat(in_ptr.add(idx * 4).cast::<u32>()));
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
                let xv =
                    u16x8_extend_low_u8x16(v128_load32_splat(in_ptr.add(idx * 4).cast::<u32>()));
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

/// Sparse-input `fc_0` kernel over column-major `weights_col` (`[in/4][out][4]`),
/// matching [`scalar_post_ft::affine`] bit for bit for 7-bit inputs (`0..=127`).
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

    let mut nnz = [MaybeUninit::<u16>::uninit(); 1024 + 8];
    let mut count = 0usize;
    let zero = i32x4_splat(0);
    let in_ptr = input.as_ptr();
    let nnz_ptr = nnz.as_mut_ptr().cast::<u16>();
    let num_chunks16 = in_dims / 16;

    // SAFETY: `in_dims` is a multiple of 32, `nnz` has `1024 + 8` slack slots.
    unsafe {
        let mut base_v = i16x8_splat(0);
        let step_v = i16x8_splat(4);
        for g in 0..num_chunks16 {
            let v = v128_load(in_ptr.add(g * 16).cast::<v128>());
            count += emit_nnz_4(v, zero, base_v, nnz_ptr.add(count));
            base_v = i16x8_add(base_v, step_v);
        }
        let nnz_slice = core::slice::from_raw_parts(nnz_ptr, count);
        affine_u7_sparse_with_nnz(output, biases, weights_col, input, nnz_slice);
    }
}

/// Horizontal 4-row reduction of four `i32x4` accumulators + bias add + store.
#[inline(always)]
unsafe fn finish_4_rows(
    a0: v128,
    a1: v128,
    a2: v128,
    a3: v128,
    b_ptr: *const i32,
    out_ptr: *mut i32,
) {
    unsafe {
        let t0 = i32x4_add(
            i32x4_shuffle::<0, 2, 4, 6>(a0, a1),
            i32x4_shuffle::<1, 3, 5, 7>(a0, a1),
        );
        let t1 = i32x4_add(
            i32x4_shuffle::<0, 2, 4, 6>(a2, a3),
            i32x4_shuffle::<1, 3, 5, 7>(a2, a3),
        );
        let sum4 = i32x4_add(
            i32x4_shuffle::<0, 2, 4, 6>(t0, t1),
            i32x4_shuffle::<1, 3, 5, 7>(t0, t1),
        );
        let b = v128_load(b_ptr.cast::<v128>());
        v128_store(out_ptr.cast::<v128>(), i32x4_add(sum4, b));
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

    let out_len = output.len();
    let in_ptr = input.as_ptr();
    let w_ptr = weights.as_ptr();
    let b_ptr = biases.as_ptr();
    let out_ptr = output.as_mut_ptr();
    let chunks = in_dims / 16;

    // Fast path for `in_dims == 16` (`fc_1` in halfkp768 / ka2048 / ka4096):
    // hoist the single 16-byte input load and zero-extensions once outside the
    // output-row loop and tile 4 rows per iteration.
    if chunks == 1 {
        // SAFETY: `in_dims == 16 <= padded_in`, `input.len() >= 16`,
        // `weights.len() == out_len * padded_in`.
        unsafe {
            let xv0 = v128_load(in_ptr.cast::<v128>());
            let x0_lo = u16x8_extend_low_u8x16(xv0);
            let x0_hi = u16x8_extend_high_u8x16(xv0);

            let mut j = 0usize;
            while j + 4 <= out_len {
                let r0 = w_ptr.add(j * padded_in);
                let r1 = r0.add(padded_in);
                let r2 = r1.add(padded_in);
                let r3 = r2.add(padded_in);

                let w0 = v128_load(r0.cast::<v128>());
                let a0 = i32x4_add(
                    i32x4_dot_i16x8(i16x8_extend_low_i8x16(w0), x0_lo),
                    i32x4_dot_i16x8(i16x8_extend_high_i8x16(w0), x0_hi),
                );

                let w1 = v128_load(r1.cast::<v128>());
                let a1 = i32x4_add(
                    i32x4_dot_i16x8(i16x8_extend_low_i8x16(w1), x0_lo),
                    i32x4_dot_i16x8(i16x8_extend_high_i8x16(w1), x0_hi),
                );

                let w2 = v128_load(r2.cast::<v128>());
                let a2 = i32x4_add(
                    i32x4_dot_i16x8(i16x8_extend_low_i8x16(w2), x0_lo),
                    i32x4_dot_i16x8(i16x8_extend_high_i8x16(w2), x0_hi),
                );

                let w3 = v128_load(r3.cast::<v128>());
                let a3 = i32x4_add(
                    i32x4_dot_i16x8(i16x8_extend_low_i8x16(w3), x0_lo),
                    i32x4_dot_i16x8(i16x8_extend_high_i8x16(w3), x0_hi),
                );

                finish_4_rows(a0, a1, a2, a3, b_ptr.add(j), out_ptr.add(j));
                j += 4;
            }
            while j < out_len {
                let row = w_ptr.add(j * padded_in);
                let w0 = v128_load(row.cast::<v128>());
                let acc = i32x4_add(
                    i32x4_dot_i16x8(i16x8_extend_low_i8x16(w0), x0_lo),
                    i32x4_dot_i16x8(i16x8_extend_high_i8x16(w0), x0_hi),
                );
                let hi = i32x4_shuffle::<2, 3, 0, 1>(acc, acc);
                let s2 = i32x4_add(acc, hi);
                let s1 = i32x4_add(s2, i32x4_shuffle::<1, 0, 3, 2>(s2, s2));
                *out_ptr.add(j) = (*b_ptr.add(j)).wrapping_add(i32x4_extract_lane::<0>(s1));
                j += 1;
            }
        }
        return;
    }

    // Fast path for `out_len == 1 && in_dims == 64` (`fc_2` in 64-wide shapes).
    if out_len == 1 && chunks == 4 {
        // SAFETY: `in_dims == 64 <= padded_in`, `input.len() >= 64`, `weights.len() >= 64`.
        unsafe {
            let x0 = v128_load(in_ptr.cast::<v128>());
            let w0 = v128_load(w_ptr.cast::<v128>());
            let x1 = v128_load(in_ptr.add(16).cast::<v128>());
            let w1 = v128_load(w_ptr.add(16).cast::<v128>());
            let x2 = v128_load(in_ptr.add(32).cast::<v128>());
            let w2 = v128_load(w_ptr.add(32).cast::<v128>());
            let x3 = v128_load(in_ptr.add(48).cast::<v128>());
            let w3 = v128_load(w_ptr.add(48).cast::<v128>());

            let a0 = i32x4_add(
                i32x4_dot_i16x8(i16x8_extend_low_i8x16(w0), u16x8_extend_low_u8x16(x0)),
                i32x4_dot_i16x8(i16x8_extend_high_i8x16(w0), u16x8_extend_high_u8x16(x0)),
            );
            let a1 = i32x4_add(
                i32x4_dot_i16x8(i16x8_extend_low_i8x16(w1), u16x8_extend_low_u8x16(x1)),
                i32x4_dot_i16x8(i16x8_extend_high_i8x16(w1), u16x8_extend_high_u8x16(x1)),
            );
            let a2 = i32x4_add(
                i32x4_dot_i16x8(i16x8_extend_low_i8x16(w2), u16x8_extend_low_u8x16(x2)),
                i32x4_dot_i16x8(i16x8_extend_high_i8x16(w2), u16x8_extend_high_u8x16(x2)),
            );
            let a3 = i32x4_add(
                i32x4_dot_i16x8(i16x8_extend_low_i8x16(w3), u16x8_extend_low_u8x16(x3)),
                i32x4_dot_i16x8(i16x8_extend_high_i8x16(w3), u16x8_extend_high_u8x16(x3)),
            );
            let acc = i32x4_add(i32x4_add(a0, a1), i32x4_add(a2, a3));
            let hi = i32x4_shuffle::<2, 3, 0, 1>(acc, acc);
            let s2 = i32x4_add(acc, hi);
            let s1 = i32x4_add(s2, i32x4_shuffle::<1, 0, 3, 2>(s2, s2));
            *out_ptr = (*b_ptr).wrapping_add(i32x4_extract_lane::<0>(s1));
        }
        return;
    }

    // Fast path for `in_dims == 32` (`fc_1` in 30/32-input shapes, `fc_2` in 32-wide shapes):
    // hoist input loads and zero-extensions once outside the output-row loop and
    // tile 4 output rows per iteration.
    if chunks == 2 {
        // SAFETY: `in_dims == 32 <= padded_in`, `input.len() >= 32`,
        // `weights.len() == out_len * padded_in`.
        unsafe {
            let xv0 = v128_load(in_ptr.cast::<v128>());
            let xv1 = v128_load(in_ptr.add(16).cast::<v128>());
            let x0_lo = u16x8_extend_low_u8x16(xv0);
            let x0_hi = u16x8_extend_high_u8x16(xv0);
            let x1_lo = u16x8_extend_low_u8x16(xv1);
            let x1_hi = u16x8_extend_high_u8x16(xv1);

            let mut j = 0usize;
            while j + 4 <= out_len {
                let r0 = w_ptr.add(j * padded_in);
                let r1 = r0.add(padded_in);
                let r2 = r1.add(padded_in);
                let r3 = r2.add(padded_in);

                let w00 = v128_load(r0.cast::<v128>());
                let w01 = v128_load(r0.add(16).cast::<v128>());
                let a0 = i32x4_add(
                    i32x4_add(
                        i32x4_dot_i16x8(i16x8_extend_low_i8x16(w00), x0_lo),
                        i32x4_dot_i16x8(i16x8_extend_high_i8x16(w00), x0_hi),
                    ),
                    i32x4_add(
                        i32x4_dot_i16x8(i16x8_extend_low_i8x16(w01), x1_lo),
                        i32x4_dot_i16x8(i16x8_extend_high_i8x16(w01), x1_hi),
                    ),
                );

                let w10 = v128_load(r1.cast::<v128>());
                let w11 = v128_load(r1.add(16).cast::<v128>());
                let a1 = i32x4_add(
                    i32x4_add(
                        i32x4_dot_i16x8(i16x8_extend_low_i8x16(w10), x0_lo),
                        i32x4_dot_i16x8(i16x8_extend_high_i8x16(w10), x0_hi),
                    ),
                    i32x4_add(
                        i32x4_dot_i16x8(i16x8_extend_low_i8x16(w11), x1_lo),
                        i32x4_dot_i16x8(i16x8_extend_high_i8x16(w11), x1_hi),
                    ),
                );

                let w20 = v128_load(r2.cast::<v128>());
                let w21 = v128_load(r2.add(16).cast::<v128>());
                let a2 = i32x4_add(
                    i32x4_add(
                        i32x4_dot_i16x8(i16x8_extend_low_i8x16(w20), x0_lo),
                        i32x4_dot_i16x8(i16x8_extend_high_i8x16(w20), x0_hi),
                    ),
                    i32x4_add(
                        i32x4_dot_i16x8(i16x8_extend_low_i8x16(w21), x1_lo),
                        i32x4_dot_i16x8(i16x8_extend_high_i8x16(w21), x1_hi),
                    ),
                );

                let w30 = v128_load(r3.cast::<v128>());
                let w31 = v128_load(r3.add(16).cast::<v128>());
                let a3 = i32x4_add(
                    i32x4_add(
                        i32x4_dot_i16x8(i16x8_extend_low_i8x16(w30), x0_lo),
                        i32x4_dot_i16x8(i16x8_extend_high_i8x16(w30), x0_hi),
                    ),
                    i32x4_add(
                        i32x4_dot_i16x8(i16x8_extend_low_i8x16(w31), x1_lo),
                        i32x4_dot_i16x8(i16x8_extend_high_i8x16(w31), x1_hi),
                    ),
                );

                finish_4_rows(a0, a1, a2, a3, b_ptr.add(j), out_ptr.add(j));
                j += 4;
            }
            while j < out_len {
                let row = w_ptr.add(j * padded_in);
                let w0 = v128_load(row.cast::<v128>());
                let w1 = v128_load(row.add(16).cast::<v128>());
                let acc = i32x4_add(
                    i32x4_add(
                        i32x4_dot_i16x8(i16x8_extend_low_i8x16(w0), x0_lo),
                        i32x4_dot_i16x8(i16x8_extend_high_i8x16(w0), x0_hi),
                    ),
                    i32x4_add(
                        i32x4_dot_i16x8(i16x8_extend_low_i8x16(w1), x1_lo),
                        i32x4_dot_i16x8(i16x8_extend_high_i8x16(w1), x1_hi),
                    ),
                );
                let hi = i32x4_shuffle::<2, 3, 0, 1>(acc, acc);
                let s2 = i32x4_add(acc, hi);
                let s1 = i32x4_add(s2, i32x4_shuffle::<1, 0, 3, 2>(s2, s2));
                *out_ptr.add(j) = (*b_ptr.add(j)).wrapping_add(i32x4_extract_lane::<0>(s1));
                j += 1;
            }
        }
        return;
    }

    let zero = i32x4_splat(0);

    // SAFETY: `in_dims == chunks * 16 <= padded_in`, `input.len() >= in_dims`,
    // `weights.len() == out_len * padded_in`.
    unsafe {
        let mut j = 0usize;
        while j + 4 <= out_len {
            let r0 = w_ptr.add(j * padded_in);
            let r1 = r0.add(padded_in);
            let r2 = r1.add(padded_in);
            let r3 = r2.add(padded_in);
            let mut a0 = zero;
            let mut a1 = zero;
            let mut a2 = zero;
            let mut a3 = zero;
            for c in 0..chunks {
                let off = c * 16;
                let xv = v128_load(in_ptr.add(off).cast::<v128>());
                let x_lo = u16x8_extend_low_u8x16(xv);
                let x_hi = u16x8_extend_high_u8x16(xv);

                let w0 = v128_load(r0.add(off).cast::<v128>());
                a0 = i32x4_add(a0, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w0), x_lo));
                a0 = i32x4_add(a0, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w0), x_hi));

                let w1 = v128_load(r1.add(off).cast::<v128>());
                a1 = i32x4_add(a1, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w1), x_lo));
                a1 = i32x4_add(a1, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w1), x_hi));

                let w2 = v128_load(r2.add(off).cast::<v128>());
                a2 = i32x4_add(a2, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w2), x_lo));
                a2 = i32x4_add(a2, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w2), x_hi));

                let w3 = v128_load(r3.add(off).cast::<v128>());
                a3 = i32x4_add(a3, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w3), x_lo));
                a3 = i32x4_add(a3, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w3), x_hi));
            }
            finish_4_rows(a0, a1, a2, a3, b_ptr.add(j), out_ptr.add(j));
            j += 4;
        }
        while j < out_len {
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
            *out_ptr.add(j) = (*b_ptr.add(j)).wrapping_add(i32x4_extract_lane::<0>(s1));
            j += 1;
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
    // SAFETY: bounds checked by `i + 16 <= len` and `i + 8 <= len`.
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
        if i + 8 <= len {
            let v0 = i32x4_shr(v128_load(in_ptr.add(i).cast::<v128>()), WEIGHT_SCALE_BITS);
            let v1 = i32x4_shr(
                v128_load(in_ptr.add(i + 4).cast::<v128>()),
                WEIGHT_SCALE_BITS,
            );
            let p0 = i16x8_narrow_i32x4(v0, v1);
            let bytes = u8x16_min(u8x16_narrow_i16x8(p0, p0), cap);
            v128_store64_lane::<0>(bytes, out_ptr.add(i).cast::<u64>());
            i += 8;
        }
    }
    if i < len {
        scalar_post_ft::clipped_relu(&input[i..], &mut output[i..]);
    }
}

/// Helper: compute `(min(|v|, 8192)^2) >> 19` as `i32x4` in `0..=128`.
#[inline(always)]
fn sqr_shift_i32x4(v: v128, max_abs: v128) -> v128 {
    let a = u32x4_min(i32x4_abs(v), max_abs);
    u32x4_shr(i32x4_mul(a, a), SQR_SHIFT)
}

/// Squared Clipped ReLU: `output = clamp((input as i64)^2 >> 19, 0, 127)`.
#[inline]
pub fn sqr_clipped_relu(input: &[i32], output: &mut [u8]) {
    assert_eq!(input.len(), output.len());
    let len = input.len();
    let max_abs = u32x4_splat(SQR_MAX_ABS);
    let cap = u8x16_splat(127);
    let mut i = 0usize;
    // SAFETY: bounds checked by `i + 16 <= len` and `i + 8 <= len`.
    unsafe {
        let in_ptr = input.as_ptr();
        let out_ptr = output.as_mut_ptr();
        while i + 16 <= len {
            let s0 = sqr_shift_i32x4(v128_load(in_ptr.add(i).cast::<v128>()), max_abs);
            let s1 = sqr_shift_i32x4(v128_load(in_ptr.add(i + 4).cast::<v128>()), max_abs);
            let s2 = sqr_shift_i32x4(v128_load(in_ptr.add(i + 8).cast::<v128>()), max_abs);
            let s3 = sqr_shift_i32x4(v128_load(in_ptr.add(i + 12).cast::<v128>()), max_abs);
            let p0 = i16x8_narrow_i32x4(s0, s1);
            let p1 = i16x8_narrow_i32x4(s2, s3);
            let bytes = u8x16_min(u8x16_narrow_i16x8(p0, p1), cap);
            v128_store(out_ptr.add(i).cast::<v128>(), bytes);
            i += 16;
        }
        if i + 8 <= len {
            let s0 = sqr_shift_i32x4(v128_load(in_ptr.add(i).cast::<v128>()), max_abs);
            let s1 = sqr_shift_i32x4(v128_load(in_ptr.add(i + 4).cast::<v128>()), max_abs);
            let p0 = i16x8_narrow_i32x4(s0, s1);
            let bytes = u8x16_min(u8x16_narrow_i16x8(p0, p0), cap);
            v128_store64_lane::<0>(bytes, out_ptr.add(i).cast::<u64>());
            i += 8;
        }
    }
    if i < len {
        scalar_post_ft::sqr_clipped_relu(&input[i..], &mut output[i..]);
    }
}

/// Fused squared + linear clipped ReLU for SFNN `fc_0 -> fc_1`.
///
/// Writes `sqr_clipped_relu(fc_0_out[..hidden1])` into `fc_1_in[..hidden1]`
/// and `clipped_relu(fc_0_out[..hidden1])` into `fc_1_in[hidden1..2 * hidden1]`,
/// zeroing any trailing padding in `fc_1_in[2 * hidden1..]`.
#[inline]
pub fn sqr_and_clipped_relu_into(fc_0_out: &[i32], fc_1_in: &mut [u8], hidden1: usize) {
    debug_assert!(fc_0_out.len() >= hidden1);
    debug_assert!(fc_1_in.len() >= 2 * hidden1);

    let max_abs = u32x4_splat(SQR_MAX_ABS);
    let cap = u8x16_splat(127);

    if hidden1 == 15 && fc_0_out.len() >= 16 && fc_1_in.len() == 32 {
        // SAFETY: `fc_0_out.len() >= 16` and `fc_1_in.len() == 32`, so storing
        // 16 bytes at offset 0 (`0..16`) and 16 bytes at offset 15 (`15..31`)
        // are both in bounds.
        unsafe {
            let in_ptr = fc_0_out.as_ptr();
            let out_ptr = fc_1_in.as_mut_ptr();
            let v0 = v128_load(in_ptr.cast::<v128>());
            let v1 = v128_load(in_ptr.add(4).cast::<v128>());
            let v2 = v128_load(in_ptr.add(8).cast::<v128>());
            let v3 = v128_load(in_ptr.add(12).cast::<v128>());

            let s0 = sqr_shift_i32x4(v0, max_abs);
            let s1 = sqr_shift_i32x4(v1, max_abs);
            let s2 = sqr_shift_i32x4(v2, max_abs);
            let s3 = sqr_shift_i32x4(v3, max_abs);
            let sqr_bytes = u8x16_min(
                u8x16_narrow_i16x8(i16x8_narrow_i32x4(s0, s1), i16x8_narrow_i32x4(s2, s3)),
                cap,
            );

            let l0 = i32x4_shr(v0, WEIGHT_SCALE_BITS);
            let l1 = i32x4_shr(v1, WEIGHT_SCALE_BITS);
            let l2 = i32x4_shr(v2, WEIGHT_SCALE_BITS);
            let l3 = i32x4_shr(v3, WEIGHT_SCALE_BITS);
            let lin_bytes = u8x16_min(
                u8x16_narrow_i16x8(i16x8_narrow_i32x4(l0, l1), i16x8_narrow_i32x4(l2, l3)),
                cap,
            );

            v128_store(out_ptr.cast::<v128>(), sqr_bytes);
            v128_store(out_ptr.add(15).cast::<v128>(), lin_bytes);
            *out_ptr.add(30) = 0;
            *out_ptr.add(31) = 0;
        }
        return;
    }

    if hidden1 == 8 && fc_0_out.len() >= 8 && fc_1_in.len() >= 16 {
        // SAFETY: `fc_0_out.len() >= 8` and `fc_1_in.len() >= 16`.
        unsafe {
            let in_ptr = fc_0_out.as_ptr();
            let out_ptr = fc_1_in.as_mut_ptr();
            let v0 = v128_load(in_ptr.cast::<v128>());
            let v1 = v128_load(in_ptr.add(4).cast::<v128>());

            let s0 = sqr_shift_i32x4(v0, max_abs);
            let s1 = sqr_shift_i32x4(v1, max_abs);
            let sqr_p = i16x8_narrow_i32x4(s0, s1);

            let l0 = i32x4_shr(v0, WEIGHT_SCALE_BITS);
            let l1 = i32x4_shr(v1, WEIGHT_SCALE_BITS);
            let lin_p = i16x8_narrow_i32x4(l0, l1);

            let both = u8x16_min(u8x16_narrow_i16x8(sqr_p, lin_p), cap);
            v128_store(out_ptr.cast::<v128>(), both);
        }
        return;
    }

    sqr_clipped_relu(&fc_0_out[..hidden1], &mut fc_1_in[..hidden1]);
    clipped_relu(&fc_0_out[..hidden1], &mut fc_1_in[hidden1..2 * hidden1]);
}

/// Standard NNUE output transform: clip `i16` accumulator to `[0, 127]` `u8`.
#[inline]
pub fn clip_i16_to_u7(half: &[i16], out: &mut [u8]) {
    assert_eq!(half.len(), out.len());
    let len = half.len();
    let cap = u8x16_splat(127);
    let mut j = 0usize;
    // SAFETY: `j + 16 <= len` guarantees 16 `i16` reads and 16 `u8` writes.
    unsafe {
        let in_ptr = half.as_ptr();
        let out_ptr = out.as_mut_ptr();
        while j + 16 <= len {
            let v0 = v128_load(in_ptr.add(j).cast::<v128>());
            let v1 = v128_load(in_ptr.add(j + 8).cast::<v128>());
            let bytes = u8x16_min(u8x16_narrow_i16x8(v0, v1), cap);
            v128_store(out_ptr.add(j).cast::<v128>(), bytes);
            j += 16;
        }
    }
    while j < len {
        out[j] = half[j].clamp(0, 127) as u8;
        j += 1;
    }
}

/// Fused standard NNUE `clip_i16_to_u7` + branchless `find_nnz` for one perspective.
///
/// # Safety
/// - `half_ptr` must be valid for `HIDDEN_SIZE` `i16` reads.
/// - `out_ptr` must be valid for `HIDDEN_SIZE` `u8` writes.
/// - `nnz_out` must be valid for `HIDDEN_SIZE / 4 + 4` `u16` writes.
#[inline]
pub unsafe fn clip_i16_to_u7_with_nnz_ptr(
    half_ptr: *const i16,
    out_ptr: *mut u8,
    nnz_out: *mut u16,
    base_chunk: u16,
) -> usize {
    unsafe {
        const { assert!(HIDDEN_SIZE.is_multiple_of(16)) };
        let cap = u8x16_splat(127);
        let zero = i32x4_splat(0);
        let step_v = i16x8_splat(4);
        let mut base_v = i16x8_splat(base_chunk as i16);
        let mut count = 0usize;
        let mut j = 0usize;
        while j < HIDDEN_SIZE {
            let v0 = v128_load(half_ptr.add(j).cast::<v128>());
            let v1 = v128_load(half_ptr.add(j + 8).cast::<v128>());
            let bytes = u8x16_min(u8x16_narrow_i16x8(v0, v1), cap);
            v128_store(out_ptr.add(j).cast::<v128>(), bytes);
            count += emit_nnz_4(bytes, zero, base_v, nnz_out.add(count));
            base_v = i16x8_add(base_v, step_v);
            j += 16;
        }
        count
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
            let q0 = u16x8_shr(i16x8_mul(a0, b0), EWM_SHIFT);

            let a1 = i16x8_min(
                i16x8_max(v128_load(lo_ptr.add(j + 8).cast::<v128>()), zero),
                max_v,
            );
            let b1 = i16x8_min(
                i16x8_max(v128_load(hi_ptr.add(j + 8).cast::<v128>()), zero),
                max_v,
            );
            let q1 = u16x8_shr(i16x8_mul(a1, b1), EWM_SHIFT);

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

/// Fused pairwise element-wise multiply + branchless `find_nnz` for one perspective.
///
/// # Safety
/// - `half_ptr` must be valid for `HIDDEN_SIZE` `i16` reads.
/// - `out_ptr` must be valid for `HIDDEN_SIZE / 2` `u8` writes.
/// - `nnz_out` must be valid for `HIDDEN_SIZE / 8 + 4` `u16` writes.
#[inline]
pub unsafe fn ewm_one_perspective_with_nnz_ptr(
    half_ptr: *const i16,
    out_ptr: *mut u8,
    nnz_out: *mut u16,
    base_chunk: u16,
) -> usize {
    unsafe {
        const HALF: usize = HIDDEN_SIZE / 2;
        const { assert!(HALF.is_multiple_of(16)) };
        let zero = i16x8_splat(0);
        let max_v = i16x8_splat(EWM_CLAMP);
        let step_v = i16x8_splat(4);
        let mut base_v = i16x8_splat(base_chunk as i16);
        let mut count = 0usize;
        let lo_ptr = half_ptr;
        let hi_ptr = half_ptr.add(HALF);
        let mut j = 0usize;
        while j < HALF {
            let a0 = i16x8_min(
                i16x8_max(v128_load(lo_ptr.add(j).cast::<v128>()), zero),
                max_v,
            );
            let b0 = i16x8_min(
                i16x8_max(v128_load(hi_ptr.add(j).cast::<v128>()), zero),
                max_v,
            );
            let q0 = u16x8_shr(i16x8_mul(a0, b0), EWM_SHIFT);

            let a1 = i16x8_min(
                i16x8_max(v128_load(lo_ptr.add(j + 8).cast::<v128>()), zero),
                max_v,
            );
            let b1 = i16x8_min(
                i16x8_max(v128_load(hi_ptr.add(j + 8).cast::<v128>()), zero),
                max_v,
            );
            let q1 = u16x8_shr(i16x8_mul(a1, b1), EWM_SHIFT);

            let bytes = u8x16_narrow_i16x8(q0, q1);
            v128_store(out_ptr.add(j).cast::<v128>(), bytes);
            count += emit_nnz_4(bytes, zero, base_v, nnz_out.add(count));
            base_v = i16x8_add(base_v, step_v);
            j += 16;
        }
        count
    }
}

/// Pairwise element-wise multiply for one perspective at file scale (`[0, 127]`, `>> 7`).
///
/// Since `0 <= a, b <= 127`, `a * b <= 16_129` fits in signed `i16`, so
/// `u16x8_shr(i16x8_mul(a, b), 7)` is exact with no widening to `i32`.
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
            let q0 = u16x8_shr(i16x8_mul(a0, b0), 7);

            let a1 = i16x8_min(
                i16x8_max(v128_load(lo_ptr.add(j + 8).cast::<v128>()), zero),
                max_v,
            );
            let b1 = i16x8_min(
                i16x8_max(v128_load(hi_ptr.add(j + 8).cast::<v128>()), zero),
                max_v,
            );
            let q1 = u16x8_shr(i16x8_mul(a1, b1), 7);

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

/// [`ewm_one_perspective_file_scale`] fused with branchless SIMD `find_nnz`
/// over 4-byte chunks of `out`.
///
/// # Safety
/// `half_ptr` must be readable for `HIDDEN_SIZE` `i16`, `out_ptr` writable for
/// `HIDDEN_SIZE / 2` bytes, and `nnz_out` writable for at least
/// `HIDDEN_SIZE / 8 + 8` `u16` elements.
#[cfg(feature = "sfnn_threat")]
#[inline]
pub unsafe fn ewm_one_perspective_file_scale_with_nnz_ptr(
    half_ptr: *const i16,
    out_ptr: *mut u8,
    nnz_out: *mut u16,
    base_chunk: u16,
) -> usize {
    unsafe {
        const HALF: usize = HIDDEN_SIZE / 2;
        const { assert!(HALF.is_multiple_of(16)) };
        let zero = i16x8_splat(0);
        let max_v = i16x8_splat(127);
        let step_v = i16x8_splat(4);
        let mut base_v = i16x8_splat(base_chunk as i16);
        let mut count = 0usize;
        let lo_ptr = half_ptr;
        let hi_ptr = half_ptr.add(HALF);
        let mut j = 0usize;
        while j < HALF {
            let a0 = i16x8_min(
                i16x8_max(v128_load(lo_ptr.add(j).cast::<v128>()), zero),
                max_v,
            );
            let b0 = i16x8_min(
                i16x8_max(v128_load(hi_ptr.add(j).cast::<v128>()), zero),
                max_v,
            );
            let q0 = u16x8_shr(i16x8_mul(a0, b0), 7);

            let a1 = i16x8_min(
                i16x8_max(v128_load(lo_ptr.add(j + 8).cast::<v128>()), zero),
                max_v,
            );
            let b1 = i16x8_min(
                i16x8_max(v128_load(hi_ptr.add(j + 8).cast::<v128>()), zero),
                max_v,
            );
            let q1 = u16x8_shr(i16x8_mul(a1, b1), 7);

            let bytes = u8x16_narrow_i16x8(q0, q1);
            v128_store(out_ptr.add(j).cast::<v128>(), bytes);
            count += emit_nnz_4(bytes, zero, base_v, nnz_out.add(count));
            base_v = i16x8_add(base_v, step_v);
            j += 16;
        }
        count
    }
}

/// Rijin's element-wise multiply: add threat rows onto `half`, then run SIMD EWM.
/// Rijin's element-wise multiply with threat rows fused in via SIMD128
/// (no intermediate `HIDDEN_SIZE` copy).
#[cfg(feature = "sfnn_txd")]
#[inline]
pub fn ewm_one_perspective_txd(half: &[i16], weights: &[i8], rows: &[u32], out: &mut [u8]) {
    use crate::threat_txd::{HALF_WIDTH, THREAT_WIDTH};
    const HALF: usize = HIDDEN_SIZE / 2;
    const { assert!(HALF.is_multiple_of(16) && HALF_WIDTH.is_multiple_of(16)) };
    const THREAT_CHUNKS: usize = HALF_WIDTH / 16;
    debug_assert_eq!(half.len(), HIDDEN_SIZE);
    debug_assert_eq!(out.len(), HALF);
    debug_assert!(
        rows.iter()
            .all(|&r| (r as usize) < weights.len() / THREAT_WIDTH)
    );

    let zero = i16x8_splat(0);
    let max_v = i16x8_splat(EWM_CLAMP);
    let hp = half.as_ptr();
    let wp = weights.as_ptr();
    let op = out.as_mut_ptr();
    let chunks = HALF / 16;
    unsafe {
        for chunk in 0..chunks {
            let off = chunk * 16;
            let mut a0 = v128_load(hp.add(off).cast::<v128>());
            let mut a1 = v128_load(hp.add(off + 8).cast::<v128>());
            let mut b0 = v128_load(hp.add(HALF + off).cast::<v128>());
            let mut b1 = v128_load(hp.add(HALF + off + 8).cast::<v128>());

            if chunk < THREAT_CHUNKS && !rows.is_empty() {
                let mut s0a = zero;
                let mut s0b = zero;
                let mut s1a = zero;
                let mut s1b = zero;
                for &r in rows {
                    let ra = wp.add(r as usize * THREAT_WIDTH + off);
                    let v0 = v128_load(ra.cast::<v128>());
                    s0a = i16x8_add(s0a, i16x8_extend_low_i8x16(v0));
                    s0b = i16x8_add(s0b, i16x8_extend_high_i8x16(v0));
                    let v1 = v128_load(ra.add(HALF_WIDTH).cast::<v128>());
                    s1a = i16x8_add(s1a, i16x8_extend_low_i8x16(v1));
                    s1b = i16x8_add(s1b, i16x8_extend_high_i8x16(v1));
                }
                a0 = i16x8_add(a0, i16x8_shl(s0a, 1));
                a1 = i16x8_add(a1, i16x8_shl(s0b, 1));
                b0 = i16x8_add(b0, i16x8_shl(s1a, 1));
                b1 = i16x8_add(b1, i16x8_shl(s1b, 1));
            }

            let c0a = i16x8_min(i16x8_max(a0, zero), max_v);
            let c0b = i16x8_min(i16x8_max(b0, zero), max_v);
            let q0 = i16x8_narrow_i32x4(
                u32x4_shr(i32x4_extmul_low_i16x8(c0a, c0b), EWM_SHIFT),
                u32x4_shr(i32x4_extmul_high_i16x8(c0a, c0b), EWM_SHIFT),
            );
            let c1a = i16x8_min(i16x8_max(a1, zero), max_v);
            let c1b = i16x8_min(i16x8_max(b1, zero), max_v);
            let q1 = i16x8_narrow_i32x4(
                u32x4_shr(i32x4_extmul_low_i16x8(c1a, c1b), EWM_SHIFT),
                u32x4_shr(i32x4_extmul_high_i16x8(c1a, c1b), EWM_SHIFT),
            );
            v128_store(op.add(off).cast::<v128>(), u8x16_narrow_i16x8(q0, q1));
        }
    }
}

/// Fused [`ewm_one_perspective_txd`] + branchless 4-chunk NNZ scan writing
/// directly to an uninitialized `out_ptr` and `nnz_out` (with +8 slack).
///
/// # Safety
/// `out_ptr` must be valid for `HIDDEN_SIZE / 2` bytes and `nnz_out` must have
/// at least `(HIDDEN_SIZE / 2) / 4 + 8` `u16` slots.
#[cfg(feature = "sfnn_txd")]
#[inline]
pub unsafe fn ewm_one_perspective_txd_with_nnz_ptr(
    half: &[i16],
    weights: &[i8],
    rows: &[u32],
    out_ptr: *mut u8,
    nnz_out: *mut u16,
    base_chunk: u16,
) -> usize {
    use crate::threat_txd::{HALF_WIDTH, THREAT_WIDTH};
    const HALF: usize = HIDDEN_SIZE / 2;
    const { assert!(HALF.is_multiple_of(16) && HALF_WIDTH.is_multiple_of(16)) };
    const THREAT_CHUNKS: usize = HALF_WIDTH / 16;
    debug_assert_eq!(half.len(), HIDDEN_SIZE);
    debug_assert!(
        rows.iter()
            .all(|&r| (r as usize) < weights.len() / THREAT_WIDTH)
    );

    let zero = i16x8_splat(0);
    let max_v = i16x8_splat(EWM_CLAMP);
    let step_v = i16x8_splat(4);
    let mut base_v = i16x8_splat(base_chunk as i16);
    let mut count = 0usize;
    let hp = half.as_ptr();
    let wp = weights.as_ptr();
    let chunks = HALF / 16;
    unsafe {
        for chunk in 0..chunks {
            let off = chunk * 16;
            let mut a0 = v128_load(hp.add(off).cast::<v128>());
            let mut a1 = v128_load(hp.add(off + 8).cast::<v128>());
            let mut b0 = v128_load(hp.add(HALF + off).cast::<v128>());
            let mut b1 = v128_load(hp.add(HALF + off + 8).cast::<v128>());

            if chunk < THREAT_CHUNKS && !rows.is_empty() {
                let mut s0a = zero;
                let mut s0b = zero;
                let mut s1a = zero;
                let mut s1b = zero;
                for &r in rows {
                    let ra = wp.add(r as usize * THREAT_WIDTH + off);
                    let v0 = v128_load(ra.cast::<v128>());
                    s0a = i16x8_add(s0a, i16x8_extend_low_i8x16(v0));
                    s0b = i16x8_add(s0b, i16x8_extend_high_i8x16(v0));
                    let v1 = v128_load(ra.add(HALF_WIDTH).cast::<v128>());
                    s1a = i16x8_add(s1a, i16x8_extend_low_i8x16(v1));
                    s1b = i16x8_add(s1b, i16x8_extend_high_i8x16(v1));
                }
                a0 = i16x8_add(a0, i16x8_shl(s0a, 1));
                a1 = i16x8_add(a1, i16x8_shl(s0b, 1));
                b0 = i16x8_add(b0, i16x8_shl(s1a, 1));
                b1 = i16x8_add(b1, i16x8_shl(s1b, 1));
            }

            let c0a = i16x8_min(i16x8_max(a0, zero), max_v);
            let c0b = i16x8_min(i16x8_max(b0, zero), max_v);
            let q0 = i16x8_narrow_i32x4(
                u32x4_shr(i32x4_extmul_low_i16x8(c0a, c0b), EWM_SHIFT),
                u32x4_shr(i32x4_extmul_high_i16x8(c0a, c0b), EWM_SHIFT),
            );
            let c1a = i16x8_min(i16x8_max(a1, zero), max_v);
            let c1b = i16x8_min(i16x8_max(b1, zero), max_v);
            let q1 = i16x8_narrow_i32x4(
                u32x4_shr(i32x4_extmul_low_i16x8(c1a, c1b), EWM_SHIFT),
                u32x4_shr(i32x4_extmul_high_i16x8(c1a, c1b), EWM_SHIFT),
            );
            let bytes = u8x16_narrow_i16x8(q0, q1);
            v128_store(out_ptr.add(off).cast::<v128>(), bytes);
            count += emit_nnz_4(bytes, zero, base_v, nnz_out.add(count));
            base_v = i16x8_add(base_v, step_v);
        }
    }
    count
}
