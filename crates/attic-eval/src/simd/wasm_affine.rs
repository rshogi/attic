#[allow(unused_imports)]
use super::*;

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
