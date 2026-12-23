//! Dense row-major `affine_u7` for WebAssembly SIMD128.
//!
//! Same exact scaled-by-256 widening as [`super::sparse`]: for a 16-byte weight
//! load, `shl 8` yields `256 * w[even]` and `and 0xff00` yields `256 * w[odd]` as
//! `i16`, multiplied against the unscaled `x[even]` / `x[odd]` (split once per
//! chunk and shared by four rows) with `i32x4_dot_i16x8`. The four lanes of a
//! row are summed *before* the exact `>> 8` unscale, so all sixteen products of a
//! chunk (`16 * 128 * 127 * 256` at most) count against `i32`: a block may span
//! [`BLOCK_CHUNKS`] chunks (512 inputs) and blocks are folded back unscaled.

use core::arch::wasm32::*;

/// 16-byte chunks per block: `32 * 16 * 128 * 127 * 256 < 2^31`.
const BLOCK_CHUNKS: usize = 32;

/// Sum the four lanes of each of `a0..a3` into one vector `[Σa0, Σa1, Σa2, Σa3]`.
#[inline(always)]
fn reduce4(a0: v128, a1: v128, a2: v128, a3: v128) -> v128 {
    let p01 = i32x4_add(
        i32x4_shuffle::<0, 2, 4, 6>(a0, a1),
        i32x4_shuffle::<1, 3, 5, 7>(a0, a1),
    );
    let p23 = i32x4_add(
        i32x4_shuffle::<0, 2, 4, 6>(a2, a3),
        i32x4_shuffle::<1, 3, 5, 7>(a2, a3),
    );
    i32x4_add(
        i32x4_shuffle::<0, 2, 4, 6>(p01, p23),
        i32x4_shuffle::<1, 3, 5, 7>(p01, p23),
    )
}

/// Sum of the four lanes.
#[inline(always)]
fn hsum(a: v128) -> i32 {
    let s2 = i32x4_add(a, i32x4_shuffle::<2, 3, 0, 1>(a, a));
    let s1 = i32x4_add(s2, i32x4_shuffle::<1, 0, 3, 2>(s2, s2));
    i32x4_extract_lane::<0>(s1)
}

/// `acc += dot(256 * w_even, x_even) + dot(256 * w_odd, x_odd)` for one chunk.
#[inline(always)]
fn mac(acc: v128, w: v128, xe: v128, xo: v128, odd_mask: v128) -> v128 {
    let e = i16x8_shl(w, 8);
    let o = v128_and(w, odd_mask);
    i32x4_add(
        acc,
        i32x4_add(i32x4_dot_i16x8(e, xe), i32x4_dot_i16x8(o, xo)),
    )
}

/// Dense kernel for rows of `16 * C` inputs: widens the weights with sign extensions (no
/// scaling, so no blocking). The input is widened once for all rows, and four rows share one
/// horizontal reduction. A lane gains at most `4 * 128 * 127` per chunk, far inside `i32`.
///
/// # Safety
/// As [`affine_u7`], with `in_dims == 16 * C`.
#[inline(always)]
unsafe fn affine_u7_ext<const C: usize>(
    output: *mut i32,
    biases: *const i32,
    weights: *const i8,
    input: *const u8,
    out: usize,
    padded_in: usize,
) {
    // SAFETY: the caller upholds this function's `# Safety` contract.
    unsafe {
        let mut x = [(i32x4_splat(0), i32x4_splat(0)); C];
        for (c, slot) in x.iter_mut().enumerate() {
            let v = v128_load(input.add(c * 16).cast::<v128>());
            *slot = (u16x8_extend_low_u8x16(v), u16x8_extend_high_u8x16(v));
        }
        let row = |r: usize| {
            let weights = weights.add(r * padded_in);
            let mut a = i32x4_splat(0);
            for (c, &(xl, xh)) in x.iter().enumerate() {
                let w = v128_load(weights.add(c * 16).cast::<v128>());
                a = i32x4_add(
                    a,
                    i32x4_add(
                        i32x4_dot_i16x8(i16x8_extend_low_i8x16(w), xl),
                        i32x4_dot_i16x8(i16x8_extend_high_i8x16(w), xh),
                    ),
                );
            }
            a
        };
        let mut r = 0usize;
        while r + 4 <= out {
            let sums = reduce4(row(r), row(r + 1), row(r + 2), row(r + 3));
            let b = v128_load(biases.add(r).cast::<v128>());
            v128_store(output.add(r).cast::<v128>(), i32x4_add(sums, b));
            r += 4;
        }
        while r < out {
            *output.add(r) = (*biases.add(r)).wrapping_add(hsum(row(r)));
            r += 1;
        }
    }
}

/// `output[j] = biases[j] + Σ weights[j][i] * input[i]` for `0..=127` inputs.
///
/// # Safety
/// `in_dims` is a multiple of 16 and `<= padded_in`; `input` holds `in_dims`
/// bytes, `weights` `output.len() * padded_in`, `biases`/`output` `out` entries.
#[inline]
pub unsafe fn affine_u7(
    output: *mut i32,
    biases: *const i32,
    weights: *const i8,
    input: *const u8,
    out: usize,
    in_dims: usize,
    padded_in: usize,
) {
    // SAFETY: the caller upholds this function's `# Safety` contract.
    unsafe {
        // Short rows use the unscaled kernel, monomorphised so its input stays in registers.
        match in_dims / 16 {
            0 => return affine_u7_ext::<0>(output, biases, weights, input, out, padded_in),
            1 => return affine_u7_ext::<1>(output, biases, weights, input, out, padded_in),
            2 => return affine_u7_ext::<2>(output, biases, weights, input, out, padded_in),
            3 => return affine_u7_ext::<3>(output, biases, weights, input, out, padded_in),
            4 => return affine_u7_ext::<4>(output, biases, weights, input, out, padded_in),
            _ => {}
        }
        let zero = i32x4_splat(0);
        let even_mask = i16x8_splat(0x00ff);
        let odd_mask = i16x8_splat(0xff00u16 as i16);
        let chunks = in_dims / 16;
        let mut r = 0usize;
        while r + 4 <= out {
            let rows = weights.add(r * padded_in);
            let mut total = zero;
            let mut c = 0usize;
            while c < chunks {
                let end = if c + BLOCK_CHUNKS < chunks {
                    c + BLOCK_CHUNKS
                } else {
                    chunks
                };
                let (mut a0, mut a1, mut a2, mut a3) = (zero, zero, zero, zero);
                while c < end {
                    let x = v128_load(input.add(c * 16).cast::<v128>());
                    let xe = v128_and(x, even_mask);
                    let xo = u16x8_shr(x, 8);
                    let off = c * 16;
                    let w0 = v128_load(rows.add(off).cast::<v128>());
                    let w1 = v128_load(rows.add(padded_in + off).cast::<v128>());
                    let w2 = v128_load(rows.add(2 * padded_in + off).cast::<v128>());
                    let w3 = v128_load(rows.add(3 * padded_in + off).cast::<v128>());
                    a0 = mac(a0, w0, xe, xo, odd_mask);
                    a1 = mac(a1, w1, xe, xo, odd_mask);
                    a2 = mac(a2, w2, xe, xo, odd_mask);
                    a3 = mac(a3, w3, xe, xo, odd_mask);
                    c += 1;
                }
                total = i32x4_add(total, i32x4_shr(reduce4(a0, a1, a2, a3), 8));
            }
            let b = v128_load(biases.add(r).cast::<v128>());
            v128_store(output.add(r).cast::<v128>(), i32x4_add(total, b));
            r += 4;
        }
        while r < out {
            let row = weights.add(r * padded_in);
            let mut sum = 0i32;
            let mut c = 0usize;
            while c < chunks {
                let end = if c + BLOCK_CHUNKS < chunks {
                    c + BLOCK_CHUNKS
                } else {
                    chunks
                };
                let mut a = zero;
                while c < end {
                    let x = v128_load(input.add(c * 16).cast::<v128>());
                    let xe = v128_and(x, even_mask);
                    let xo = u16x8_shr(x, 8);
                    let w = v128_load(row.add(c * 16).cast::<v128>());
                    a = mac(a, w, xe, xo, odd_mask);
                    c += 1;
                }
                sum = sum.wrapping_add(hsum(a) >> 8);
            }
            *output.add(r) = (*biases.add(r)).wrapping_add(sum);
            r += 1;
        }
    }
}
